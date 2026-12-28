"""compute_commodity_vsew — the commodity VSEW aggregator.

A schema-2.0 generalisation of the crypto ``src/signals/vsew.py::compute_vsew``
(synthesis §4.2).  What became configurable / new vs the crypto version:

* block ontology by :class:`~commodity_vsew.blockscore.BlockKey`, not int;
* event-gating targets / discount / micro-gates from config;
* two escalation multipliers (base vs special), mutually exclusive, the special
  one predicate-driven and *replacing* the base one;
* seasonal gating with zeroing + renormalisation (``gated`` blocks);
* band vetoes: floor (VRP-veto — 3 assets only; inter-indicator floor — silver),
  cap (Pt/Pd liquidity), override (hard-catalyst, no hysteresis);
* hysteresis as an explicit state layer (the crypto function is stateless);
* an inter-indicator ``upstream`` input (silver reads gold);
* a ``size_multiplier`` output (palladium).

Pure except for reading ``prev_state``; never mutates the input ``BlockScore``
objects (post-gating values live in a local ``effective`` map).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from commodity_vsew import __schema_version__
from commodity_vsew.blockscore import BLOCK_ORDER, BlockKey, BlockScore, Modifier
from commodity_vsew.config import IndicatorConfig
from commodity_vsew.predicates import (
    PredicateContext,
    ThresholdNotCalibrated,
    Unevaluable,
    compile_predicate,
)

_BAND_RANK = {"calm": 0, "elevated": 1, "switch": 2, "emergency": 3}
_RANK_BAND = {v: k for k, v in _BAND_RANK.items()}


def _band_max(*bands: Optional[str]) -> Optional[str]:
    ranks = [_BAND_RANK[b] for b in bands if b is not None]
    return _RANK_BAND[max(ranks)] if ranks else None


def _band_min(*bands: Optional[str]) -> Optional[str]:
    ranks = [_BAND_RANK[b] for b in bands if b is not None]
    return _RANK_BAND[min(ranks)] if ranks else None


@dataclass
class AggregatorState:
    """Carried between successive readings for hysteresis."""

    last_emitted_band: Optional[str] = None
    candidate_band: Optional[str] = None
    readings_in_candidate: int = 0

    def to_dict(self) -> dict:
        return {
            "last_emitted_band": self.last_emitted_band,
            "candidate_band": self.candidate_band,
            "readings_in_candidate": self.readings_in_candidate,
        }

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "AggregatorState":
        if not d:
            return cls()
        return cls(
            last_emitted_band=d.get("last_emitted_band"),
            candidate_band=d.get("candidate_band"),
            readings_in_candidate=int(d.get("readings_in_candidate", 0)),
        )


@dataclass
class VrpVetoContext:
    """How many consecutive recent sessions had VRP <= 0 for this asset.

    Only consumed when ``config.vetoes.vrp_veto`` is set (gold / silver / oil).
    A config without ``vrp_veto`` ignores this even if it is passed.
    """

    sessions_le_zero: int = 0


@dataclass
class CommodityVSEWResult:
    schema_version: str
    generated_utc: str
    asset: str
    vsew: Optional[float]
    band: Optional[str]
    band_pre_hysteresis: Optional[str]
    band_pre_veto: Optional[str]
    raw_score: Optional[float]
    escalation: dict
    event_gating: dict
    vetoes: dict
    hysteresis: dict
    size_multiplier: float
    blocks: list[dict]
    contributing_blocks: list[str]
    gated_blocks: list[str]
    unavailable_blocks: list[str]
    modifiers: list[dict]
    upstream_used: list[str]
    signal_values: dict[str, float]
    notes: list[str]
    state: dict

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "generated_utc": self.generated_utc,
            "asset": self.asset,
            "vsew": self.vsew,
            "band": self.band,
            "band_pre_hysteresis": self.band_pre_hysteresis,
            "band_pre_veto": self.band_pre_veto,
            "raw_score": self.raw_score,
            "escalation": self.escalation,
            "event_gating": self.event_gating,
            "vetoes": self.vetoes,
            "hysteresis": self.hysteresis,
            "size_multiplier": self.size_multiplier,
            "blocks": self.blocks,
            "contributing_blocks": self.contributing_blocks,
            "gated_blocks": self.gated_blocks,
            "unavailable_blocks": self.unavailable_blocks,
            "modifiers": self.modifiers,
            "upstream_used": self.upstream_used,
            "signal_values": self.signal_values,
            "notes": self.notes,
            "state": self.state,
        }


# ---------------------------------------------------------------------------

def compute_commodity_vsew(
    blocks: list[BlockScore],
    config: IndicatorConfig,
    *,
    asof: Optional[datetime] = None,
    prev_state: Optional[AggregatorState] = None,
    upstream: Optional[dict[str, Any]] = None,
    vrp_veto_context: Optional[VrpVetoContext] = None,
) -> CommodityVSEWResult:
    asof = asof or datetime.now(timezone.utc)
    now_iso = datetime.now(timezone.utc).isoformat()
    state = prev_state or AggregatorState()
    upstream = upstream or {}
    notes: list[str] = []
    agg_mods: list[Modifier] = []

    by_key = {b.block_key: b for b in blocks}
    gated = [b for b in blocks if b.gated]
    failed = [b for b in blocks if b.is_failure]
    for b in failed:
        notes.append(f"block {b.block_key.value} unavailable (collector failure)")

    contributing = [b for b in blocks if b.contributes]
    #: effective (post-modifier) subscore per block_key — never written back onto blocks
    effective: dict[BlockKey, float] = {b.block_key: float(b.subscore) for b in contributing}
    weight_adj: dict[BlockKey, float] = {b.block_key: b.weight for b in contributing}

    # --- 2. staleness --------------------------------------------------
    still: list[BlockScore] = []
    for b in contributing:
        stale = any(getattr(s, "stale", False) for s in (b.signals or []))
        policy = config.staleness.per_block_overrides.get(b.block_key, config.staleness.policy)
        if not stale:
            still.append(b)
            continue
        if policy == "drop":
            notes.append(f"block {b.block_key.value} dropped (stale, policy=drop)")
            failed.append(b)
        else:
            d = config.staleness.stale_discount
            effective[b.block_key] *= d
            b_mod = Modifier("staleness", d, "subscore", "stale data discounted", "staleness")
            b.add_modifier(b_mod)
            agg_mods.append(b_mod)
            still.append(b)
    contributing = still

    # --- 3. weight-mods ---------------------------------------------
    for wm in config.weight_mods:
        if wm.target_block not in weight_adj:
            continue
        ctx = _ctx(config, effective, upstream, asof, blocks)
        try:
            if compile_predicate(wm.predicate)(ctx):
                weight_adj[wm.target_block] *= wm.factor
                m = Modifier("weight_mod", wm.factor, "weight", wm.reason or wm.id,
                             f"weight_mods.{wm.id}")
                agg_mods.append(m)
                by_key[wm.target_block].add_modifier(m)
        except (Unevaluable, ThresholdNotCalibrated) as exc:
            notes.append(f"weight_mod {wm.id} skipped: {exc}")

    if not contributing:
        return _empty(config, blocks, now_iso, state, notes, gated, failed)

    # --- 5. event-gating -----------------------------------------
    g = config.gating
    event_gating_applied = False
    micro_gate_applied = False
    trigger = effective.get(g.trigger_block)
    if trigger is not None and trigger > g.trigger_threshold and g.target_blocks:
        for tb in g.target_blocks:
            if tb in effective:
                effective[tb] *= g.discount
                m = Modifier("event_gate", g.discount, "subscore",
                             f"{g.trigger_block.value} subscore {trigger:.2f} > "
                             f"{g.trigger_threshold}", "gating")
                agg_mods.append(m)
                by_key[tb].add_modifier(m)
                event_gating_applied = True
    for i, mg in enumerate(g.micro_gates):
        if mg.target_block not in effective:
            continue
        ctx = _ctx(config, effective, upstream, asof, blocks)
        try:
            if compile_predicate(mg.window)(ctx):
                effective[mg.target_block] *= mg.discount
                m = Modifier("micro_gate", mg.discount, "subscore",
                             "inside micro-gate window", f"gating.micro_gates[{i}]")
                agg_mods.append(m)
                by_key[mg.target_block].add_modifier(m)
                micro_gate_applied = True
        except (Unevaluable, ThresholdNotCalibrated) as exc:
            notes.append(f"micro_gate[{i}] skipped: {exc}")

    # --- 4. renormalise + 6. weighted sum -----------------------
    total_w = sum(weight_adj[b.block_key] for b in contributing)
    if total_w <= 0:
        return _empty(config, blocks, now_iso, state, notes, gated, failed)
    raw = 100.0 * sum(
        weight_adj[b.block_key] * effective[b.block_key] for b in contributing
    ) / total_w

    # --- 7. escalation (special replaces base; mutually exclusive) ---
    esc = config.escalation
    hot = [b.block_key for b in contributing if effective[b.block_key] >= esc.subscore_threshold]
    escalation: dict[str, Any] = {
        "applied": False, "kind": None, "multiplier": 1.0,
        "hot_blocks": [k.value for k in hot],
        "note": "min_blocks/threshold carried at crypto defaults, uncalibrated (open Q#10)"
                if (esc.min_blocks == 3 and esc.subscore_threshold == 0.70) else "",
    }
    special_fired = False
    if esc.special_condition is not None and esc.special_multiplier is not None:
        ctx = _ctx(config, effective, upstream, asof, blocks)
        try:
            special_fired = compile_predicate(esc.special_condition)(ctx)
        except (Unevaluable, ThresholdNotCalibrated) as exc:
            notes.append(f"special escalation not evaluated: {exc}")
    if special_fired:
        mult = esc.special_multiplier
        escalation.update(applied=True, kind="special", multiplier=mult)
    elif len(hot) >= esc.min_blocks:
        mult = esc.base_multiplier
        escalation.update(applied=True, kind="base", multiplier=mult)
    else:
        mult = 1.0
    if mult != 1.0:
        capped = min(100.0, raw * mult)
        agg_mods.append(Modifier("escalation", mult, "score",
                                 f"{escalation['kind']} escalation", "escalation"))
        raw = capped

    vsew = round(raw, 2)
    band_pre_veto = config.bands.classify(vsew)

    # --- 9. vetoes ------------------------------------------------
    v = config.vetoes
    floor_band: Optional[str] = None
    floor_source = None
    if v.vrp_veto is not None and vrp_veto_context is not None:
        if vrp_veto_context.sessions_le_zero >= v.vrp_veto.n_sessions:
            floor_band = "elevated"
            floor_source = "vrp_veto"
    if v.upstream_floor is not None:
        uf = v.upstream_floor
        src = upstream.get(uf.source_asset)
        sv = getattr(src, "signal_values", None) if src is not None else None
        if sv is None and isinstance(src, dict):
            sv = src.get("signal_values")
        if sv and uf.source_key in sv:
            if float(sv[uf.source_key]) > uf.threshold:
                floor_band = _band_max(floor_band, uf.floor_band)
                floor_source = (floor_source + "+upstream_floor") if floor_source else "upstream_floor"
        else:
            notes.append(
                f"upstream_floor not evaluated: {uf.source_asset}.{uf.source_key} absent"
            )

    cap_band: Optional[str] = None
    for r in v.band_cap_rules:
        ctx = _ctx(config, effective, upstream, asof, blocks)
        try:
            if compile_predicate(r.predicate)(ctx):
                cap_band = _band_min(cap_band, r.cap_band) if cap_band else r.cap_band
        except (Unevaluable, ThresholdNotCalibrated) as exc:
            notes.append(f"band_cap {r.id} skipped: {exc}")

    override_band: Optional[str] = None
    override_id = None
    bypass_hysteresis = False
    for r in v.override_rules:
        ctx = _ctx(config, effective, upstream, asof, blocks)
        try:
            if compile_predicate(r.predicate)(ctx):
                override_band = _band_max(override_band, r.band)
                override_id = r.id
                bypass_hysteresis = bypass_hysteresis or r.bypass_hysteresis
        except (Unevaluable, ThresholdNotCalibrated) as exc:
            notes.append(f"override {r.id} skipped: {exc}")

    band_post_veto = band_pre_veto
    if floor_band is not None:
        band_post_veto = _band_max(band_post_veto, floor_band)
    if cap_band is not None:
        band_post_veto = _band_min(band_post_veto, cap_band)
    if override_band is not None:
        band_post_veto = override_band

    vetoes_out = {
        "band_floor": floor_band,
        "floor_source": floor_source,
        "band_cap": cap_band,
        "band_override": override_band,
        "override_id": override_id,
    }

    # --- 10. hysteresis ----------------------------------------
    hyst = config.hysteresis
    weekend_exception = False
    if bypass_hysteresis or override_band is not None:
        emitted = band_post_veto
        state = AggregatorState(last_emitted_band=emitted, candidate_band=None, readings_in_candidate=0)
        held = False
    else:
        proposed = band_post_veto
        prev = state.last_emitted_band
        if prev is None:
            emitted, held = proposed, False
            state = AggregatorState(last_emitted_band=proposed)
        elif proposed == prev:
            emitted, held = proposed, False
            state = AggregatorState(last_emitted_band=prev)
        else:
            # weekend retail-detector exception (silver)
            if (
                hyst.weekend_exception
                and asof.astimezone(timezone.utc).weekday() >= 5
                and hyst.weekend_signal_key
                and _signal_values(blocks).get(hyst.weekend_signal_key, 0) >= 1
            ):
                emitted, held, weekend_exception = proposed, False, True
                state = AggregatorState(last_emitted_band=proposed)
            elif hyst.instant_escalation and _BAND_RANK[proposed] > _BAND_RANK[prev]:
                emitted, held = proposed, False
                state = AggregatorState(last_emitted_band=proposed)
            else:
                cand = state.candidate_band
                n = state.readings_in_candidate + 1 if cand == proposed else 1
                if n >= hyst.confirm_readings:
                    emitted, held = proposed, False
                    state = AggregatorState(last_emitted_band=proposed)
                else:
                    emitted, held = prev, True
                    state = AggregatorState(
                        last_emitted_band=prev, candidate_band=proposed, readings_in_candidate=n
                    )

    # --- 11. size_multiplier ---------------------------------
    size_multiplier = 1.0
    for r in config.size_multiplier_rules:
        ctx = _ctx(config, effective, upstream, asof, blocks)
        try:
            if compile_predicate(r.predicate)(ctx):
                size_multiplier = min(size_multiplier, r.multiplier)
        except (Unevaluable, ThresholdNotCalibrated) as exc:
            notes.append(f"size_multiplier {r.id} skipped: {exc}")

    sv_all = _signal_values(blocks)
    return CommodityVSEWResult(
        schema_version=__schema_version__,
        generated_utc=now_iso,
        asset=config.asset,
        vsew=vsew,
        band=emitted,
        band_pre_hysteresis=band_post_veto,
        band_pre_veto=band_pre_veto,
        raw_score=vsew,
        escalation=escalation,
        event_gating={
            "applied": event_gating_applied,
            "targets": [k.value for k in config.gating.target_blocks],
            "discount": config.gating.discount,
            "micro_gate_applied": micro_gate_applied,
        },
        vetoes=vetoes_out,
        hysteresis={
            "held": held,
            "readings_in_candidate": state.readings_in_candidate,
            "confirm_readings": hyst.confirm_readings,
            "weekend_exception": weekend_exception,
            "bypassed": bool(bypass_hysteresis or override_band is not None),
        },
        size_multiplier=size_multiplier,
        blocks=[b.to_dict(effective.get(b.block_key)) for b in _ordered(blocks)],
        contributing_blocks=[b.block_key.value for b in contributing],
        gated_blocks=[b.block_key.value for b in gated],
        unavailable_blocks=sorted({b.block_key.value for b in failed}),
        modifiers=[m.to_dict() for m in agg_mods],
        upstream_used=sorted(upstream.keys()),
        signal_values={k: round(float(x), 6) for k, x in sv_all.items()},
        notes=notes,
        state=state.to_dict(),
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _signal_values(blocks: list[BlockScore]) -> dict[str, float]:
    out: dict[str, float] = {}
    for b in blocks:
        out.update({k: float(v) for k, v in (b.signal_values or {}).items()})
    return out


def _ctx(config, effective, upstream, asof, blocks) -> PredicateContext:
    return PredicateContext(
        signal_values=_signal_values(blocks),
        block_subscores={k.value: v for k, v in effective.items()},
        thresholds=dict(config.thresholds),
        upstream=upstream,
        asof=asof,
    )


def _ordered(blocks: list[BlockScore]) -> list[BlockScore]:
    rank = {k: i for i, k in enumerate(BLOCK_ORDER)}
    return sorted(blocks, key=lambda b: rank.get(b.block_key, 99))


def _empty(config, blocks, now_iso, state, notes, gated, failed) -> CommodityVSEWResult:
    notes = notes + ["no contributing blocks — no VSEW computed"]
    return CommodityVSEWResult(
        schema_version=__schema_version__,
        generated_utc=now_iso,
        asset=config.asset,
        vsew=None,
        band=None,
        band_pre_hysteresis=None,
        band_pre_veto=None,
        raw_score=None,
        escalation={"applied": False, "kind": None, "multiplier": 1.0, "hot_blocks": []},
        event_gating={"applied": False, "targets": [], "discount": config.gating.discount,
                      "micro_gate_applied": False},
        vetoes={"band_floor": None, "floor_source": None, "band_cap": None,
                "band_override": None, "override_id": None},
        hysteresis={"held": False, "readings_in_candidate": state.readings_in_candidate,
                    "confirm_readings": config.hysteresis.confirm_readings,
                    "weekend_exception": False, "bypassed": False},
        size_multiplier=1.0,
        blocks=[b.to_dict() for b in _ordered(blocks)],
        contributing_blocks=[],
        gated_blocks=[b.block_key.value for b in gated],
        unavailable_blocks=sorted({b.block_key.value for b in failed}),
        modifiers=[],
        upstream_used=[],
        signal_values=_signal_values(blocks),
        notes=notes,
        state=state.to_dict(),
    )
