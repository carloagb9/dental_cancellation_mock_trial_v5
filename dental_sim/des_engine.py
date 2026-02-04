from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import heapq
import pandas as pd
import numpy as np

from .schema import AppointmentSchema, CaseSchema
from .eligibility import Gap
from .mode_b import build_candidates_mode_a, build_candidates_mode_b, _apply_info_budget, _filter_hard_vectorized
from .randomness import bernoulli, sample_mixture_triangular, sample_triangular, seed_int
from .time_model import build_time_budget, can_attempt, confirm_valid
from .scoring import expected_recovered_revenue_series, expected_recovered_revenue
from .strategies import Policy

@dataclass
class Ledger:
    realized_production: float = 0.0
    lost_from_gaps: float = 0.0
    displacement_value: float = 0.0
    displacement_count: int = 0

@dataclass
class WorldResult:
    ledger: Ledger
    event_rows: List[Dict[str, Any]]

@dataclass
class Appt:
    appt_id: str
    start: datetime
    end: datetime
    provider_id: Any
    provider_role: str
    operatory: Any
    appt_category: str
    duration_min: int
    revenue_true: float
    # references (optional)
    case_id: Optional[str] = None
    patient_id: Optional[str] = None
    is_original: bool = True
    # state
    exists: bool = True

@dataclass
class GapSlot:
    slot_id: str
    start: datetime
    end: datetime
    provider_id: Any
    provider_role: str
    operatory: Any
    expected_value: float
    realized_value: float = 0.0
    created_from: str = "CANCEL"  # CANCEL/NO_SHOW/DISPLACEMENT

def _dow_name(dt: datetime) -> str:
    return ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][dt.weekday()]

def _tod_bucket(dt: datetime) -> str:
    return "AM" if dt.hour < 12 else "PM"

def _rate(cfg_block: dict, provider_role: str, dow: str, tod: str, family: str) -> float:
    base = cfg_block["base_by_provider_role"].get(provider_role, cfg_block["base_by_provider_role"].get("Other", 0.02))
    p = float(base)
    p *= float(cfg_block.get("dow_multiplier", {}).get(dow, 1.0))
    p *= float(cfg_block.get("tod_multiplier", {}).get(tod, 1.0))
    p *= float(cfg_block.get("family_multiplier", {}).get(family, 1.0))
    lo = float(cfg_block.get("min", 0.0))
    hi = float(cfg_block.get("max", 1.0))
    return max(lo, min(hi, p))

def _lead_time_cancel_minutes(appt: Appt, cfg: dict, base_seed: int, iteration: int) -> int:
    lt_cfg = cfg["cancellation_model"]["lead_time_cancel_minutes_distribution"]
    if lt_cfg["type"] == "mixture_triangular":
        # deterministic draw per appt_id
        return int(round(sample_mixture_triangular(lt_cfg["components"], str(base_seed), str(iteration), appt.appt_id, "lead_cancel")))
    return int(round(float(lt_cfg.get("value", 180))))

def _noshow_detection_delay_minutes(appt: Appt, cfg: dict, base_seed: int, iteration: int) -> int:
    nd = cfg["time_model"]["no_show_detection_delay_min_distribution"]
    if nd["type"] == "triangular":
        return int(round(sample_triangular(float(nd["min"]), float(nd["mode"]), float(nd["max"]), str(base_seed), str(iteration), appt.appt_id, "detect")))
    return int(nd.get("value", 10))

def _cancel_occurs(appt: Appt, cfg: dict, base_seed: int, iteration: int, event_id: str) -> bool:
    cm = cfg["cancellation_model"]["cancel_rate"]
    p = _rate(cm, appt.provider_role, _dow_name(appt.start), _tod_bucket(appt.start), appt.appt_category)
    return bernoulli(p, str(base_seed), str(iteration), str(event_id), appt.appt_id, "cancel")

def _noshow_occurs(appt: Appt, cfg: dict, base_seed: int, iteration: int, event_id: str) -> bool:
    nm = cfg["cancellation_model"]["no_show_rate"]
    p = _rate(nm, appt.provider_role, _dow_name(appt.start), _tod_bucket(appt.start), appt.appt_category)
    return bernoulli(p, str(base_seed), str(iteration), str(event_id), appt.appt_id, "noshow")

def _book_show_flag(case_row: pd.Series, start: datetime, cfg: dict, base_seed: int, iteration: int, event_id: str, case_schema: CaseSchema) -> bool:
    # Deterministic show from case show_prob (independent of fee)
    show = float(pd.to_numeric(case_row.get(case_schema.show_prob, 0.8), errors="coerce") if case_schema.show_prob in case_row.index else 0.8)
    show = max(0.0, min(1.0, show))
    key = (str(base_seed), str(iteration), str(event_id), str(case_row.get(case_schema.case_id)), "show")
    return bernoulli(show, *key)

def _simulate_contact_accept(case_row: pd.Series, cfg: dict, base_seed: int, iteration: int, event_id: str, case_schema: CaseSchema) -> Tuple[bool,bool]:
    contact = float(pd.to_numeric(case_row.get(case_schema.contactable_prob, 1.0), errors="coerce") if case_schema.contactable_prob in case_row.index else 1.0)
    accept = float(pd.to_numeric(case_row.get(case_schema.accept_prob_short_notice, 0.6), errors="coerce") if case_schema.accept_prob_short_notice in case_row.index else 0.6)
    contact = max(0.0, min(1.0, contact))
    accept = max(0.0, min(1.0, accept))
    case_id = str(case_row.get(case_schema.case_id))
    reachable = bernoulli(contact, str(base_seed), str(iteration), str(event_id), case_id, "reach")
    accepted = reachable and bernoulli(accept, str(base_seed), str(iteration), str(event_id), case_id, "accept")
    return reachable, accepted

def _response_delay_min(case_row: pd.Series, case_schema: CaseSchema) -> int:
    if case_schema.avg_response_min in case_row.index:
        v = float(pd.to_numeric(case_row.get(case_schema.avg_response_min, 10.0), errors="coerce"))
        if np.isnan(v): v = 10.0
        return int(max(0, round(v)))
    return 10

class TimeOrderedSimulator:
    """Discrete-event simulation with schedule mutation (required for valid Mode B)."""

    def __init__(
        self,
        *,
        appt_df: pd.DataFrame,
        case_df: pd.DataFrame,
        cfg: dict,
        appt_schema: AppointmentSchema,
        case_schema: CaseSchema,
        mode: str,
        scenario: str,
        policy: Policy,
        base_seed: int,
        iteration: int,
        fee_shuffle_for_ranking: bool = False
    ):
        self.appt_schema = appt_schema
        self.case_schema = case_schema
        self.cfg = cfg
        self.mode = mode
        self.scenario = scenario
        self.policy = policy
        self.base_seed = int(base_seed)
        self.iteration = int(iteration)

        # Copy case_df into ranking view (fee shuffle affects ranking only, realized uses revenue_true)
        self.case_df_true = case_df.copy()
        if getattr(case_schema, "revenue_true_usd", "revenue_true_usd") not in self.case_df_true.columns:
            self.case_df_true[getattr(case_schema, "revenue_true_usd", "revenue_true_usd")] = self.case_df_true[case_schema.revenue_usd]

        self.case_df_rank = self.case_df_true.copy()
        if fee_shuffle_for_ranking and case_schema.revenue_usd in self.case_df_rank.columns:
            rng = np.random.default_rng(seed_int(str(self.base_seed), str(self.iteration), policy.name, "feeshuffle"))
            fees = self.case_df_rank[case_schema.revenue_usd].to_numpy()
            rng.shuffle(fees)
            self.case_df_rank[case_schema.revenue_usd] = fees

        self.used_case_ids: set = set()

        # Build initial appointment dict
        self.appts: Dict[str, Appt] = {}
        self._build_initial_appts(appt_df)

        # Gap slots (for lost production tracking)
        self.gap_slots: Dict[str, GapSlot] = {}

        # Event queue: (time, seq, event_type, payload)
        self.q: List[Tuple[datetime,int,str,Dict[str,Any]]] = []
        self._seq = 0

        # Ledger + logs
        self.ledger = Ledger()
        self.event_rows: List[Dict[str, Any]] = []

        # Seed initial events
        self._seed_events_for_existing_appts()

    def _parse_dt(self, x) -> datetime:
        dt = pd.to_datetime(x, errors="coerce")
        if pd.isna(dt):
            raise ValueError(f"Unparseable datetime: {x}")
        return dt.to_pydatetime()

    def _build_initial_appts(self, appt_df: pd.DataFrame):
        s = self.appt_schema
        for _, r in appt_df.iterrows():
            status = str(r.get(s.status, "")).strip().lower()
            if status not in ("scheduled","booked"):
                continue
            appt_id = str(r.get(s.appt_id))
            start = self._parse_dt(r.get(s.start))
            end = self._parse_dt(r.get(s.end))
            provider_role = str(r.get(s.provider_role, "Other"))
            family = str(r.get(getattr(s, "appt_category", "appt_category"), "Other")) if getattr(s, "appt_category", "appt_category") in r.index else "Other"
            oper = r.get(getattr(s, "operatory", "operatory"), None) if getattr(s, "operatory", "operatory") in r.index else None
            rev_true_col = getattr(s, "revenue_true_usd", "revenue_true_usd")
            rev_true = float(pd.to_numeric(r.get(rev_true_col, r.get(s.revenue_usd, 0.0)), errors="coerce"))
            if np.isnan(rev_true): rev_true = 0.0
            dur = int(pd.to_numeric(r.get(s.duration_min, (end-start).total_seconds()/60), errors="coerce"))
            if np.isnan(dur): dur = int((end-start).total_seconds()/60)
            self.appts[appt_id] = Appt(
                appt_id=appt_id,
                start=start,
                end=end,
                provider_id=r.get(s.provider_id, None),
                provider_role=provider_role,
                operatory=oper,
                appt_category=family,
                duration_min=dur,
                revenue_true=max(0.0, float(rev_true)),
                case_id=str(r.get(getattr(s, "case_id", "case_id"))) if getattr(s, "case_id", "case_id") in r.index and pd.notna(r.get(getattr(s, "case_id", "case_id"))) else None,
                patient_id=str(r.get(getattr(s, "patient_id", "patient_id"))) if getattr(s, "patient_id", "patient_id") in r.index and pd.notna(r.get(getattr(s, "patient_id", "patient_id"))) else None,
                is_original=True
            )

    def _push(self, t: datetime, event_type: str, payload: Dict[str, Any]):
        self._seq += 1
        heapq.heappush(self.q, (t, self._seq, event_type, payload))

    def _seed_events_for_existing_appts(self):
        # For each appointment, schedule a cancel-check event and a no-show-check event.
        for appt in list(self.appts.values()):
            self._schedule_appt_events(appt)

    def _schedule_appt_events(self, appt: Appt):
        if not appt.exists:
            return
        # Cancel check time
        lead = max(0, _lead_time_cancel_minutes(appt, self.cfg, self.base_seed, self.iteration))
        cancel_time = appt.start - timedelta(minutes=lead)
        # event_id includes current start so if appt moves, old events become stale
        event_id = f"CANCELCHK::{appt.appt_id}::{appt.start.isoformat()}"
        self._push(cancel_time, "CANCEL_CHECK", {"appt_id": appt.appt_id, "event_id": event_id, "appt_start": appt.start})

        # No-show check time (detection after start)
        det = max(0, _noshow_detection_delay_minutes(appt, self.cfg, self.base_seed, self.iteration))
        noshow_time = appt.start + timedelta(minutes=det)
        event_id2 = f"NOSHOWCHK::{appt.appt_id}::{appt.start.isoformat()}"
        self._push(noshow_time, "NO_SHOW_CHECK", {"appt_id": appt.appt_id, "event_id": event_id2, "appt_start": appt.start, "det_min": det})

        # Completion event at end (if still exists & not removed)
        event_id3 = f"COMPLETE::{appt.appt_id}::{appt.start.isoformat()}"
        self._push(appt.end, "COMPLETE", {"appt_id": appt.appt_id, "event_id": event_id3, "appt_start": appt.start})

    def _create_gap_slot(self, *, created_from: str, appt: Appt, discover_time: datetime):
        slot_id = f"SLOT::{appt.appt_id}::{appt.start.isoformat()}"
        self.gap_slots[slot_id] = GapSlot(
            slot_id=slot_id,
            start=appt.start,
            end=appt.end,
            provider_id=appt.provider_id,
            provider_role=appt.provider_role,
            operatory=appt.operatory,
            expected_value=float(appt.revenue_true),
            realized_value=0.0,
            created_from=created_from
        )
        # Push gap discovered event to attempt fill in chronological order
        gap_event_id = f"GAP::{created_from}::{appt.appt_id}::{appt.start.isoformat()}"
        self._push(discover_time, "GAP_DISCOVERED", {"slot_id": slot_id, "event_id": gap_event_id})

    def _remove_appt(self, appt: Appt):
        appt.exists = False

    def _book_into_gap(self, *, gap_slot: GapSlot, now: datetime, root_event_id: str) -> Dict[str, Any]:
        """Attempt to fill a gap using policy ranking, time model, and deterministic outcomes."""
        # Build Gap object used by eligibility/time budget
        gap = Gap(
            gap_id=gap_slot.slot_id,
            date=str(gap_slot.start.date()),
            start_dt=gap_slot.start.isoformat(),
            end_dt=gap_slot.end.isoformat(),
            provider_id=gap_slot.provider_id,
            provider_role=gap_slot.provider_role,
            duration_min=int((gap_slot.end - gap_slot.start).total_seconds()/60),
            operatory=gap_slot.operatory,
            created_from=gap_slot.created_from,
            lead_time_min=int(max(0, round((gap_slot.start - now).total_seconds()/60.0)))  # time until start from discovery
        )

        slot_start = gap_slot.start
        slot_end = gap_slot.end
        tb = build_time_budget(self.cfg, now, slot_start, slot_end)

        # Candidate pool depends on mode
        if self.mode == "MODE_A":
            cand = build_candidates_mode_a(self.case_df_rank, self.used_case_ids, self.cfg, self.case_schema)
            cand["_kind"] = "UNSCHEDULED"
        else:
            # mode B uses CURRENT schedule state for move-ups
            appt_rows = []
            for a in self.appts.values():
                if not a.exists:
                    continue
                # eligible move-ups: future appts only (strictly after now)
                if a.start < now:
                    continue
                appt_rows.append({
                    self.appt_schema.appt_id: a.appt_id,
                    self.appt_schema.date: str(a.start.date()),
                    self.appt_schema.start: a.start.isoformat(),
                    self.appt_schema.end: a.end.isoformat(),
                    self.appt_schema.provider_id: a.provider_id,
                    self.appt_schema.provider_role: a.provider_role,
                    getattr(self.appt_schema, "operatory", "operatory"): a.operatory,
                    getattr(self.appt_schema, "appt_category", "appt_category"): a.appt_category,
                    getattr(self.appt_schema, "case_id", "case_id"): a.case_id,
                    getattr(self.appt_schema, "patient_id", "patient_id"): a.patient_id,
                    self.appt_schema.duration_min: a.duration_min,
                    self.appt_schema.revenue_usd: a.revenue_true,
                    getattr(self.appt_schema, "revenue_true_usd", "revenue_true_usd"): a.revenue_true,
                    self.appt_schema.status: "Scheduled"
                })
            appt_df_current = pd.DataFrame(appt_rows)
            cand = build_candidates_mode_b(self.case_df_rank, appt_df_current, gap, self.used_case_ids, self.cfg, self.appt_schema, self.case_schema)

        # Hard constraints first (vectorized)
        cand = _filter_hard_vectorized(cand, gap, self.cfg, self.case_schema)
        if cand.empty:
            return {"action": "HOLD", "attempts": [], "filled_kind": None, "filled_case_id": None, "confirm_time": None}

        # Info budget masking
        who = "baseline" if self.policy.name == "BASELINE" else "product"
        cand_for_policy = _apply_info_budget(cand, self.cfg, self.scenario, who, self.case_schema)

        # Deterministic ranking RNG
        policy_rng = np.random.default_rng(seed_int(str(self.base_seed), str(self.iteration), str(root_event_id), str(self.policy.name), "rank"))
        ranked = self.policy.rank(cand_for_policy, gap.duration_min, self.cfg, self.case_schema, scenario=self.scenario, rng=policy_rng)

        # Attempt pacing
        tm = self.cfg["time_model"]
        attempt_cost = int(tm.get("attempt_cost_min", 2))
        spacing = int(tm.get("attempt_spacing_min", 3))
        max_attempts = int(tm.get("max_attempts", max(1, tm.get("time_budget_min", 18) // max(1, attempt_cost))))
        now_t = now

        attempts=[]
        for n, rc in enumerate(ranked[:max_attempts], start=1):
            if not can_attempt(now_t, tb):
                break
            # pull original full row from cand (not masked) for outcomes/true revenue
            row = cand[cand[self.case_schema.case_id].astype(str) == str(rc.case_id)].iloc[0]
            # attempt time
            attempt_time = now_t
            now_t = now_t + timedelta(minutes=attempt_cost)

            reachable, accepted = _simulate_contact_accept(row, self.cfg, self.base_seed, self.iteration, root_event_id, self.case_schema)
            confirm_time = None
            fail_reason = None
            if reachable and accepted:
                delay = _response_delay_min(row, self.case_schema)
                ct = attempt_time + timedelta(minutes=delay)
                confirm_time = ct
                if not confirm_valid(ct, tb):
                    accepted = False
                    fail_reason = "confirm_after_cutoff"

            attempts.append({
                "attempt_n": n,
                "case_id": str(rc.case_id),
                "kind": rc.kind,
                "attempt_time": attempt_time.isoformat(),
                "confirm_time": confirm_time.isoformat() if confirm_time else None,
                "reached": bool(reachable),
                "accepted": bool(accepted),
                "fail_reason": fail_reason
            })

            if reachable and accepted:
                # Fill succeeds: schedule the appointment into the gap slot at the original gap time
                case_id = str(rc.case_id)
                if case_id in self.used_case_ids:
                    raise RuntimeError("Invariant violation: double-booked case_id in same world")
                self.used_case_ids.add(case_id)

                # Determine show at appointment start (deterministic)
                show_flag = _book_show_flag(row, gap_slot.start, self.cfg, self.base_seed, self.iteration, root_event_id, self.case_schema)
                rev_true_col = getattr(self.case_schema, "revenue_true_usd", "revenue_true_usd")
                realized_rev = float(pd.to_numeric(row.get(rev_true_col, row.get(self.case_schema.revenue_usd, 0.0)), errors="coerce"))
                if np.isnan(realized_rev): realized_rev = 0.0
                realized_rev = max(0.0, realized_rev)

                # Create a new appt occupying the gap
                new_appt_id = f"FILL::{root_event_id}::{case_id}"
                new_appt = Appt(
                    appt_id=new_appt_id,
                    start=gap_slot.start,
                    end=gap_slot.end,
                    provider_id=gap_slot.provider_id,
                    provider_role=gap_slot.provider_role,
                    operatory=gap_slot.operatory,
                    appt_category=str(row.get(getattr(self.case_schema, "appt_category", "appt_category"), "Other")) if getattr(self.case_schema, "appt_category", "appt_category") in row.index else "Other",
                    duration_min=int(pd.to_numeric(row.get(self.case_schema.duration_min, (gap_slot.end-gap_slot.start).total_seconds()/60), errors="coerce")),
                    revenue_true=realized_rev,
                    case_id=case_id,
                    patient_id=str(row.get(self.case_schema.patient_id)),
                    is_original=False
                )
                self.appts[new_appt_id] = new_appt

                # Schedule new appt events (no-show + completion; cancel check too, but practically minimal)
                self._schedule_appt_events(new_appt)

                # If the fill came from MOVE_UP, remove original appointment and create downstream gap at its original slot at confirm time
                downstream = None
                if rc.kind == "MOVE_UP":
                    orig_appt_id = str(row.get("orig_appt_id"))
                    if orig_appt_id in self.appts and self.appts[orig_appt_id].exists:
                        orig = self.appts[orig_appt_id]
                        # displacement diagnostic
                        self.ledger.displacement_count += 1
                        self.ledger.displacement_value += float(orig.revenue_true)
                        # remove and create downstream gap discovered at confirm time
                        self._remove_appt(orig)
                        self._create_gap_slot(created_from="DISPLACEMENT", appt=orig, discover_time=confirm_time or now_t)

                return {
                    "action": "FILL",
                    "filled_case_id": case_id,
                    "filled_kind": rc.kind,
                    "confirm_time": confirm_time.isoformat() if confirm_time else None,
                    "attempts": attempts
                }

            now_t = now_t + timedelta(minutes=spacing)

        return {"action": "HOLD", "attempts": attempts, "filled_kind": None, "filled_case_id": None, "confirm_time": None}

    def run(self) -> WorldResult:
        while self.q:
            t, _, evtype, payload = heapq.heappop(self.q)

            if evtype == "CANCEL_CHECK":
                appt_id = payload["appt_id"]
                appt = self.appts.get(appt_id)
                # stale if missing/removed or start changed
                if appt is None or (not appt.exists) or appt.start != payload["appt_start"]:
                    continue
                # Reserved emergency exclusion
                if self.cfg["cancellation_model"].get("exclude_reserved_emergency", True):
                    # If appointment_book had reserved emergency, we'd need a flag; absent => skip
                    pass

                # Decide cancellation now based on CURRENT schedule attributes
                if _cancel_occurs(appt, self.cfg, self.base_seed, self.iteration, payload["event_id"]):
                    # cancel: remove appt and create gap discovered now
                    self._remove_appt(appt)
                    self._create_gap_slot(created_from="CANCEL", appt=appt, discover_time=t)
                    self.event_rows.append({
                        "time": t.isoformat(),
                        "event_type": "CANCEL",
                        "appt_id": appt.appt_id,
                        "slot_start": appt.start.isoformat(),
                        "slot_end": appt.end.isoformat(),
                        "provider_role": appt.provider_role,
                        "expected_slot_value": appt.revenue_true
                    })

            elif evtype == "NO_SHOW_CHECK":
                appt_id = payload["appt_id"]
                appt = self.appts.get(appt_id)
                if appt is None or (not appt.exists) or appt.start != payload["appt_start"]:
                    continue
                # If appointment already canceled earlier, it would be removed, so no-show not processed.
                if _noshow_occurs(appt, self.cfg, self.base_seed, self.iteration, payload["event_id"]):
                    self._remove_appt(appt)
                    # no-show discovered at time t
                    self._create_gap_slot(created_from="NO_SHOW", appt=appt, discover_time=t)
                    self.event_rows.append({
                        "time": t.isoformat(),
                        "event_type": "NO_SHOW",
                        "appt_id": appt.appt_id,
                        "slot_start": appt.start.isoformat(),
                        "slot_end": appt.end.isoformat(),
                        "provider_role": appt.provider_role,
                        "expected_slot_value": appt.revenue_true,
                        "detection_delay_min": payload.get("det_min", None)
                    })

            elif evtype == "GAP_DISCOVERED":
                slot_id = payload["slot_id"]
                gap_slot = self.gap_slots.get(slot_id)
                if gap_slot is None:
                    continue
                # Attempt fill at this discovery time
                res = self._book_into_gap(gap_slot=gap_slot, now=t, root_event_id=payload["event_id"])
                self.event_rows.append({
                    "time": t.isoformat(),
                    "event_type": "GAP_FILL_ATTEMPT",
                    "slot_id": slot_id,
                    "slot_start": gap_slot.start.isoformat(),
                    "slot_end": gap_slot.end.isoformat(),
                    "created_from": gap_slot.created_from,
                    "expected_slot_value": gap_slot.expected_value,
                    "result_action": res.get("action"),
                    "filled_kind": res.get("filled_kind"),
                    "filled_case_id": res.get("filled_case_id"),
                    "confirm_time": res.get("confirm_time"),
                    "attempts_json": res.get("attempts", [])
                })
                # Realized value for the slot will be applied at completion event of the booked appt (if it shows).
                # Nothing to do now.

            elif evtype == "COMPLETE":
                appt_id = payload["appt_id"]
                appt = self.appts.get(appt_id)
                if appt is None or (not appt.exists) or appt.start != payload["appt_start"]:
                    continue
                # Determine if this completion corresponds to filling a gap slot: match by start time
                # For originals that weren't canceled/no-show, they produce revenue as well.
                # We treat all completions as production.
                self.ledger.realized_production += float(appt.revenue_true)
                # If this appt occupies a gap slot, assign realized to that slot to compute lost later
                for slot in self.gap_slots.values():
                    if slot.start == appt.start and slot.end == appt.end and slot.provider_id == appt.provider_id and slot.realized_value == 0.0:
                        slot.realized_value = float(appt.revenue_true)
                        break
                self.event_rows.append({
                    "time": t.isoformat(),
                    "event_type": "COMPLETE",
                    "appt_id": appt.appt_id,
                    "slot_start": appt.start.isoformat(),
                    "slot_end": appt.end.isoformat(),
                    "realized_value": appt.revenue_true
                })
                # appointment completion consumes it (no further events needed)
                appt.exists = False

        # End of horizon: compute lost-from-gaps
        lost = 0.0
        for slot in self.gap_slots.values():
            lost += max(0.0, float(slot.expected_value) - float(slot.realized_value))
        self.ledger.lost_from_gaps = float(lost)

        return WorldResult(ledger=self.ledger, event_rows=self.event_rows)
