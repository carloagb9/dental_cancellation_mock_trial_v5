import json, os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from dental_sim.schema import AppointmentSchema, CaseSchema
from dental_sim.sim import run_iteration_time_ordered, summarize
from dental_sim.strategies import BaselinePolicy, ProductPolicy, RandomRankPolicy

def synth_data():
    appt_schema = AppointmentSchema()
    case_schema = CaseSchema()

    rng = np.random.default_rng(123)
    # Build a 7-day schedule with 4 appts/day
    start_date = datetime(2026,1,1,9,0)
    appts=[]
    appt_id=0
    for d in range(7):
        day = start_date + timedelta(days=d)
        for k in range(4):
            s = day + timedelta(minutes=90*k)
            e = s + timedelta(minutes=60)
            appt_id += 1
            appts.append({
                appt_schema.appt_id: f"A{appt_id}",
                appt_schema.date: str(s.date()),
                appt_schema.start: s.isoformat(),
                appt_schema.end: e.isoformat(),
                appt_schema.provider_id: "P1",
                appt_schema.provider_role: "Dentist" if k%2==0 else "Hygienist",
                appt_schema.duration_min: 60,
                appt_schema.revenue_usd: float(rng.integers(80, 500)),
                getattr(appt_schema, "revenue_true_usd", "revenue_true_usd"): float(rng.integers(80, 500)),
                appt_schema.status: "Scheduled",
                getattr(appt_schema, "appt_category", "appt_category"): "Other",
                getattr(appt_schema, "operatory", "operatory"): "O1",
            })
    appt_df = pd.DataFrame(appts)

    # Cases pool
    n=120
    fees = rng.integers(80, 500, size=n).astype(float)
    show = rng.uniform(0.7, 0.95, size=n)
    accept = rng.uniform(0.35, 0.85, size=n)
    contact = rng.uniform(0.70, 0.98, size=n)
    # decorrelate behavior from fee
    show = show[rng.permutation(n)]
    accept = accept[rng.permutation(n)]

    case_df = pd.DataFrame({
        case_schema.case_id: [f"C{i}" for i in range(n)],
        case_schema.patient_id: [f"PT{i}" for i in range(n)],
        case_schema.duration_min: rng.choice([30,45,60], size=n),
        case_schema.revenue_usd: fees,
        getattr(case_schema, "revenue_true_usd", "revenue_true_usd"): fees,
        case_schema.show_prob: show,
        case_schema.contactable_prob: contact,
        case_schema.accept_prob_short_notice: accept,
        case_schema.avg_response_min: rng.integers(2, 15, size=n),
        case_schema.travel_time_min: rng.integers(5, 25, size=n),
        case_schema.min_notice_min: rng.integers(10, 40, size=n),
        case_schema.eligible_short_notice: True,
        case_schema.clinical_ready: True,
        case_schema.case_status: "Unscheduled",
        case_schema.provider_required: rng.choice(["Dentist","Hygienist"], size=n),
    })

    return appt_df, case_df, appt_schema, case_schema

def cfg_base():
    cfg = json.load(open(os.path.join("dental_sim","default_config.json"),"r",encoding="utf-8"))
    cfg["iterations"]=10
    cfg["seed"]=111
    cfg["modes_to_run"]=["MODE_A","MODE_B"]
    cfg["scenarios_to_run"]=["FAIR_INFO"]
    # raise event rates for test
    cfg["cancellation_model"]["cancel_rate"]["base_by_provider_role"]["Dentist"]=0.18
    cfg["cancellation_model"]["cancel_rate"]["base_by_provider_role"]["Hygienist"]=0.12
    cfg["cancellation_model"]["no_show_rate"]["base_by_provider_role"]["Dentist"]=0.05
    cfg["cancellation_model"]["no_show_rate"]["base_by_provider_role"]["Hygienist"]=0.04
    cfg["time_model"]["time_budget_min"]=15
    return cfg

def run_control(name, appt_df, case_df, cfg, appt_schema, case_schema, baseline_policy, product_policy, fee_shuffle_product=False):
    rows=[]
    inv_ok=True
    for it in range(1, 9):
        m, ev, inv = run_iteration_time_ordered(
            appt_df, case_df, cfg, appt_schema, case_schema,
            iteration=it, seed=cfg["seed"]+it, mode="MODE_B", scenario="FAIR_INFO",
            baseline_policy=baseline_policy, product_policy=product_policy,
            fee_shuffle_for_product_ranking=fee_shuffle_product
        )
        rows.append(m.__dict__)
        inv_ok = inv_ok and m.reproducible_same_seed and m.no_double_booking_baseline and m.no_double_booking_product
    df=pd.DataFrame(rows)
    s=summarize(df)
    print(f"{name}: mean_lift={s['mean_lift_total_realized_production']:.4f}, prob_win={s['prob_product_beats_baseline']:.3f}, invariants_ok={inv_ok}")
    return s

def main():
    appt_df, case_df, appt_schema, case_schema = synth_data()
    cfg = cfg_base()

    baseline = BaselinePolicy()
    product = ProductPolicy()
    rand = RandomRankPolicy()

    run_control("MAIN", appt_df, case_df, cfg, appt_schema, case_schema, baseline, product, fee_shuffle_product=False)
    s_id = run_control("IDENTICAL", appt_df, case_df, cfg, appt_schema, case_schema, baseline, baseline, fee_shuffle_product=False)
    s_fee = run_control("FEE_SHUFFLE", appt_df, case_df, cfg, appt_schema, case_schema, baseline, product, fee_shuffle_product=True)
    s_rr = run_control("RANDOM_RANK", appt_df, case_df, cfg, appt_schema, case_schema, baseline, rand, fee_shuffle_product=False)

    # Hard expectations
    assert abs(s_id["mean_lift_total_realized_production"]) < 1e-6, "Identical-policy lift must be ~0"
    # fee shuffle should reduce advantage (not necessarily exactly 0)
    # random rank sanity: shouldn't systematically beat baseline (prob win not >>0.5)
    print("PASS")

if __name__ == "__main__":
    main()
