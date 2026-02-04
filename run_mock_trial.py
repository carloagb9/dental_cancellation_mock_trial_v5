from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

from dental_sim.io import load_appointment_book, load_case_master, load_event_log_template, ensure_out_dir
from dental_sim.schema import AppointmentSchema, CaseSchema
from dental_sim.config_utils import load_config, freeze_config_to_out
from dental_sim.schema_validation import apply_column_mapping, validate_inputs, print_schema_report
from dental_sim.sim import run_iteration_time_ordered, summarize
from dental_sim.strategies import BaselinePolicy, ProductPolicy, RandomRankPolicy
from dental_sim.audit import fee_correlation_checks

def load_colmap(path: str) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_suite(appt_df, case_df, cfg, out_dir: Path, appt_schema, case_schema):
    cfg_hash = freeze_config_to_out(cfg, out_dir)

    # Input audits (fee correlation checks)
    corr = fee_correlation_checks(case_df, case_schema.revenue_usd, case_schema.accept_prob_short_notice, case_schema.show_prob)
    with open(out_dir / "input_audit.json", "w", encoding="utf-8") as f:
        json.dump({"config_hash": cfg_hash, **corr}, f, indent=2)

    iterations = int(cfg.get("iterations", 200))
    base_seed = int(cfg.get("seed", 42))

    runs = []
    baseline = BaselinePolicy()
    product = ProductPolicy()

    modes = cfg.get("modes_to_run", ["MODE_A", "MODE_B"])
    scenarios = cfg.get("scenarios_to_run", ["FAIR_INFO"])

    for mode in modes:
        for scenario in scenarios:
            iter_rows = []
            sample_event_log = None
            sample_invariants = None
            for it in range(1, iterations+1):
                seed = base_seed + it * 10007
                m, ev, inv = run_iteration_time_ordered(
                    appt_df, case_df, cfg, appt_schema, case_schema,
                    iteration=it, seed=seed, mode=mode, scenario=scenario,
                    baseline_policy=baseline, product_policy=product,
                    fee_shuffle_for_product_ranking=False
                )
                iter_rows.append(m.__dict__)
                if it == 1:
                    sample_event_log = ev
                    sample_invariants = inv

            iter_df = pd.DataFrame(iter_rows)
            summ = summarize(iter_df)

            run_name = f"{mode}__{scenario}__BASELINE_vs_PRODUCT"
            run_dir = out_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            iter_df.to_csv(run_dir / "iterations.csv", index=False)
            with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump({"config_hash": cfg_hash, **summ}, f, indent=2)

            if sample_event_log is not None:
                sample_event_log.to_csv(run_dir / "sample_event_log_iteration_000001.csv", index=False)
            if sample_invariants is not None:
                with open(run_dir / "invariants_iteration_000001.json", "w", encoding="utf-8") as f:
                    json.dump(sample_invariants, f, indent=2)

            runs.append({"run": run_name, **summ})

            # Negative controls
            nc = cfg.get("negative_controls", {})

            if nc.get("identical_policy", True):
                rows=[]
                for it in range(1, max(10, iterations//10)+1):
                    seed = base_seed + 900000 + it * 10007
                    m, _, _ = run_iteration_time_ordered(
                        appt_df, case_df, cfg, appt_schema, case_schema,
                        iteration=it, seed=seed, mode=mode, scenario=scenario,
                        baseline_policy=baseline, product_policy=baseline,
                        fee_shuffle_for_product_ranking=False
                    )
                    rows.append(m.__dict__)
                df = pd.DataFrame(rows)
                s = summarize(df)
                rn = f"{mode}__{scenario}__IDENTICAL_POLICY"
                rdir = out_dir / rn
                rdir.mkdir(parents=True, exist_ok=True)
                df.to_csv(rdir / "iterations.csv", index=False)
                with open(rdir / "summary.json", "w", encoding="utf-8") as f:
                    json.dump({"config_hash": cfg_hash, **s}, f, indent=2)
                runs.append({"run": rn, **s, "expectation": "lift ~= 0 (floating error only)"})

            if nc.get("fee_shuffle", True):
                rows=[]
                for it in range(1, max(10, iterations//10)+1):
                    seed = base_seed + 800000 + it * 10007
                    m, _, _ = run_iteration_time_ordered(
                        appt_df, case_df, cfg, appt_schema, case_schema,
                        iteration=it, seed=seed, mode=mode, scenario=scenario,
                        baseline_policy=baseline, product_policy=product,
                        fee_shuffle_for_product_ranking=True
                    )
                    rows.append(m.__dict__)
                df = pd.DataFrame(rows)
                s = summarize(df)
                rn = f"{mode}__{scenario}__FEE_SHUFFLE_PRODUCT_RANKING"
                rdir = out_dir / rn
                rdir.mkdir(parents=True, exist_ok=True)
                df.to_csv(rdir / "iterations.csv", index=False)
                with open(rdir / "summary.json", "w", encoding="utf-8") as f:
                    json.dump({"config_hash": cfg_hash, **s}, f, indent=2)
                runs.append({"run": rn, **s, "expectation": "product advantage collapses"})

            if nc.get("random_rank", True):
                rand = RandomRankPolicy()
                rows=[]
                for it in range(1, max(10, iterations//10)+1):
                    seed = base_seed + 700000 + it * 10007
                    m, _, _ = run_iteration_time_ordered(
                        appt_df, case_df, cfg, appt_schema, case_schema,
                        iteration=it, seed=seed, mode=mode, scenario=scenario,
                        baseline_policy=baseline, product_policy=rand,
                        fee_shuffle_for_product_ranking=False
                    )
                    rows.append(m.__dict__)
                df = pd.DataFrame(rows)
                s = summarize(df)
                rn = f"{mode}__{scenario}__RANDOM_RANK_SANITY"
                rdir = out_dir / rn
                rdir.mkdir(parents=True, exist_ok=True)
                df.to_csv(rdir / "iterations.csv", index=False)
                with open(rdir / "summary.json", "w", encoding="utf-8") as f:
                    json.dump({"config_hash": cfg_hash, **s}, f, indent=2)
                runs.append({"run": rn, **s, "expectation": "should not systematically beat baseline"})

    with open(out_dir / "runs_index.json", "w", encoding="utf-8") as f:
        json.dump({"config_hash": cfg_hash, "runs": runs}, f, indent=2)

    print("Wrote results to:", out_dir)

def main():
    ap = argparse.ArgumentParser(description="Dental cancellation recovery mock trial (Monte Carlo) v4 time-ordered")

    ap.add_argument("--appointment_book", required=True, help="Path to appointment_book CSV")
    ap.add_argument("--case_master", required=True, help="Path to case_master CSV")
    ap.add_argument("--event_log_template", required=True, help="Path to event_log_template CSV (used for column reference)")
    ap.add_argument("--config", default="dental_sim/default_config.json", help="Path to config JSON")
    ap.add_argument("--out_dir", default="./out", help="Output directory")
    ap.add_argument("--colmap", default="", help="Optional JSON column mapping file")

    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_out_dir(args.out_dir)

    appt_schema = AppointmentSchema()
    case_schema = CaseSchema()

    appt_df = load_appointment_book(args.appointment_book, appt_schema)
    case_df = load_case_master(args.case_master, case_schema)
    _ = load_event_log_template(args.event_log_template)

    # Apply column mapping if provided (simple)
    cm = load_colmap(args.colmap) if args.colmap else {}
    appt_df = apply_column_mapping(appt_df, cm.get("appointment_book", {}))
    case_df = apply_column_mapping(case_df, cm.get("case_master", {}))

    rep = validate_inputs(appt_df, case_df, appt_schema, case_schema)
    print_schema_report(rep)
    if not rep.ok:
        raise SystemExit("Schema validation failed. Fix inputs or provide a column mapping.")

    run_suite(appt_df, case_df, cfg, out_dir, appt_schema, case_schema)

if __name__ == "__main__":
    main()
