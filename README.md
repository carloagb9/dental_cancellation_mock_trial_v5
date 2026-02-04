# Dental Cancellation Recovery Mock Trial — Time-Ordered (v4)

This version fixes two critical issues:

1) **Mode B is time-ordered and schedule-mutating** (valid move-ups).
2) **Revenue accounting is ledger-correct** via total realized 90-day production.

## Modes
### Mode A — Unscheduled-only, no displacement
- Fill gaps using **unscheduled cases only**
- No move-ups allowed

### Mode B — Move-ups allowed, with schedule mutation
- Candidate pool: **unscheduled cases + eligible move-ups from current future schedule**
- If a move-up is booked:
  - The original future appointment is removed immediately (cannot later cancel/no-show)
  - A downstream gap is created at its old slot and enters the chronological event queue

## Primary metric (ledger-correct)
Per policy-world we compute:
- **TOTAL realized production over 90 days** (sum of completed appointments’ realized revenue)
- TOTAL lost production from unfilled gaps (diagnostic)
- TOTAL displacement value/count (diagnostic)

Primary comparison:
- `lift = total_realized_production(Product) - total_realized_production(Baseline)`

## Strict input validation
Before any run, the runner prints a **Schema OK report**:
- required columns present (or missing)
- datatypes (datetime parse, numeric durations, probs in [0,1])
- uniqueness checks
Optional: `--colmap` JSON mapping file.

## Run
```bash
python run_mock_trial.py \
  --appointment_book appointment_book_90d_v3_2.csv \
  --case_master case_master_3200_v3_2.csv \
  --event_log_template event_log_template_v3_2.csv \
  --out_dir ./out
```

Outputs per run folder:
- `iterations.csv`
- `summary.json`
- `sample_event_log_iteration_000001.csv`
- `invariants_iteration_000001.json`

Negative controls:
- IDENTICAL_POLICY (must be ~0)
- FEE_SHUFFLE_PRODUCT_RANKING (product advantage collapses)
- RANDOM_RANK_SANITY (should not systematically beat baseline)
