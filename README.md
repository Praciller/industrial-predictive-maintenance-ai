# Industrial Predictive Maintenance AI

A small, reproducible AI engineering portfolio project. It generates deterministic **synthetic** hourly readings for three machines (vibration, temperature, current, RPM), creates an explicit `failure_next_24h` target, compares a classical classifier with a fixed-threshold heuristic, and reports held-out metrics.

**This is a software demonstration, not validated predictive maintenance.** The signals, fault episodes, labels, and resulting scores are synthetic and should not be interpreted as real-world efficacy, safety guidance, or an operating threshold.

## Recruiter quickstart

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --extra dev --extra api
uv run pytest
uv run ruff check .
uv run industrial-pm demo
```

The CLI writes `artifacts/synthetic_sensor_data.csv`, `artifacts/metrics.json`, and `artifacts/model.joblib`. These generated files are ignored by git. Run `uv run industrial-pm demo --hours 2160 --seed 42` to reproduce the default 90-day-per-machine dataset.

### Optional API

```powershell
uv sync --extra api
uv run uvicorn industrial_pm.api:app --app-dir src
```

`GET /health` reports service and artifact availability. `POST /predict` accepts a strict JSON sensor record and requires an offset-aware UTC timestamp. Without `artifacts/model.joblib`, prediction returns HTTP 503 with `{"status":"unavailable", ...}`, while `/health` still returns 200 with `model_available: false`. With an artifact, it returns a model score, not a calibrated probability or validated risk estimate. Optional `history` accepts up to five preceding hourly sensor records for the same machine, oldest first. Training and inference use the same six-observation transform. Omitting history produces a one-reading cold start. Supply all five prior hours to reproduce a full window; `history_complete` in the response is `true` only then.

## What this demonstrates

- A seeded, deterministic synthetic generator with both positive and negative forward labels.
- Backward-only per-machine rolling features.
- Asset-disjoint, strictly chronological train/test split, with no timestamp overlap.
- Scikit-learn classifier and transparent, fixed-threshold heuristic baseline.
- Precision, recall, F1, average precision (PR-AUC summary), confusion counts, and their denominators.
- Optional schema-validated FastAPI endpoint with explicit missing-model behavior.

See [reproducible synthetic evaluation](docs/synthetic-evaluation.md), [architecture](docs/architecture.md), and [limitations](docs/limitations.md).

## Recruiter demo site

**[Open the interactive recruiter demo](https://praciller.github.io/industrial-predictive-maintenance-ai/)**. GitHub Pages hosts the accessible, read-only threshold explorer with evidence built from held-out synthetic model scores. Its model does **not** execute in the browser: the JSON artifact is reproducibly generated with `uv run industrial-pm-static-demo` and published from `static/` after passing CI. This is not real machine telemetry, a calibrated probability, or a deployment-ready maintenance policy. The Pages site was verified with headless Chrome at 390px and 1365px after the 2026-11-01 release.

## License

MIT. See [LICENSE](LICENSE).
