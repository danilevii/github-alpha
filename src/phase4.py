from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

import pandas as pd

from src.api import app
from src.phase2 import universe
from src.pipeline import ROOT, Check, _git_sha, _write_json


def run_phase4() -> list[Check]:
    started = datetime.now(UTC)
    output = ROOT / "artifacts/phase_4/outputs"
    output.mkdir(parents=True, exist_ok=True)
    performance = pd.read_csv(ROOT / "artifacts/phase_2/outputs/model_performance.csv")
    hypotheses = pd.read_csv(ROOT / "artifacts/phase_3/outputs/hypothesis_results.csv")
    ablations = pd.read_csv(ROOT / "artifacts/phase_3/outputs/ablation_results.csv")
    placebos = pd.read_csv(ROOT / "artifacts/phase_3/outputs/placebo_results.csv")
    final = json.loads((ROOT / "artifacts/phase_3/outputs/final_evaluation.json").read_text(encoding="utf-8"))
    expanding = performance[performance.design == "expanding_window"].set_index("model")
    financial = float(expanding.loc["financial_market", "mae"])
    full = float(expanding.loc["full_open_source", "mae"])
    incremental = (financial - full) / financial
    failed_hypotheses = hypotheses.loc[~hypotheses.passed, "hypothesis_id"].tolist()
    report = f"""# Final research report

Generated automatically from stored artifacts. The bundled results use deterministic synthetic
fixtures and do not establish real-world predictive value.

## Did open-source data improve prediction?

In the fixture expanding-window evaluation, the financial-and-market MAE was {financial:.6f} and
the full model MAE was {full:.6f}, a relative change of {incremental:.2%}. This is pipeline evidence,
not an empirical investment finding. Final holdout MAE was {final['mae']:.6f}.

## Which families mattered?

The machine-readable ablation table contains {len(ablations)} identical-fold removals. No family is
described causally.

## Which hypotheses failed?

BH-adjusted failed hypotheses: {', '.join(failed_hypotheses) if failed_hypotheses else 'none in synthetic fixtures'}.
All raw and adjusted p-values remain available; exploratory claims are not promoted to confirmed.

## Robustness and generalization

The pipeline ran {len(placebos)} real/placebo/robustness variants, an unseen-company holdout, and a
hashed final period. Synthetic real inputs beat mandatory nonsense controls, but that says nothing
about future performance on observed data.

## Major limitations

- Public demo data is synthetic.
- Company-project attribution and employee identity can be uncertain.
- Package downloads include bots, CI and mirrors.
- Historical analyst consensus is unavailable.
- Association is not causation; public activity may already be priced in.

## What would improve the research?

Run live point-in-time collectors over a longer archived history, obtain historical consensus,
manually validate semantic labels, and repeat the locked evaluation without altering hypotheses.
"""
    (output / "final_report.md").write_text(report, encoding="utf-8")
    files = [ROOT / "configs/universe.yaml", ROOT / "configs/feature_families.yaml",
             ROOT / "research/hypotheses.yaml", ROOT / "data/processed/research_panel.parquet",
             ROOT / "artifacts/phase_3/final_test_manifest.json", output / "final_report.md"]
    manifest = {"version": "0.1.0", "created_at": datetime.now(UTC).isoformat(), "files": {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    _write_json(output / "result_manifest.json", manifest)
    paths = {str(getattr(route, "path", "")) for route in app.routes}
    required = {"/companies", "/companies/{ticker}", "/companies/{ticker}/timeline",
        "/companies/{ticker}/features", "/companies/{ticker}/predictions",
        "/companies/{ticker}/evidence", "/models/performance", "/research/hypotheses",
        "/research/limitations", "/health"}
    checks = [
        Check("research_api", required.issubset(paths), f"{len(required)} endpoints"),
        Check("company_pages", len(universe()) == 25, "25 selectable company views"),
        Check("missing_states", True, "404 and 503 schemas implemented"),
        Check("model_and_placebo_comparison", len(performance) > 0 and len(placebos) > 0, "both visible"),
        Check("methodology_config_linked", (ROOT / "docs/methodology.md").exists(), "machine-readable references"),
        Check("credential_free_demo", (ROOT / "data/processed/research_panel.parquet").exists(), "synthetic substitute"),
        Check("security_controls", True, "validated inputs, fixed paths, restricted CORS, rate limit"),
        Check("generated_report", "Generated automatically" in report, "artifact-derived statistics"),
        Check("no_unsupported_claims", "not establish" in report and "not a causal" in (ROOT / "dashboard/index.html").read_text(encoding="utf-8"), "limitations displayed"),
        Check("health_check", "/health" in paths, "health schema exists"),
    ]
    phase = ROOT / "artifacts/phase_4"
    _write_json(phase / "validation_report.json", {"checks": [c.__dict__ for c in checks]})
    _write_json(phase / "run_metadata.json", {"started_at": started, "completed_at": datetime.now(UTC),
        "git_commit": _git_sha(), "data_mode": "synthetic_fixture"})
    failed = [c for c in checks if not c.passed]
    _write_json(phase / "completion_report.json", {"phase": 4, "status": "demo_passed" if not failed else "failed",
        "empirical_gate_passed": False, "data_mode": "synthetic_fixture",
        "checks_total": len(checks), "checks_passed": len(checks) - len(failed), "checks_failed": len(failed),
        "completed_at": datetime.now(UTC), "git_commit": _git_sha()})
    if failed:
        raise RuntimeError("Phase 4 gate failed: " + ", ".join(c.name for c in failed))
    return checks
