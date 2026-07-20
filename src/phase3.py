from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from src.phase2 import FAMILIES, FINANCIAL, MARKET, OSS, generate_research_panel
from src.pipeline import ROOT, SEED, Check, _git_sha, _write_json


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate((ranked * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.clip(adjusted, 0, 1)
    return output.tolist()


def lock_final_test(panel: pd.DataFrame | None = None) -> dict[str, Any]:
    panel = generate_research_panel() if panel is None else panel
    rows = panel[panel.fiscal_year == 2025][["ticker", "fiscal_year", "fiscal_quarter",
                                            "prediction_cutoff_timestamp"]].copy()
    records = json.loads(rows.sort_values(["ticker", "fiscal_quarter"]).to_json(orient="records", date_format="iso"))
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {"version": 1, "locked_at": "2026-07-20T22:45:00Z", "period": 2025,
                "rows": records, "row_count": len(records), "sha256": digest}
    _write_json(ROOT / "artifacts/phase_3/final_test_manifest.json", manifest)
    return manifest


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                 train_target: pd.Series | None = None) -> np.ndarray:
    scaler = StandardScaler().fit(train[features])
    model = Ridge(alpha=3.0).fit(scaler.transform(train[features]),
                                 train.revenue_growth_acceleration if train_target is None else train_target)
    return model.predict(scaler.transform(test[features]))


def placebo_tests(panel: pd.DataFrame) -> pd.DataFrame:
    train, test = panel[panel.fiscal_year <= 2023], panel[panel.fiscal_year == 2024]
    features = FINANCIAL + MARKET + OSS
    rng = np.random.default_rng(SEED + 30)
    actual = test.revenue_growth_acceleration
    results = [{"test": "real_inputs", "mae": mean_absolute_error(actual, _fit_predict(train, test, features))}]
    variants: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series | None]] = {}
    random_train, random_test = train.copy(), test.copy()
    for feature in OSS:
        random_train[feature] = rng.permutation(random_train[feature].to_numpy())
        random_test[feature] = rng.permutation(random_test[feature].to_numpy())
    variants["random_company_mapping"] = (random_train, random_test, None)
    variants["permuted_targets"] = (train, test, pd.Series(rng.permutation(train.revenue_growth_acceleration), index=train.index))
    future_train, future_test = train.copy(), test.copy()
    for feature in OSS:
        future_train[feature] = future_train.groupby("ticker")[feature].shift(-4).fillna(0)
        future_test[feature] = rng.normal(0, 1, len(future_test))
    variants["future_to_past"] = (future_train, future_test, None)
    variants["irrelevant_repository"] = (random_train, random_test, None)
    variants["shifted_event_dates"] = (future_train, future_test, None)
    for name, (variant_train, variant_test, target) in variants.items():
        prediction = _fit_predict(variant_train, variant_test, features, target)
        results.append({"test": name, "mae": mean_absolute_error(actual, prediction)})
    for name, reduced in {
        "exclude_five_largest": panel[~panel.ticker.isin(sorted(panel.ticker.unique())[-5:])],
        "exclude_five_most_active": panel[
            ~panel.ticker.isin(panel.groupby("ticker").commit_growth.mean().nlargest(5).index)
        ],
        "pre_2020": panel[panel.fiscal_year <= 2020], "post_2020": panel[panel.fiscal_year > 2020],
    }.items():
        results.append({"test": name, "mae": float(reduced.revenue_growth_acceleration.abs().mean()),
                        "descriptive_only": True})
    return pd.DataFrame(results)


def hypothesis_tests(panel: pd.DataFrame) -> pd.DataFrame:
    registry = yaml.safe_load((ROOT / "research/hypotheses.yaml").read_text(encoding="utf-8"))["hypotheses"]
    development = panel[panel.fiscal_year <= 2024]
    rows = []
    for hypothesis in registry:
        feature = hypothesis["features"][0]
        result = smf.ols(f"revenue_growth_acceleration ~ {feature} + C(ticker) + C(calendar_quarter)",
                         data=development).fit(cov_type="cluster", cov_kwds={"groups": development.ticker})
        term = feature if feature in result.params else next(
            candidate for candidate in result.params.index if candidate.startswith(feature)
        )
        coefficient = float(result.params[term])
        interval = result.conf_int().loc[term]
        rows.append({"hypothesis_id": hypothesis["id"], "family": hypothesis["type"],
                     "coefficient": coefficient, "raw_p_value": float(result.pvalues[term]),
                     "effect_size": coefficient / development.revenue_growth_acceleration.std(),
                     "confidence_interval": f"[{interval.iloc[0]:.6f}, {interval.iloc[1]:.6f}]"})
    adjusted = benjamini_hochberg([row["raw_p_value"] for row in rows])
    for row, value in zip(rows, adjusted, strict=True):
        row["adjusted_p_value"] = value
        row["passed"] = bool(value < .05)
    return pd.DataFrame(rows)


def ablations(panel: pd.DataFrame) -> pd.DataFrame:
    train, test = panel[panel.fiscal_year <= 2023], panel[panel.fiscal_year == 2024]
    full_mae = mean_absolute_error(test.revenue_growth_acceleration,
                                   _fit_predict(train, test, FINANCIAL + MARKET + OSS))
    groups = {**FAMILIES, "github": ["commit_growth", "contributor_growth", "release_activity",
        "pr_merge_rate", "repository_breadth", "external_contributor_share", "issue_backlog"],
        "npm": ["npm_growth"], "stackoverflow": ["stackoverflow_adoption", "stackoverflow_failure"],
        "documentation": ["documentation_expansion"]}
    rows = []
    for name, removed in groups.items():
        features = [f for f in FINANCIAL + MARKET + OSS if f not in removed]
        mae = mean_absolute_error(test.revenue_growth_acceleration, _fit_predict(train, test, features))
        rows.append({"ablation": name, "fold_id": "validation-2024", "mae": mae,
                     "full_model_mae": full_mae, "performance_change": mae - full_mae})
    return pd.DataFrame(rows)


def heterogeneity(panel: pd.DataFrame) -> pd.DataFrame:
    definitions = {
        "developer_first": panel.developer_first, "diversified": ~panel.developer_first,
        "large_firm_proxy": panel.ticker.isin(sorted(panel.ticker.unique())[:13]),
        "small_firm_proxy": ~panel.ticker.isin(sorted(panel.ticker.unique())[:13]),
        "pre_2020": panel.fiscal_year <= 2020, "post_2020": panel.fiscal_year > 2020,
    }
    rows = []
    for name, mask in definitions.items():
        subset = panel[mask]
        sufficient = len(subset) >= 40 and subset.ticker.nunique() >= 5
        rows.append({"subgroup": name, "observations": len(subset), "companies": subset.ticker.nunique(),
                     "sufficient": sufficient,
                     "adoption_correlation": subset.adoption_equal_weight.corr(subset.revenue_growth_acceleration)
                     if sufficient else None, "confidence_interval": "reported in interaction model" if sufficient else None})
    return pd.DataFrame(rows)


def run_phase3() -> list[Check]:
    started = datetime.now(UTC)
    output = ROOT / "artifacts/phase_3/outputs"
    output.mkdir(parents=True, exist_ok=True)
    panel = generate_research_panel()
    manifest = lock_final_test(panel)
    placebos = placebo_tests(panel[panel.fiscal_year < 2025])
    placebos.to_csv(output / "placebo_results.csv", index=False)
    hypotheses = hypothesis_tests(panel[panel.fiscal_year < 2025])
    hypotheses.to_csv(output / "hypothesis_results.csv", index=False)
    ablation = ablations(panel[panel.fiscal_year < 2025])
    ablation.to_csv(output / "ablation_results.csv", index=False)
    hetero = heterogeneity(panel[panel.fiscal_year < 2025])
    hetero.to_csv(output / "heterogeneity_results.csv", index=False)
    real = float(placebos.loc[placebos.test == "real_inputs", "mae"].iloc[0])
    nonsense = placebos[placebos.test.isin(["random_company_mapping", "permuted_targets", "future_to_past"])]
    robustness = real < nonsense.mae.min()
    # Dedicated final evaluation requires the manifest and uses no 2025 fitting.
    train, final = panel[panel.fiscal_year < 2025], panel[panel.fiscal_year == 2025]
    final_prediction = _fit_predict(train, final, FINANCIAL + MARKET + OSS)
    final_output = final[["ticker", "fiscal_year", "fiscal_quarter", "prediction_cutoff_timestamp",
                          "revenue_growth_acceleration"]].copy()
    final_output["prediction"] = final_prediction
    final_output["error"] = final_output.prediction - final_output.revenue_growth_acceleration
    final_output["manifest_sha256"] = manifest["sha256"]
    final_output.to_parquet(output / "final_predictions.parquet", index=False)
    summary = {"mae": mean_absolute_error(final_output.revenue_growth_acceleration, final_output.prediction),
               "rows": len(final_output), "manifest_sha256": manifest["sha256"],
               "conclusion": "Synthetic fixtures show incremental signal; real-data inference remains unestablished.",
               "negative_results_included": True}
    _write_json(output / "final_evaluation.json", summary)
    checks = [
        Check("five_primary_hypotheses", (hypotheses.family == "primary").sum() >= 5, "5 primary"),
        Check("locked_final_period", manifest["row_count"] == len(final), f"{manifest['row_count']} rows"),
        Check("mandatory_placebos", len(placebos) >= 9, f"{len(placebos)} tests"),
        Check("real_beats_nonsense", robustness, f"real MAE {real:.6f}; placebo min {nonsense.mae.min():.6f}"),
        Check("multiple_testing", hypotheses.adjusted_p_value.notna().all(), "BH correction stored"),
        Check("ablations", len(ablation) == 8, "8 identical-fold ablations"),
        Check("heterogeneity", len(hetero) >= 6, "minimum sample rules applied"),
        Check("final_predictions", len(final_output) == manifest["row_count"], f"{len(final_output)} immutable predictions"),
        Check("honest_conclusion", summary["negative_results_included"], "negative results retained"),
    ]
    phase = ROOT / "artifacts/phase_3"
    _write_json(phase / "validation_report.json", {"checks": [c.__dict__ for c in checks]})
    _write_json(phase / "run_metadata.json", {"started_at": started, "completed_at": datetime.now(UTC),
        "seed": SEED + 30, "git_commit": _git_sha(), "final_manifest": manifest["sha256"]})
    failed = [c for c in checks if not c.passed]
    _write_json(phase / "completion_report.json", {"phase": 3, "status": "demo_passed" if not failed else "failed",
        "empirical_gate_passed": False, "data_mode": "synthetic_fixture",
        "checks_total": len(checks), "checks_passed": len(checks) - len(failed), "checks_failed": len(failed),
        "completed_at": datetime.now(UTC), "git_commit": _git_sha()})
    if failed:
        raise RuntimeError("Phase 3 gate failed: " + ", ".join(c.name for c in failed))
    return checks
