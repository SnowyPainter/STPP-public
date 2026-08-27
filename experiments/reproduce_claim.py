"""Recompute every numerical result quoted in docs/claim.md.

This script deliberately reads per-seed/per-case outputs, reruns aggregation,
and checks the rounded values in the manuscript.  It exits non-zero when a
quoted number can no longer be obtained from the retained experiment outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "experiments" / "real_world_count_importance"
OUT = REAL / "outputs"
DIAGNOSTICS = ROOT / "experiments" / "conditional_cardinality_diagnostics" / "outputs"
EXTENSION = ROOT / "experiments" / "model_family_extension" / "outputs"
PROTOCOL = ROOT / "experiments" / "conditional_count_protocol" / "outputs"
STARCRAFT = OUT / "starcraft" / "aggregate" / "model_summary.csv"
SEEDS = [7, 17, 37]
INPUT_HASHES = {
    "data/earthquake/processed/events.parquet": "8809a965966d2d534948fd354833b0cdad915c90e67c782191990069ed7bdc74",
    "data/citibike/raw/data_train.pkl": "3864ca8fc1bd2fcd5558bab7a76c6653c43a58355bf67e053e08569015c5bca7",
    "data/citibike/raw/data_val.pkl": "c6ee9f90a0d4e39692fa2b707b653bf6cb7fdd87f0bed359240e4701e6a47b22",
    "data/citibike/raw/data_test.pkl": "d5d01a464f5f374cdb44c3296c052453b674080c3da1a3a804a936a6faed3833",
    "data/starcraft/processed/events.parquet": "82fe8856864be21c950d45a07e5db2e3a65995edce87994decb01e6209ec26b8",
}


def close(actual: float, expected: float, digits: int, claim: str) -> None:
    if round(float(actual), digits) != round(float(expected), digits):
        raise AssertionError(
            f"{claim}: obtained {actual}, manuscript expects {expected} at {digits} decimals"
        )


def activity_extremes(dataset: str, model: str) -> dict[str, float]:
    frames = [
        pd.read_csv(OUT / dataset / f"{model}_seed{seed}_activity_calibration.csv")
        for seed in SEEDS
    ]
    data = pd.concat(frames, ignore_index=True)
    grouped = data.groupby("activity_bin", sort=True)[
        ["recent_count_mean", "observed_mean", "predicted_mean"]
    ].mean()
    quiet, active = grouped.iloc[0], grouped.iloc[-1]
    return {
        "quiet_observed": quiet.observed_mean,
        "quiet_predicted": quiet.predicted_mean,
        "active_history": active.recent_count_mean,
        "active_observed": active.observed_mean,
        "active_predicted": active.predicted_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-aggregate", action="store_true")
    args = parser.parse_args()
    for relative, expected_hash in INPUT_HASHES.items():
        path = ROOT / relative
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise AssertionError(f"input changed: {relative}: {actual_hash}")
    if not args.skip_aggregate:
        subprocess.run([sys.executable, str(REAL / "summarize.py")], cwd=ROOT, check=True)

    summary = pd.read_csv(OUT / "aggregate" / "model_summary.csv").set_index(
        ["dataset", "model"]
    )
    expected = {
        ("earthquake", "psd"): (3.833, 3.972, 0.259, 0.406, 0.081, 2.101, 0.131),
        ("earthquake", "eventflow"): (3.833, 4.016, 0.077, 0.454, 0.075, 2.058, 0.020),
        ("citibike", "psd"): (59.581, 53.537, 0.534, -0.215, 0.115, 11.164, 0.068),
        ("citibike", "eventflow"): (59.581, 57.644, 0.908, -0.008, 0.398, 9.894, 0.825),
    }
    fields = [
        "observed_mean", "predicted_mean_mean", "predicted_mean_seed_sd",
        "activity_bin_slope_mean", "activity_bin_slope_seed_sd",
        "count_mae_mean", "count_mae_seed_sd",
    ]
    for key, values in expected.items():
        row = summary.loc[key]
        for field, value in zip(fields, values):
            close(row[field], value, 3, f"main table {key} {field}")

    extremes = {model: activity_extremes("earthquake", model) for model in ["psd", "eventflow"]}
    for model in extremes:
        close(extremes[model]["active_history"], 7.17, 2, f"{model} active history")
        close(extremes[model]["active_observed"], 7.33, 2, f"{model} active truth")
        close(extremes[model]["quiet_observed"], 3.33, 2, f"{model} quiet truth")
    close(extremes["psd"]["active_predicted"], 5.52, 2, "PSD active prediction")
    close(extremes["eventflow"]["active_predicted"], 5.75, 2, "EventFlow active prediction")
    close(extremes["psd"]["quiet_predicted"], 3.63, 2, "PSD quiet prediction")
    close(extremes["eventflow"]["quiet_predicted"], 3.70, 2, "EventFlow quiet prediction")

    decision = pd.read_csv(OUT / "aggregate" / "citibike_decision_summary.csv")
    quoted_losses = {
        "history_knn_baseline": [9.20, 12.29, 16.97],
        "marginal_baseline": [11.66, 14.84, 19.53],
        "psd": [11.36, 15.79, 22.49],
        "eventflow": [9.86, 13.71, 19.04],
    }
    for model, values in quoted_losses.items():
        rows = decision[decision.model == model].sort_values("underage_cost")
        for actual, expected_value in zip(rows.mean_loss_mean, values):
            close(actual, expected_value, 2, f"Citi Bike decision {model}")

    bootstrap = pd.read_csv(OUT / "aggregate" / "paired_count_mae_bootstrap.csv")
    bootstrap = bootstrap[(bootstrap.dataset == "citibike") &
                          (bootstrap.reference == "history_knn_baseline")].set_index("model")
    for model, values in {"psd": (2.03, 1.68, 2.39), "eventflow": (0.76, 0.48, 1.03)}.items():
        row = bootstrap.loc[model]
        for field, value in zip(["observed_difference", "ci95_low", "ci95_high"], values):
            close(row[field], value, 2, f"paired bootstrap {model} {field}")
        if int(row.bootstrap_repeats) != 10_000:
            raise AssertionError(f"paired bootstrap {model}: expected 10,000 repeats")

    synthetic = pd.read_csv(
        ROOT / "experiments/conditional_count_shrinkage/outputs/calibration_summary.csv"
    ).set_index(["model", "count_semantics"])
    for key, expected_values in {
        ("psd", "native"): (0.435, 6.321, 0.492),
        ("eventflow", "categorical_sample"): (1.238, 6.820, 0.517),
    }.items():
        rows = synthetic.loc[key]
        for column, value in zip(["slope", "marginal_predicted_mean", "conditional_mae"],
                                 expected_values):
            close(rows[column].mean(), value, 3, f"Hawkes {key} {column}")

    robustness = pd.read_csv(DIAGNOSTICS / "robustness_summary.csv").set_index(
        ["dataset", "model", "activity_feature", "requested_bins"]
    )
    expected_slopes = {
        ("earthquake", "psd", "recent_count", 5): 0.406,
        ("earthquake", "eventflow", "recent_count", 5): 0.454,
        ("citibike", "psd", "recent_count", 5): -0.215,
        ("citibike", "eventflow", "recent_count", 5): -0.008,
        ("citibike", "psd", "history_count", 5): 0.823,
        ("citibike", "eventflow", "history_count", 5): 1.308,
    }
    for key, value in expected_slopes.items():
        close(robustness.loc[key, "slope_mean"], value, 3, f"robustness {key}")

    diagnostic_bootstrap = pd.read_csv(DIAGNOSTICS / "bootstrap_aggregate.csv").set_index(
        ["dataset", "model", "metric"]
    )
    for key, values in {
        ("citibike", "psd", "response_slope"): (-0.369, -0.022),
        ("citibike", "eventflow", "response_slope"): (-0.223, 0.196),
    }.items():
        row = diagnostic_bootstrap.loc[key]
        close(row.ci95_low, values[0], 3, f"response bootstrap {key} low")
        close(row.ci95_high, values[1], 3, f"response bootstrap {key} high")

    extension = pd.read_csv(EXTENSION / "summary.csv").set_index(["dataset", "seed"])
    extension_expected = {
        "earthquake": (3.833, 1.458, 0.187, -0.063, 0.016, 2.558, 0.157),
        "citibike": (59.581, 55.539, 0.081, -0.009, 0.002, 10.831, 0.027),
    }
    for dataset, values in extension_expected.items():
        rows = extension.loc[dataset]
        actual = (
            rows.observed_mean.mean(), rows.predicted_mean.mean(), rows.predicted_mean.std(ddof=1),
            rows.activity_bin_slope.mean(), rows.activity_bin_slope.std(ddof=1),
            rows.count_mae.mean(), rows.count_mae.std(ddof=1),
        )
        for field, obtained, expected_value in zip(fields, actual, values):
            close(obtained, expected_value, 3, f"DeTPP {dataset} {field}")

    capacity = pd.concat([
        pd.read_csv(EXTENSION / "citibike" / f"detpp_seed{seed}_capacity.csv")
        for seed in SEEDS
    ]).groupby("underage_cost").mean(numeric_only=True)
    for actual, expected_value in zip(capacity.mean_loss, [10.85, 16.45, 28.88]):
        close(actual, expected_value, 2, "Citi Bike decision DeTPP")
    alarms = pd.concat([
        pd.read_csv(EXTENSION / "earthquake" / f"detpp_seed{seed}_alarm_curve.csv")
        for seed in SEEDS
    ]).groupby("train_quantile").mean(numeric_only=True)
    for actual, expected_value in zip(alarms.brier, [0.1954, 0.0625, 0.0417]):
        close(actual, expected_value, 4, "Earthquake decision DeTPP")

    starcraft = pd.read_csv(STARCRAFT).set_index("model")
    starcraft_expected = {
        "history_knn_baseline": (77.275, 74.846, 0.123, 18.692, 0.871, 0.696, 1.034),
        "psd": (77.275, 73.361, 3.204, 22.991, 0.238, 0.195, 0.282),
        "eventflow": (77.275, 76.183, 0.417, 19.500, 0.593, 0.453, 0.712),
        "detpp": (77.275, 97.210, 6.788, 27.864, 0.033, 0.011, 0.058),
    }
    starcraft_fields = [
        "observed_mean", "predicted_mean", "predicted_mean_seed_sd", "count_mae",
        "response_slope", "response_slope_ci95_low", "response_slope_ci95_high",
    ]
    for model, values in starcraft_expected.items():
        for field, expected_value in zip(starcraft_fields, values):
            close(starcraft.loc[model, field], expected_value, 3,
                  f"StarCraft {model} {field}")
    for model, values in {
        "psd": (-45.21, -57.13, -33.09),
        "eventflow": (-27.09, -38.40, -16.04),
    }.items():
        row = starcraft.loc[model]
        for field, expected_value in zip(
            ["contrast_error", "contrast_error_ci95_low", "contrast_error_ci95_high"], values
        ):
            close(row[field], expected_value, 2, f"StarCraft {model} {field}")
    observed_contrast = starcraft.iloc[0]
    for field, expected_value in zip(
        ["observed_contrast", "observed_contrast_ci95_low", "observed_contrast_ci95_high"],
        [58.87, 45.69, 71.45],
    ):
        close(observed_contrast[field], expected_value, 2, f"StarCraft {field}")

    comparison = pd.read_csv(PROTOCOL / "model_comparison.csv").set_index(["dataset", "model"])
    comparison_expected = {
        ("starcraft", "psd"): (17.870, 0.390, 16.120, 0.738, 23.083, 1.131),
        ("starcraft", "eventflow"): (17.194, 0.038, 14.007, 1.211, 20.295, 2.193),
        ("starcraft", "detpp"): (24.828, 2.611, 24.743, 2.588, 28.307, 2.810),
        ("citibike", "psd"): (8.277, 0.154, 8.036, 0.103, 11.180, 0.121, 15.890, 0.436),
        ("citibike", "eventflow"): (7.484, 0.059, 6.993, 0.500, 9.746, 0.859, 13.746, 0.927),
        ("citibike", "detpp"): (8.644, 0.032, 8.634, 0.036, 10.810, 0.038, 16.357, 0.148),
    }
    comparison_fields = [
        "marginal_crps_mean", "marginal_crps_std", "hc_crps_mean", "hc_crps_std",
        "count_mae_mean", "count_mae_std", "capacity_loss_u2_mean", "capacity_loss_u2_std",
    ]
    for key, values in comparison_expected.items():
        row = comparison.loc[key]
        for field, expected_value in zip(comparison_fields, values):
            close(row[field], expected_value, 3, f"central model comparison {key} {field}")

    pairing = pd.read_csv(PROTOCOL / "pairing_permutation.csv").set_index(
        ["dataset", "model", "permuted_fraction"]
    )
    pairing_expected = {
        ("citibike", "eventflow", 0.0): (7.440, 6.416, 12.675),
        ("citibike", "eventflow", 0.5): (7.440, 7.193, 14.016),
        ("citibike", "eventflow", 1.0): (7.440, 8.356, 16.284),
        ("starcraft", "eventflow", 0.0): (17.169, 13.414, np.nan),
        ("starcraft", "eventflow", 0.5): (17.169, 17.594, np.nan),
        ("starcraft", "eventflow", 1.0): (17.169, 19.579, np.nan),
    }
    for key, values in pairing_expected.items():
        row = pairing.loc[key]
        close(row.marginal_crps, values[0], 3, f"pairing {key} marginal")
        close(row.hc_crps, values[1], 3, f"pairing {key} conditional")
        close(row.marginal_change, 0.0, 12, f"pairing {key} invariant marginal")
        if not np.isnan(values[2]):
            close(row.capacity_loss_u2, values[2], 3, f"pairing {key} capacity")

    reversals = pd.read_csv(PROTOCOL / "rank_reversals.csv").set_index("dataset")
    for dataset in ["citibike", "starcraft"]:
        if int(reversals.loc[dataset, "pairwise_comparisons"]) != 36:
            raise AssertionError(f"{dataset} rank comparisons changed")
        if int(reversals.loc[dataset, "rank_reversals"]) != 2:
            raise AssertionError(f"{dataset} rank reversals changed")

    selections = pd.read_csv(PROTOCOL / "validation_selection.csv").set_index(
        ["scope", "dataset", "selection_criterion"]
    )
    marginal_choice = selections.loc[("all_forecasts", "starcraft", "marginal_crps")]
    conditional_choice = selections.loc[("all_forecasts", "starcraft", "hc_crps")]
    if marginal_choice.selected_model != "marginal_baseline" or int(marginal_choice.selected_seed) != 37:
        raise AssertionError("SC2EGSet marginal selection changed")
    if conditional_choice.selected_model != "history_knn_baseline" or int(conditional_choice.selected_seed) != 17:
        raise AssertionError("SC2EGSet conditional selection changed")
    for row, values, label in [
        (marginal_choice, (17.294, 17.329, 25.438), "marginal selection"),
        (conditional_choice, (17.234, 13.282, 18.702), "conditional selection"),
    ]:
        for field, value in zip(["test_marginal_crps", "test_hc_crps", "test_count_mae"], values):
            close(row[field], value, 3, f"{label} {field}")

    checkpoint_mean = pd.read_csv(PROTOCOL / "eventflow_checkpoint_selection_mean.csv").iloc[0]
    checkpoint_expected = {
        "test_marginal_crps_difference": -0.040,
        "test_hc_crps_difference": -0.608,
        "test_count_mae_difference": -1.023,
        "test_capacity_loss_u1_difference": -0.899,
        "test_capacity_loss_u2_difference": -1.125,
        "test_capacity_loss_u5_difference": -1.521,
    }
    for field, value in checkpoint_expected.items():
        close(checkpoint_mean[field], value, 3, f"checkpoint selection {field}")

    report = {
        "status": "PASS",
        "seeds": SEEDS,
        "source": "per-seed and per-case files under the retained experiment output directories",
        "input_sha256": INPUT_HASHES,
        "upstream_commits": {
            "EventFlow": "4c29a74ce9ed31405d1d247a9444d3259ea17b8d",
            "Point Set Diffusion": "16144a08058f63b434eeb102d446bbd5869c2173",
            "DEF (HoTPP; originally DeTPP)": "b1fcfbe36888e682dc69166a10fae432f53b0aef",
        },
        "checked": [
            "four model-summary rows", "Earthquake quiet/active bins",
            "twelve Citi Bike decision losses", "paired-bootstrap differences and intervals",
            "Hawkes conditional response", "activity-probe and bin robustness",
            "response-slope bootstrap intervals",
            "DEF model-family extension and downstream scores",
            "StarCraft aggregate, conditional-response, and replay-bootstrap results",
            "central marginal/history-paired CRPS model table",
            "history-pairing corruption, rank reversals, forecast selection, and checkpoint selection",
        ],
    }
    path = OUT / "aggregate" / "claim_audit.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
