"""Compute exact fair CRPS, rankings, selection, and decision validity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]


def pairwise_absolute_mean(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    n = len(values)
    if n < 2:
        return 0.0
    weights = 2 * np.arange(n) - n + 1
    pair_sum = float(np.dot(weights, values))
    return 2.0 * pair_sum / (n * (n - 1))


def fair_crps_cases(samples: np.ndarray, observed: np.ndarray) -> np.ndarray:
    first = np.mean(np.abs(samples - observed[:, None]), axis=1)
    second = np.asarray([0.5 * pairwise_absolute_mean(row) for row in samples])
    return first - second


def marginal_crps(samples: np.ndarray, observed: np.ndarray) -> float:
    pooled = samples.reshape(-1).astype(np.float64)
    first = np.mean(np.abs(pooled[:, None] - observed[None, :]))
    # CRPS of the finite empirical pooled distribution: self-pairs are included
    # with zero distance, hence the pairwise denominator is M^2 rather than
    # the fair-ensemble denominator M(M-1).
    empirical_pair_mean = pairwise_absolute_mean(pooled) * (len(pooled) - 1) / len(pooled)
    return float(first - 0.5 * empirical_pair_mean)


def capacity_loss(samples: np.ndarray, observed: np.ndarray, underage: float) -> float:
    quantile = underage / (underage + 1.0)
    capacity = np.quantile(samples, quantile, axis=1, method="higher")
    losses = underage * np.maximum(observed - capacity, 0) + np.maximum(capacity - observed, 0)
    return float(np.mean(losses))


def load(path: Path):
    payload = np.load(path)
    return payload["samples"], payload["observed"]


def summarize_candidate(dataset, model, seed, split, path, costs):
    samples, observed = load(path)
    hc_cases = fair_crps_cases(samples, observed)
    row = {
        "dataset": dataset, "model": model, "seed": seed, "split": split,
        "cases": len(observed), "hc_crps": float(hc_cases.mean()),
        "marginal_crps": marginal_crps(samples, observed),
        "count_mae": float(np.mean(np.abs(samples.mean(1) - observed))),
    }
    if dataset == "citibike":
        for cost in costs:
            row[f"capacity_loss_u{cost:g}"] = capacity_loss(samples, observed, float(cost))
    return row, hc_cases


def paired_bootstrap(a, b, replicates, rng):
    n = len(a)
    draws = rng.integers(0, n, size=(replicates, n))
    delta = (a[draws] - b[draws]).mean(1)
    return float(np.mean(a - b)), float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = ROOT / cfg["output_dir"]
    rows, case_scores = [], {}
    for dataset in cfg["datasets"]:
        for model in cfg["models"]:
            for seed in cfg["seeds"]:
                for split in cfg["splits"]:
                    path = root / "samples" / dataset / f"{model}_seed{seed}_{split}.npz"
                    if not path.exists():
                        continue
                    row, scores = summarize_candidate(dataset, model, seed, split, path, cfg["underage_costs"])
                    rows.append(row)
                    case_scores[(dataset, model, seed, split)] = scores
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("no sample files found")
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / "candidate_metrics.csv", index=False)

    learned_test = frame[(frame["split"] == "test") & frame["model"].isin(cfg["selection_models"])]
    summary_metrics = ["marginal_crps", "hc_crps", "count_mae",
                       *[f"capacity_loss_u{float(cost):g}" for cost in cfg["underage_costs"]]]
    summary = (learned_test.groupby(["dataset", "model"], as_index=False)[summary_metrics]
               .agg(["mean", "std"]))
    summary.columns = ["_".join(part for part in column if part)
                       if isinstance(column, tuple) else column for column in summary.columns]
    summary = summary.rename(columns={"dataset_": "dataset", "model_": "model"})
    summary.to_csv(root / "model_comparison.csv", index=False)

    ranks = []
    for (dataset, split), group in frame.groupby(["dataset", "split"]):
        for metric in ["marginal_crps", "hc_crps", "count_mae"]:
            ordered = group.sort_values(metric)
            for rank, (_, row) in enumerate(ordered.iterrows(), 1):
                ranks.append({"dataset": dataset, "split": split, "metric": metric, "rank": rank,
                              "model": row.model, "seed": int(row.seed), "value": row[metric]})
    pd.DataFrame(ranks).to_csv(root / "candidate_rankings.csv", index=False)

    selection = []
    scopes = cfg.get("selection_scopes", {"learned": cfg["selection_models"]})
    for scope, models in scopes.items():
        candidates = frame[frame.model.isin(models)]
        for dataset in cfg["datasets"]:
            validation = candidates[(candidates.dataset == dataset) & (candidates.split == "val")]
            test = candidates[(candidates.dataset == dataset) & (candidates.split == "test")]
            if validation.empty or test.empty:
                continue
            for criterion in ["marginal_crps", "hc_crps"]:
                chosen = validation.loc[validation[criterion].idxmin()]
                matched = test[(test.model == chosen.model) & (test.seed == chosen.seed)]
                if matched.empty:
                    continue
                result = matched.iloc[0]
                record = {"scope": scope, "dataset": dataset, "selection_criterion": criterion,
                          "selected_model": chosen.model, "selected_seed": int(chosen.seed),
                          "validation_value": chosen[criterion], "test_marginal_crps": result.marginal_crps,
                          "test_hc_crps": result.hc_crps, "test_count_mae": result.count_mae}
                for cost in cfg["underage_costs"]:
                    key = f"capacity_loss_u{cost:g}"
                    if key in result:
                        record[f"test_{key}"] = result[key]
                selection.append(record)
    pd.DataFrame(selection).to_csv(root / "validation_selection.csv", index=False)

    validity, rng = [], np.random.default_rng(20260825)
    for dataset in cfg["datasets"]:
        for seed in cfg["seeds"]:
            key_m = (dataset, "marginal_baseline", seed, "test")
            key_h = (dataset, "history_knn_baseline", seed, "test")
            if key_m not in case_scores or key_h not in case_scores:
                continue
            mean, low, high = paired_bootstrap(case_scores[key_h], case_scores[key_m],
                                                int(cfg["bootstrap_replicates"]), rng)
            validity.append({"dataset": dataset, "seed": seed,
                             "comparison": "history_knn_minus_marginal", "hc_crps_difference": mean,
                             "ci_low": low, "ci_high": high})
    pd.DataFrame(validity).to_csv(root / "validity_bootstrap.csv", index=False)

    model_bootstrap = []
    for dataset in cfg["datasets"]:
        averaged = {}
        for model in cfg["selection_models"]:
            scores = [case_scores[(dataset, model, seed, "test")] for seed in cfg["seeds"]
                      if (dataset, model, seed, "test") in case_scores]
            if len(scores) == len(cfg["seeds"]):
                averaged[model] = np.mean(np.stack(scores), axis=0)
        for left_index, left in enumerate(cfg["selection_models"]):
            for right in cfg["selection_models"][left_index + 1:]:
                if left not in averaged or right not in averaged:
                    continue
                mean, low, high = paired_bootstrap(averaged[left], averaged[right],
                                                    int(cfg["bootstrap_replicates"]), rng)
                model_bootstrap.append({"dataset": dataset, "left_model": left,
                                        "right_model": right, "hc_crps_difference": mean,
                                        "ci_low": low, "ci_high": high,
                                        "bootstrap_replicates": int(cfg["bootstrap_replicates"])})
    pd.DataFrame(model_bootstrap).to_csv(root / "model_hc_bootstrap.csv", index=False)

    permutation = []
    for dataset in cfg["datasets"]:
        for model, seed in [("history_knn_baseline", 7), ("eventflow", 17)]:
            path = root / "samples" / dataset / f"{model}_seed{seed}_test.npz"
            if not path.exists():
                continue
            samples, observed = load(path)
            base_marginal = marginal_crps(samples, observed)
            n = len(observed)
            permutation_rng = np.random.default_rng(31000 + n)
            order = permutation_rng.permutation(n)
            for fraction in cfg["permutation_fractions"]:
                count = int(round(float(fraction) * n))
                mixed = samples.copy()
                selected = order[:count]
                if count > 1:
                    mixed[selected] = samples[np.roll(selected, 1)]
                permutation.append({"dataset": dataset, "model": model, "seed": seed,
                                    "permuted_fraction": fraction,
                                    "hc_crps": float(fair_crps_cases(mixed, observed).mean()),
                                    "marginal_crps": marginal_crps(mixed, observed),
                                    "marginal_change": marginal_crps(mixed, observed) - base_marginal,
                                    **({f"capacity_loss_u{float(cost):g}":
                                        capacity_loss(mixed, observed, float(cost))
                                        for cost in cfg["underage_costs"]}
                                       if dataset == "citibike" else {})})
    pd.DataFrame(permutation).to_csv(root / "pairing_permutation.csv", index=False)

    reversals = []
    for dataset in cfg["datasets"]:
        candidates = frame[(frame.dataset == dataset) & (frame.split == "test") &
                           frame.model.isin(cfg["selection_models"])].reset_index(drop=True)
        reversed_pairs = total_pairs = 0
        examples = []
        for left in range(len(candidates)):
            for right in range(left + 1, len(candidates)):
                marginal_delta = candidates.loc[left, "marginal_crps"] - candidates.loc[right, "marginal_crps"]
                conditional_delta = candidates.loc[left, "hc_crps"] - candidates.loc[right, "hc_crps"]
                if marginal_delta == 0 or conditional_delta == 0:
                    continue
                total_pairs += 1
                if np.sign(marginal_delta) != np.sign(conditional_delta):
                    reversed_pairs += 1
                    examples.append(
                        f"{candidates.loc[left, 'model']}:{int(candidates.loc[left, 'seed'])}<>"
                        f"{candidates.loc[right, 'model']}:{int(candidates.loc[right, 'seed'])}"
                    )
        reversals.append({"dataset": dataset, "candidate_checkpoints": len(candidates),
                          "pairwise_comparisons": total_pairs, "rank_reversals": reversed_pairs,
                          "reversal_fraction": reversed_pairs / max(total_pairs, 1),
                          "examples": ";".join(examples[:10])})
    pd.DataFrame(reversals).to_csv(root / "rank_reversals.csv", index=False)

    associations = []
    city = frame[(frame.dataset == "citibike") & (frame.split == "test") &
                 frame.model.isin(cfg["selection_models"])]
    for cost in cfg["underage_costs"]:
        downstream = f"capacity_loss_u{cost:g}"
        for metric in ["marginal_crps", "hc_crps", "count_mae"]:
            if len(city) < 2:
                continue
            rho, pvalue = spearmanr(city[metric], city[downstream])
            associations.append({"underage_cost": cost, "metric": metric,
                                 "spearman_rho": rho, "p_value": pvalue, "candidates": len(city)})
    pd.DataFrame(associations).to_csv(root / "downstream_association.csv", index=False)

    selection_files = sorted((root / "eventflow_selection").glob("seed*/selection_results.csv"))
    if selection_files:
        trajectories = pd.concat([pd.read_csv(path) for path in selection_files], ignore_index=True)
        comparisons = []
        metrics = ["test_marginal_crps", "test_hc_crps", "test_count_mae",
                   *[f"test_capacity_loss_u{float(cost):g}" for cost in cfg["underage_costs"]]]
        for seed, group in trajectories.groupby("seed"):
            native = group[group.selection_criterion == "native_loss"].iloc[0]
            conditional = group[group.selection_criterion == "hc_crps"].iloc[0]
            row = {"seed": int(seed), "native_step": int(native.selected_step),
                   "hc_step": int(conditional.selected_step)}
            for metric in metrics:
                row[f"{metric}_native"] = native[metric]
                row[f"{metric}_hc"] = conditional[metric]
                row[f"{metric}_difference"] = conditional[metric] - native[metric]
            comparisons.append(row)
        comparison_frame = pd.DataFrame(comparisons)
        comparison_frame.to_csv(root / "eventflow_checkpoint_selection.csv", index=False)
        means = {column: comparison_frame[column].mean()
                 for column in comparison_frame.columns if column.endswith("_difference")}
        pd.DataFrame([{"seeds": len(comparison_frame), **means}]).to_csv(
            root / "eventflow_checkpoint_selection_mean.csv", index=False
        )
    print(frame.sort_values(["dataset", "split", "hc_crps"]).to_string(index=False))


if __name__ == "__main__":
    main()
