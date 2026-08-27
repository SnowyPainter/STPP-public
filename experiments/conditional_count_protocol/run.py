"""Generate count ensembles for history-conditioned forecast evaluation."""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.real_world_count_importance import run as rw  # noqa: E402


def load_cases(dataset: str, source_config: dict):
    dcfg = source_config["datasets"][dataset]
    cutoff = float(dcfg["cutoff"]) / float(dcfg["horizon"])
    train = rw.make_cases(rw.load_sequences(dcfg, "train"), cutoff)
    validation = rw.make_cases(rw.load_sequences(dcfg, "val"), cutoff)
    test = rw.make_cases(rw.load_sequences(dcfg, "test"), cutoff)
    return train, validation, test, cutoff


def load_generator(model_name, dataset, seed, train, validation, source_config, device):
    dcfg = source_config["datasets"][dataset]
    cfg = dict(source_config)
    cfg["training"] = dict(source_config["training"])
    cfg["eventflow"] = dict(source_config["eventflow"])
    cfg["evaluation"] = dict(source_config["evaluation"])
    cfg["training"].update(dcfg.get("training", {}))
    cfg["eventflow"].update(dcfg.get("eventflow", {}))
    cfg["cutoff"] = float(dcfg["cutoff"]) / float(dcfg["horizon"])
    checkpoint = ROOT / source_config["output_dir"] / dataset / "checkpoints" / f"{model_name}_seed{seed}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if model_name == "psd":
        model, _ = rw.train_psd(train, validation, cfg, checkpoint, seed, device)
    else:
        model, _ = rw.train_eventflow(train, validation, cfg, checkpoint, seed, device)
    return model, cfg


def predict_detpp(dataset, checkpoint_seed, sampling_seed, cases, train, validation,
                  detpp_config, sample_size, device):
    from experiments.model_family_extension import run as detpp

    dcfg = detpp_config["datasets"][dataset]
    model_cfg = dict(detpp_config["detpp"])
    model_cfg["max_queries"] = int(dcfg["max_queries"])
    checkpoint = ROOT / detpp_config["output_dir"] / dataset / "checkpoints" / f"detpp_seed{checkpoint_seed}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    model, _ = detpp.train_model(train, validation, model_cfg, checkpoint, checkpoint_seed, device)
    return detpp.predict(model, cases, model_cfg | {"model_samples": sample_size}, sampling_seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset", required=True, choices=["citibike", "starcraft"])
    parser.add_argument("--model", required=True,
                        choices=["marginal_baseline", "history_knn_baseline", "psd", "eventflow", "detpp"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    args = parser.parse_args()

    protocol = yaml.safe_load(args.config.read_text())
    source_config = yaml.safe_load((ROOT / protocol["source_config"]).read_text())
    detpp_config = yaml.safe_load((ROOT / protocol["detpp_config"]).read_text())
    train, validation, test, cutoff = load_cases(args.dataset, source_config)
    cases = validation if args.split == "val" else test
    sample_size = int(protocol["model_samples"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model in {"marginal_baseline", "history_knn_baseline"}:
        samples = rw.baseline_samples(train, cases, sample_size, 700000 + args.seed)[args.model]
    elif args.model in {"psd", "eventflow"}:
        model, cfg = load_generator(args.model, args.dataset, args.seed, train, validation, source_config, device)
        cfg["evaluation"]["model_samples"] = sample_size
        cfg["evaluation"]["history_batch"] = int(protocol["psd_history_batch"])
        if args.model == "psd":
            with contextlib.redirect_stdout(io.StringIO()):
                samples = rw.predict_psd(model, cases, cfg,
                                         args.seed + (0 if args.split == "val" else 100), device)
        else:
            samples = rw.predict_eventflow(model, cases, cfg, args.seed + (0 if args.split == "val" else 100), device)
    else:
        samples = predict_detpp(args.dataset, args.seed,
                                args.seed + (0 if args.split == "val" else 100), cases,
                                train, validation, detpp_config, sample_size, device)

    matrix = np.stack(samples).astype(np.int32)
    observed = np.asarray([case["future_count"] for case in cases], dtype=np.int32)
    history_count = np.asarray([case["history_count"] for case in cases], dtype=np.int32)
    recent_count = np.asarray([case["recent_count"] for case in cases], dtype=np.int32)
    out = ROOT / protocol["output_dir"] / "samples" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.model}_seed{args.seed}_{args.split}.npz"
    np.savez_compressed(path, samples=matrix, observed=observed,
                        history_count=history_count, recent_count=recent_count,
                        cutoff=np.asarray(cutoff))
    print(f"wrote {path} cases={len(cases)} samples={sample_size}")


if __name__ == "__main__":
    main()
