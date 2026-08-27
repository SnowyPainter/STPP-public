"""Train and audit Point Set Diffusion on conditional future counts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
PSD_ROOT = ROOT / "external" / "point-set-diffusion-official"
sys.path[:0] = [str(ROOT), str(PSD_ROOT)]

from experiments.conditional_count_shrinkage.processes import ProcessSpec, simulate, simulate_full  # noqa: E402
from experiments.conditional_count_shrinkage.psd_compat import patch_empty_attention_assertion  # noqa: E402
from ps_diff.backbones.classifier import PointClassifier as PSDClassifier  # noqa: E402
from ps_diff.data import Batch as PSDBatch, Sequence as PSDSequence  # noqa: E402
from ps_diff.diffusion.model import PSDiff  # noqa: E402
from ps_diff.distributions.intensities import MixtureIntensity as PSDIntensity  # noqa: E402

patch_empty_attention_assertion()
BOUNDS = np.array([[-1.0, 1.0]], dtype=np.float32)


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_pairs(spec: ProcessSpec, number: int, horizon: float, cutoff: float, seed: int):
    rng = np.random.default_rng(seed); pairs = []
    while len(pairs) < number:
        full = simulate_full(spec, horizon, rng)
        history, future = full[full < cutoff], full[full >= cutoff]
        if len(history): pairs.append((history, future))
    return pairs


def psd_sequence(points: np.ndarray, horizon: float) -> PSDSequence:
    values = (2 * np.asarray(points, dtype=np.float32) / horizon - 1)[:, None]
    return PSDSequence(values, BOUNDS)


def build_psd(cfg, mean_count, max_count, device):
    tr = cfg["training"]; hidden = int(tr["hidden_dim"])
    return PSDiff(PSDClassifier(hidden_dims=hidden, layer=3),
        PSDIntensity(dim=1, n_components=int(tr["mixture_components"]), embedding_size=hidden,
                     distribution="multivar_normal"),
        torch.tensor(BOUNDS, device=device), n_max=max_count, steps=int(tr["diffusion_steps"]),
        hpp_scale=mean_count / 8, emb_dim=hidden, encoder_n_blocks=int(tr["encoder_blocks"])).to(device)


def make_psd_batch(pairs, device):
    # Construct one dense batch directly.  The official Sequence -> Batch path
    # creates and type-checks hundreds of Python objects every optimizer step,
    # which leaves large GPUs idle for these short one-dimensional sequences.
    arrays = [np.concatenate(pair).astype(np.float32, copy=False) for pair in pairs]
    lengths_np = np.fromiter((len(values) for values in arrays), dtype=np.int64)
    width = int(lengths_np.max())
    points_np = np.zeros((len(arrays), width, 1), dtype=np.float32)
    for row, values in enumerate(arrays):
        points_np[row, :len(values), 0] = 2.0 * values - 1.0
    points = torch.from_numpy(points_np).to(device, non_blocking=True)
    lengths = torch.from_numpy(lengths_np).to(device, non_blocking=True)
    mask = (torch.arange(width, device=device)[None, :] < lengths[:, None])[..., None]
    return PSDBatch(
        mask=mask,
        points=points,
        space_bound=torch.as_tensor(BOUNDS, device=device),
        unpadded_length=lengths,
    )


def psd_loss(model, pairs, device, n_max):
    batch = make_psd_batch(pairs, device)
    logits, ll, noisy = model(batch); valid = noisy.mask[:, :, 0]
    return (torch.nn.functional.binary_cross_entropy_with_logits(logits[valid], noisy.kept[valid].float(), reduction="sum") / len(pairs) - ll.mean()) / n_max


@torch.no_grad()
def validation(model, pairs, cfg, device, n_max):
    bs = int(cfg["training"]["batch_size"]); vals = []
    for start in range(0, min(len(pairs), bs * int(cfg["training"]["validation_batches"])), bs):
        chunk = pairs[start:start + bs]
        vals.append(float(psd_loss(model, chunk, device, n_max)))
    return float(np.mean(vals))


def train(spec, seed, cfg, checkpoint, device):
    horizon, cutoff = float(cfg["horizon"]), float(cfg["cutoff"])
    train_pairs = make_pairs(spec, int(cfg["train_sequences"]), horizon, cutoff, 100000 + seed)
    val_pairs = make_pairs(spec, int(cfg["validation_sequences"]), horizon, cutoff, 200000 + seed)
    counts = np.array([len(f) for _, f in train_pairs]); n_max = max(int(counts.max()), int(math.ceil(counts.mean() * 4)))
    model = build_psd(cfg, float(counts.mean()), n_max, device)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False); model.load_state_dict(saved["state_dict"]); return model.eval(), saved["summary"]
    set_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=1e-4)
    order = np.arange(len(train_pairs)); rng = np.random.default_rng(seed); cursor = 0; best = float("inf"); stale = 0; best_state = None; trace = []
    for step in range(1, int(cfg["training"]["max_steps"]) + 1):
        bs = int(cfg["training"]["batch_size"])
        if cursor + bs > len(order): rng.shuffle(order); cursor = 0
        chunk = [train_pairs[i] for i in order[cursor:cursor + bs]]; cursor += bs
        opt.zero_grad(set_to_none=True)
        loss = psd_loss(model, chunk, device, n_max)
        if not torch.isfinite(loss): raise FloatingPointError(f"PSD seed={seed} step={step}")
        loss.backward(); torch.nn.utils.clip_grad_value_(model.parameters(), 2.0); opt.step()
        if step % int(cfg["training"]["validate_every"]) == 0:
            set_seed(900000 + seed); score = validation(model, val_pairs, cfg, device, n_max); trace.append({"step": step, "loss": score})
            print(f"psd {spec.name} seed={seed} step={step} val={score:.6f}", flush=True)
            if score < best - float(cfg["training"]["min_delta"]): best = score; stale = 0; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale += 1
            if stale >= int(cfg["training"]["patience"]): break
            model.train()
    if best_state is None: raise RuntimeError("no checkpoint")
    model.load_state_dict(best_state); model.eval(); summary = {"model":"psd","process":spec.name,"seed":seed,"train_sequences":len(train_pairs),"best_validation_loss":best,"steps":trace[-1]["step"],"trace":trace}
    checkpoint.parent.mkdir(parents=True, exist_ok=True); torch.save({"state_dict":best_state,"summary":summary}, checkpoint)
    return model, summary


def histories(spec, cfg, seed):
    return [h for h, _ in make_pairs(spec, int(cfg["test_histories"]), float(cfg["horizon"]), float(cfg["cutoff"]), 300000 + seed)]


def truth(spec, history, cfg, seed):
    rng=np.random.default_rng(seed); samples=[simulate(spec,float(cfg["cutoff"]),float(cfg["horizon"]),rng,history) for _ in range(int(cfg["true_samples_per_history"]))]
    return np.array([len(x) for x in samples]), samples


@torch.no_grad()
def generate(model, history, cfg, seed, device):
    n=int(cfg["model_samples_per_history"]); cutoff=float(cfg["cutoff"]); horizon=float(cfg["horizon"]); set_seed(seed)
    condition=PSDBatch.from_sequence_list([psd_sequence(history,horizon) for _ in range(n)]).to(device)
    _, sample=model.conditional_generation(condition,torch.full((n,1),2*cutoff/horizon-1,device=device),torch.ones((n,1),device=device))
    sets=[np.sort((np.asarray(x)[:,0]+1)*horizon/2) for x in sample.to_point_list()]
    return np.array([len(x) for x in sets]), sets


def pooled_wd(a,b):
    x=np.concatenate(a) if any(len(z) for z in a) else np.array([0.]); y=np.concatenate(b) if any(len(z) for z in b) else np.array([0.]); return float(wasserstein_distance(x,y))


def write_csv(path, rows):
    with path.open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,default=Path(__file__).with_name("config.yaml")); ap.add_argument("--seed",type=int); args=ap.parse_args()
    cfg=yaml.safe_load(args.config.read_text()); device=torch.device("cuda" if cfg["device"]=="cuda" and torch.cuda.is_available() else "cpu"); out=ROOT/cfg["output_dir"]; out.mkdir(parents=True,exist_ok=True)
    seeds=[args.seed] if args.seed is not None else cfg["seeds"]; rows=[]; summaries=[]
    for pname,pvals in cfg["processes"].items():
        spec=ProcessSpec(name=pname,**pvals)
        for seed in seeds:
            model,summary=train(spec,int(seed),cfg,out/"checkpoints"/f"psd_{pname}_seed{seed}.pt",device); summaries.append(summary)
            for hi,history in enumerate(histories(spec,cfg,int(seed))):
                tc,ts=truth(spec,history,cfg,400000+int(seed)*1000+hi); pc,ps=generate(model,history,cfg,500000+int(seed)*1000+hi,device)
                rows.append({"model":"psd","process":pname,"seed":seed,"history":hi,"history_count":len(history),"true_mean":tc.mean(),"predicted_mean":pc.mean(),"mean_error":pc.mean()-tc.mean(),"true_variance":tc.var(),"predicted_variance":pc.var(),"variance_ratio":pc.var()/max(tc.var(),1e-12),"count_wasserstein":wasserstein_distance(tc,pc),"time_wasserstein":pooled_wd(ts,ps)})
                print(f"eval psd seed={seed} h={hi} true={tc.mean():.2f} pred={pc.mean():.2f}",flush=True)
    suffix = f"_seed{args.seed}" if args.seed is not None else ""
    write_csv(out/f"history_metrics{suffix}.csv",rows)
    aggregate=[]
    for seed in seeds:
        group=[r for r in rows if int(r["seed"])==int(seed)]; x=np.array([r["true_mean"] for r in group]); y=np.array([r["predicted_mean"] for r in group]); slope,intercept=np.polyfit(x,y,1)
        aggregate.append({"model":"psd","seed":seed,"slope":slope,"intercept":intercept,"r2":np.corrcoef(x,y)[0,1]**2,"marginal_true_mean":x.mean(),"marginal_predicted_mean":y.mean(),"mean_absolute_conditional_error":np.mean(np.abs(y-x)),"mean_count_wasserstein":np.mean([r["count_wasserstein"] for r in group]),"mean_time_wasserstein":np.mean([r["time_wasserstein"] for r in group])})
    write_csv(out/f"summary{suffix}.csv",aggregate)
    (out/f"training{suffix}.json").write_text(json.dumps(summaries,indent=2)+"\n")


if __name__ == "__main__": main()
