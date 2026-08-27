"""Train and audit EventFlow's explicit conditional event-count model."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
EVENTFLOW_ROOT = ROOT / "external" / "eventflow-official"
sys.path[:0] = [str(ROOT), str(EVENTFLOW_ROOT)]

from experiments.conditional_count_shrinkage.processes import ProcessSpec, simulate, simulate_full  # noqa: E402
from nn.transformer import make_model  # noqa: E402
from models.operators.boundary_state import fit_eventflow_activity_center  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_pairs(spec: ProcessSpec, number: int, horizon: float, cutoff: float, seed: int):
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < number:
        full = simulate_full(spec, horizon, rng)
        history = full[full < cutoff]
        if len(history):
            pairs.append((history.astype(np.float32), int(np.sum(full >= cutoff))))
    return pairs


def pad_histories(histories: list[np.ndarray], device: torch.device):
    length = max(map(len, histories))
    values = torch.zeros(len(histories), length, device=device)
    mask = torch.zeros(len(histories), length, dtype=torch.bool, device=device)
    for index, history in enumerate(histories):
        n = len(history)
        values[index, :n] = torch.as_tensor(history, device=device)
        mask[index, :n] = True
    return values, mask


def logits(model, histories, cutoff, horizon, device):
    values, mask = pad_histories(histories, device)
    # This exactly follows EventFlow NPoint.get_logits with T_max=horizon.
    normalized_values = (values / horizon) * 2 - 1
    split = torch.full((len(histories),), (cutoff / horizon) * 2 - 1, device=device)
    return model.point_logits(normalized_values * mask, mask, split)


@torch.no_grad()
def validation_loss(model, pairs, cfg, device):
    bs = int(cfg["eventflow"]["batch_size"])
    values = []
    model.eval()
    for start in range(0, min(len(pairs), 8 * bs), bs):
        chunk = pairs[start:start + bs]
        out = logits(model, [x[0] for x in chunk], float(cfg["cutoff"]), float(cfg["horizon"]), device)
        target = torch.tensor([x[1] for x in chunk], device=device)
        values.append(float(model.bceloss(out, torch.nn.functional.one_hot(target, model.n_max + 1).float())))
    return float(np.mean(values))


def train_one(spec, seed, cfg, checkpoint, device):
    train = make_pairs(spec, int(cfg["train_sequences"]), float(cfg["horizon"]), float(cfg["cutoff"]), 100000 + seed)
    validation = make_pairs(spec, int(cfg["validation_sequences"]), float(cfg["horizon"]), float(cfg["cutoff"]), 200000 + seed)
    n_max = max(x[1] for x in train + validation)
    ecfg = cfg["eventflow"]
    _, model = make_model(N=int(ecfg["layers"]), d_model=int(ecfg["d_model"]),
                          d_ff=int(ecfg["d_ff"]), h=int(ecfg["heads"]),
                          dropout=float(ecfg["dropout"]), n_max=n_max)
    model = model.to(device)
    fit_eventflow_activity_center(
        model,
        [(history / float(cfg["horizon"])) * 2 - 1 for history, _ in train],
        (float(cfg["cutoff"]) / float(cfg["horizon"])) * 2 - 1,
        device,
    )
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        return model.eval(), saved["summary"]
    set_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(ecfg["learning_rate"]))
    rng = np.random.default_rng(seed)
    order = np.arange(len(train)); cursor = 0; best = float("inf"); stale = 0; best_state = None; trace = []
    for step in range(1, int(ecfg["max_steps"]) + 1):
        bs = int(ecfg["batch_size"])
        if cursor + bs > len(order): rng.shuffle(order); cursor = 0
        chunk = [train[i] for i in order[cursor:cursor + bs]]; cursor += bs
        optimizer.zero_grad(set_to_none=True)
        target = torch.tensor([x[1] for x in chunk], device=device)
        history_values, history_mask = pad_histories([x[0] for x in chunk], device)
        history_values = (history_values / float(cfg["horizon"])) * 2 - 1
        loss = model.loss(
            history_values * history_mask,
            history_mask,
            torch.full((len(chunk),), (float(cfg["cutoff"]) / float(cfg["horizon"])) * 2 - 1, device=device),
            target,
        )
        if not torch.isfinite(loss): raise FloatingPointError(f"EventFlow seed={seed} step={step}")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % int(ecfg["validate_every"]) == 0:
            score = validation_loss(model, validation, cfg, device)
            trace.append({"step":step,"validation_bce":score})
            print(f"eventflow {spec.name} seed={seed} step={step} val_bce={score:.6f}",flush=True)
            if score < best - float(ecfg["min_delta"]):
                best=score; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale += 1
            if stale >= int(ecfg["patience"]): break
            model.train()
    if best_state is None: raise RuntimeError("EventFlow produced no checkpoint")
    model.load_state_dict(best_state); model.eval()
    summary={"model":"eventflow_count_head","official_commit":"4c29a74ce9ed31405d1d247a9444d3259ea17b8d","process":spec.name,"seed":seed,"train_sequences":len(train),"n_max":n_max,"best_validation_bce":best,"steps":trace[-1]["step"],"trace":trace}
    checkpoint.parent.mkdir(parents=True,exist_ok=True); torch.save({"state_dict":best_state,"summary":summary},checkpoint)
    return model,summary


def choose_histories(spec,cfg,seed):
    rng=np.random.default_rng(300000+seed); result=[]
    while len(result)<int(cfg["test_histories"]):
        full=simulate_full(spec,float(cfg["horizon"]),rng); history=full[full<float(cfg["cutoff"])]
        if len(history): result.append(history.astype(np.float32))
    return result


def true_counts(spec,history,cfg,seed):
    rng=np.random.default_rng(seed)
    return np.array([len(simulate(spec,float(cfg["cutoff"]),float(cfg["horizon"]),rng,history)) for _ in range(int(cfg["true_samples_per_history"]))])


@torch.no_grad()
def predicted_counts(model,history,cfg,seed,device):
    out=logits(model,[history],float(cfg["cutoff"]),float(cfg["horizon"]),device)[0]
    probs=torch.softmax(out,dim=-1)
    n=int(cfg["model_samples_per_history"])
    generator=torch.Generator(device=device).manual_seed(seed)
    sampled=torch.multinomial(probs,n,replacement=True,generator=generator).cpu().numpy()
    # Official get_n_points uses index <= argmax, hence the returned mask has
    # argmax + 1 active positions.
    argmax=np.full(n,int(torch.argmax(probs)) + 1)
    return {"categorical_sample":sampled,"official_argmax_mask":argmax},probs.cpu().numpy()


def write_csv(path,rows):
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",type=Path,default=Path(__file__).with_name("config.yaml"));parser.add_argument("--seed",type=int);args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text());device=torch.device("cuda" if cfg["device"]=="cuda" and torch.cuda.is_available() else "cpu");out=ROOT/cfg["output_dir"];out.mkdir(parents=True,exist_ok=True)
    seeds=[args.seed] if args.seed is not None else [int(x) for x in cfg["seeds"]];rows=[];summaries=[]
    for pname,pvals in cfg["processes"].items():
        spec=ProcessSpec(name=pname,**pvals)
        for seed in seeds:
            model,summary=train_one(spec,seed,cfg,out/"checkpoints"/f"eventflow_{pname}_seed{seed}.pt",device);summaries.append(summary)
            for hi,history in enumerate(choose_histories(spec,cfg,seed)):
                truth=true_counts(spec,history,cfg,400000+seed*1000+hi);variants,probs=predicted_counts(model,history,cfg,500000+seed*1000+hi,device)
                for semantics,pred in variants.items():
                    rows.append({"model":"eventflow","count_semantics":semantics,"process":pname,"seed":seed,"history":hi,"history_count":len(history),"true_mean":truth.mean(),"predicted_mean":pred.mean(),"mean_error":pred.mean()-truth.mean(),"true_variance":truth.var(),"predicted_variance":pred.var(),"variance_ratio":pred.var()/max(truth.var(),1e-12),"count_wasserstein":wasserstein_distance(truth,pred),"predictive_entropy":float(-(probs*np.log(np.maximum(probs,1e-12))).sum())})
                print(f"eval eventflow seed={seed} h={hi} true={truth.mean():.2f} sampled={variants['categorical_sample'].mean():.2f} official={variants['official_argmax_mask'][0]}",flush=True)
    suffix = f"_seed{args.seed}" if args.seed is not None else ""
    write_csv(out/f"eventflow_history_metrics{suffix}.csv",rows)
    aggregate=[]
    for semantics in ["categorical_sample","official_argmax_mask"]:
        for seed in seeds:
            group=[r for r in rows if r["count_semantics"]==semantics and int(r["seed"])==seed];x=np.array([r["true_mean"] for r in group]);y=np.array([r["predicted_mean"] for r in group]);slope,intercept=np.polyfit(x,y,1)
            aggregate.append({"model":"eventflow","count_semantics":semantics,"seed":seed,"slope":slope,"intercept":intercept,"r2":np.corrcoef(x,y)[0,1]**2,"marginal_true_mean":x.mean(),"marginal_predicted_mean":y.mean(),"conditional_mae":np.mean(np.abs(y-x)),"mean_variance_ratio":np.mean([r["variance_ratio"] for r in group]),"mean_count_wasserstein":np.mean([r["count_wasserstein"] for r in group])})
    write_csv(out/f"eventflow_summary{suffix}.csv",aggregate)
    (out/f"eventflow_training{suffix}.json").write_text(json.dumps(summaries,indent=2)+"\n")


if __name__=="__main__":main()
