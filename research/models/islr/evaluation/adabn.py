"""Per-signer BatchNorm adaptation (AdaBN) of a phrase (CTC) checkpoint, offline, on single-sign clips (CPU).

Question: does part of the phrase model's cross-signer gap come from a per-signer shift in feature
statistics that re-estimating BatchNorm statistics on that signer's unlabelled clips removes (as for the
isolated classifier, 02_isolated_folds.md: +1.1 to +1.5 points on ASL Signs fold 0)? And how many
calibration clips does it need — the app could only collect a few per user.

Protocol (held out, two-fold): per signer, the clips are split at random (--seed) into halves A / B; the
statistics of every MaskedBatchNorm1d are re-estimated on the calibration clips of one half (all of them,
or the first n for each --calib-sizes n) and the other half is scored; then the halves swap, so every clip is
scored once with statistics from clips it is not in. Re-estimation = BatchNorm layers alone in training
mode (dropout / stochastic depth stay off), running statistics reset, momentum 1 / (k + 1) for the k-th
length-sorted batch of the signer's calibration clips (cumulative average of batch statistics over valid
frames). Baseline = the checkpoint's own running statistics on the same clips. Scores: exact single-sign
greedy decode and pooled top-1 (the app's score), per signer and pooled, McNemar adapted vs baseline.

  python -m islr.evaluation.adabn --checkpoint <best_phrases.pth> [...] --data-dir <PopSign test release> \
      --lmdb-path <…>/popsign.lmdb.mdb --partition research/models/islr/core/data/popsign_test_split.json:development \
      --out results/evaluation/adabn/popsign_dev.json
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..core.data._cache_keys import lmdb_key
from ..core.data.contract import clip_input, load_clip
from ..core.data.dataset import _open_lmdb_env
from ..core.data.validate import require_accepted
from ..core.data.vocab import load_map
from ..core.model.conformer import MaskedBatchNorm1d
from ..export.export_onnx import load_ctc_model
from .cross_dataset import batched_forward, mcnemar, partition_rows


def greedy(z: np.ndarray, blank: int) -> list:
    hyp, prev = [], None
    for c in z.argmax(-1).tolist():
        if c != prev and c != blank:
            hyp.append(c)
        prev = c
    return hyp


def scores(outs: list, ys: np.ndarray, blank: int) -> tuple[np.ndarray, np.ndarray]:
    exact = np.array([greedy(o.numpy(), blank) == [y] for o, y in zip(outs, ys)])
    pooled = np.array([int(o.log_softmax(-1)[:, :blank].max(0).values.argmax()) == y for o, y in zip(outs, ys)])
    return exact, pooled


@torch.no_grad()
def adapt(model, xs: list, batch_size: int):
    """A copy of model whose BatchNorm running statistics are re-estimated on xs (unlabelled)."""
    m = copy.deepcopy(model).eval()
    bns = [b for b in m.modules() if isinstance(b, MaskedBatchNorm1d)]
    if not bns:
        raise SystemExit("no MaskedBatchNorm1d layers in this model")
    for b in bns:
        b.reset_running_stats()
        b.train()
    order = sorted(range(len(xs)), key=lambda i: len(xs[i]))
    for k, s in enumerate(range(0, len(order), batch_size)):
        for b in bns:
            b.momentum = 1.0 / (k + 1)
        idx = order[s : s + batch_size]
        L = max(len(xs[i]) for i in idx)
        t = torch.zeros(len(idx), L, xs[idx[0]].shape[1])
        mask = torch.zeros(len(idx), L, dtype=torch.bool)
        for j, i in enumerate(idx):
            t[j, : len(xs[i])], mask[j, : len(xs[i])] = xs[i], True
        m(t, mask)
    for b in bns:
        b.eval()
    return m


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", nargs="+", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--lmdb-path", required=True, type=Path)
    p.add_argument("--partition", help="MANIFEST:development (cross_dataset --partition); default: every signer")
    p.add_argument("--sign-map", type=Path)
    p.add_argument("--calib-sizes", nargs="+", default=["all"], help="calibration clips per signer: n … or all")
    p.add_argument("--max-frames", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()

    sign2idx = load_map(a.sign_map or a.data_dir / "sign_to_prediction_index_map.json", extended=True)
    blank = len(sign2idx)
    release = require_accepted(a.data_dir, a.lmdb_path)
    df = pd.read_csv(a.data_dir / "train.csv")
    part = None
    if a.partition:
        df, part = partition_rows(df, release, a.partition, False)
    df = df.reset_index(drop=True)
    with _open_lmdb_env(str(a.lmdb_path)).begin() as txn:
        xs = [clip_input(*load_clip(txn.get(lmdb_key(pth))), a.max_frames, trim=True) for pth in df["path"]]
    ys = np.array([sign2idx[s] for s in df["sign"]])
    rng = np.random.default_rng(a.seed)
    halves = {}  # signer -> (half A indices, half B indices), each in random order
    for s, g in df.groupby("participant_id"):
        idx = rng.permutation(g.index.to_numpy())
        halves[s] = (idx[: len(idx) // 2], idx[len(idx) // 2 :])
    sizes = [None if c == "all" else int(c) for c in a.calib_sizes]
    summary = {"partition": part, "dataset_release": release, "clips": len(xs),
               "signers": {str(s): len(h[0]) + len(h[1]) for s, h in halves.items()}, "seed": a.seed, "models": {}}

    for ck in a.checkpoint:
        meta = json.loads(ck.with_name("phrases_meta.json").read_text())
        model = load_ctc_model(ck, meta, blank).eval()
        base_e, base_p = scores(batched_forward(model, xs, a.batch_size), ys, blank)
        res = {"baseline": {"exact": float(base_e.mean()), "pooled_top1": float(base_p.mean())}}
        for n in sizes:
            ad_e, ad_p = np.zeros(len(xs), bool), np.zeros(len(xs), bool)
            for s, (A, B) in halves.items():
                for calib, test in ((A, B), (B, A)):
                    c = calib if n is None else calib[:n]
                    m = adapt(model, [xs[i] for i in c], a.batch_size)
                    e, pp = scores(batched_forward(m, [xs[i] for i in test], a.batch_size), ys[test], blank)
                    ad_e[test], ad_p[test] = e, pp
            sig = df["participant_id"].to_numpy()
            key = f"calib_{'all' if n is None else n}"
            res[key] = {"exact": float(ad_e.mean()), "pooled_top1": float(ad_p.mean()),
                        "exact_mcnemar_vs_baseline": mcnemar(pd.Series(base_e), pd.Series(ad_e)),
                        "per_signer_exact": {str(s): [float(base_e[sig == s].mean()), float(ad_e[sig == s].mean())]
                                             for s in halves}}
            print(ck.parent.name, key, json.dumps(res[key]), flush=True)
        summary["models"][str(ck)] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
