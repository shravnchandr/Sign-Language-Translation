"""Seed ensembles of phrase (CTC) checkpoints on the exact clips of a cross_dataset per-clip CSV (CPU or GPU).

How much accuracy sits in run-to-run (optimisation) variance: members of the same recipe trained with
different seeds, combined two ways —
  frame-avg   per-frame log-probabilities averaged over members, then greedy decode (exact single sign);
              valid because every member sees the same frames (same input, same frame rate)
  pooled-avg  the app's pooled score (max over frames of each sign's probability) averaged over members,
              top-1
for every subset of ≥ 2 members, each against its best member (paired McNemar on exact decode).
Clips = the rows of --clips (a `cross_dataset --per-clip` CSV: same paths, same order, same labels);
inputs are built as cross_dataset builds them (stored coordinates, hand-span trim, --max-frames). Each
member's own exact decode is checked against --member-csv (its cross_dataset CSV) before anything is
combined, so the numbers are on the same footing as every per-clip result.

  python -m islr.evaluation.seed_ensemble --checkpoint A.pth B.pth C.pth --names s42 s43 s44 \
      --member-csv a.csv b.csv c.csv --clips a.csv --data-dir <release> --lmdb-path <…>.lmdb.mdb --out ens.json
"""

import argparse
import itertools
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
from ..export.export_onnx import load_ctc_model
from .cross_dataset import batched_forward, mcnemar


def greedy(z: np.ndarray, blank: int) -> list:
    hyp, prev = [], None
    for c in z.argmax(-1).tolist():
        if c != prev and c != blank:
            hyp.append(c)
        prev = c
    return hyp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", nargs="+", required=True, type=Path)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--member-csv", nargs="+", type=Path, help="each member's cross_dataset per-clip CSV (checked)")
    p.add_argument("--clips", required=True, type=Path, help="a cross_dataset per-clip CSV: the clips to score")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--lmdb-path", required=True, type=Path)
    p.add_argument("--sign-map", type=Path, help="default: <data-dir>/sign_to_prediction_index_map.json (as cross_dataset)")
    p.add_argument("--max-frames", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if len(a.names) != len(a.checkpoint) or (a.member_csv and len(a.member_csv) != len(a.checkpoint)):
        raise SystemExit("--names / --member-csv: one per --checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sign2idx = load_map(a.sign_map or a.data_dir / "sign_to_prediction_index_map.json", extended=True)
    blank = len(sign2idx)
    clips = pd.read_csv(a.clips)
    y = np.array([sign2idx[s] for s in clips["sign"]])
    release = require_accepted(a.data_dir, a.lmdb_path)
    with _open_lmdb_env(str(a.lmdb_path)).begin() as txn:
        xs = [clip_input(*load_clip(txn.get(lmdb_key(pth))), a.max_frames, trim=True) for pth in clips["path"]]
    print(f"{len(xs)} clips from {a.clips}", flush=True)

    logp, ok = {}, {}
    for i, (name, ck) in enumerate(zip(a.names, a.checkpoint)):
        meta = json.loads(ck.with_name("phrases_meta.json").read_text())
        model = load_ctc_model(ck, meta, blank).to(device).eval()
        logp[name] = [o.log_softmax(-1).numpy() for o in batched_forward(model, xs, a.batch_size, device)]
        ok[name] = np.array([greedy(z, blank) == [t] for z, t in zip(logp[name], y)])
        msg = f"{name}: exact {ok[name].mean():.4f}"
        if a.member_csv:
            ref = pd.read_csv(a.member_csv[i])
            if ref["path"].tolist() != clips["path"].tolist():
                raise SystemExit(f"{a.member_csv[i]}: not the same clips as --clips")
            bad = int((ref["correct"].values.astype(bool) != ok[name]).sum())
            if bad:
                raise SystemExit(f"{name}: {bad} clips differ from its cross_dataset result — not comparable")
            msg += " (= its cross_dataset per-clip result)"
        print(msg, flush=True)
        del model

    out = {"clips": str(a.clips), "n": len(xs), "dataset_release": release,
           "members": {n: float(ok[n].mean()) for n in a.names}, "ensembles": {}}
    for k in range(2, len(a.names) + 1):
        for combo in itertools.combinations(a.names, k):
            ens_ok, pooled_ok = [], []
            for i in range(len(xs)):
                zs = [logp[n][i] for n in combo]
                ens_ok.append(greedy(np.mean(zs, 0), blank) == [y[i]])
                pooled_ok.append(int(np.mean([np.exp(z[:, :blank]).max(0) for z in zs], 0).argmax()) == y[i])
            ens_ok = np.array(ens_ok)
            best = max(combo, key=lambda n: ok[n].mean())
            r = {"exact_frame_avg": float(ens_ok.mean()), "pooled_top1_avg": float(np.mean(pooled_ok)),
                 "member_mean": float(np.mean([ok[n].mean() for n in combo])),
                 "vs_best_member": {"member": best, **mcnemar(pd.Series(ok[best]), pd.Series(ens_ok))}}
            out["ensembles"]["+".join(combo)] = r
            print("+".join(combo), json.dumps(r), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
