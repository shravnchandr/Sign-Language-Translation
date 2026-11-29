"""Decoding and calibration choices for a phrase (CTC) checkpoint, without retraining (CPU).

Selection set: the run's own fixed validation phrases (ASL Signs held-out fold), rebuilt from its
experiment_spec.json recipe and checked against the spec's `val_set` digest — the set the
checkpoint was chosen on, never a test set. Confirmation set (optional, --confirm-*): one other
dataset's clips, scored once with the settings chosen on the selection set (e.g. the PopSign
development partition: single signs).

Compared on both:
  greedy           what the app and every evaluation do: argmax per frame, collapse, drop blanks
  beam B           CTC prefix beam search, no language model (marginalises the alignments of one
                   gloss sequence), beam widths --beams
  blank bias b     b added to the blank logit before greedy decoding (b < 0 = fewer deletions,
                   more insertions), --blank-bias grid; chosen on the selection set by WER
Calibration of the app's single-sign score (pooled: max over frames of a sign's softmax
probability, sign_reliability's p1): ECE and Brier at temperature 1 and at the temperature chosen
on the selection set's single-sign phrases (grid), and whether the clip ranking — which precision
thresholds depend on — changes (Spearman of p1 at T vs at 1).

  PYTHONPATH=research/models uv run python -m islr.evaluation.decoding \
      --checkpoint results/phrases/frozen-phrases07/phrases07/best_phrases.pth \
      --data-dir <accepted ASL Signs release> --vocab <accepted WLASL-all>/sign_to_prediction_index_map.json \
      --confirm-data-dir <PopSign test release> --confirm-partition core/data/popsign_test_split.json:development \
      --out results/evaluation/decoding/frozen07.json
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..core.data._cache_keys import lmdb_key
from ..core.data.contract import clip_input, load_clip
from ..core.data.dataset import _open_lmdb_env, get_data_loaders
from ..core.data.validate import require_accepted
from ..core.data.vocab import canonical
from ..export.export_onnx import load_ctc_model
from ..phrases.breakdown import align
from ..phrases.dataset import phrase_datasets
from .cross_dataset import batched_forward, mcnemar, partition_rows


def greedy(logp: np.ndarray, blank: int) -> list:
    hyp, prev = [], None
    for c in logp.argmax(-1).tolist():
        if c != prev and c != blank:
            hyp.append(c)
        prev = c
    return hyp


def prefix_beam(logp: np.ndarray, blank: int, beam: int, prune: float = -12.0) -> list:
    """CTC prefix beam search (log space, no LM): per prefix the probability of ending in blank /
    in its last symbol; a repeated symbol extends the prefix only after a blank. Per frame only
    the beam-best symbols above `prune` (log-prob) are expanded."""
    NEG = -np.inf
    beams = {(): (0.0, NEG)}
    for lp in logp:
        cand = [c for c in np.argsort(lp)[-beam:] if c != blank and lp[c] > prune]
        nxt = defaultdict(lambda: [NEG, NEG])
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            e = nxt[prefix]
            e[0] = np.logaddexp(e[0], total + lp[blank])
            if prefix:  # the last symbol continues (no new emission)
                e[1] = np.logaddexp(e[1], pnb + lp[prefix[-1]])
            for c in cand:
                new = prefix + (int(c),)
                f = nxt[new]
                f[1] = np.logaddexp(f[1], (pb if prefix and prefix[-1] == c else total) + lp[c])
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    return list(max(beams, key=lambda k: np.logaddexp(*beams[k])))


def errors(ref: list, hyp: list) -> dict:
    ops = [o for o, _, _ in align(ref, hyp)]
    return {"S": ops.count("S"), "D": ops.count("D"), "I": ops.count("I"), "N": len(ref), "exact": ref == hyp}


def summarise(rows: list) -> dict:
    d = pd.DataFrame(rows)
    n = d.N.sum()
    out = {"phrases": len(d), "wer": float((d.S + d.D + d.I).sum() / n), "exact": float(d.exact.mean()),
           "sub": float(d.S.sum() / n), "del": float(d.D.sum() / n), "ins": float(d.I.sum() / n)}
    if (d.N > 1).any():
        out["by_length"] = {int(k): float((g.S + g.D + g.I).sum() / g.N.sum()) for k, g in d.groupby("N")}
    return out


def pooled_p1(logits: list, T: float, blank: int) -> tuple[np.ndarray, np.ndarray]:
    """(p1, top-1 sign) per clip: the app's pooled score at temperature T."""
    p1, top = [], []
    for z in logits:
        pr = torch.softmax(torch.from_numpy(z) / T, -1)[:, :blank].max(0).values
        v, i = pr.max(0)
        p1.append(float(v))
        top.append(int(i))
    return np.array(p1), np.array(top)


def ece(p: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(correct[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def calibration(logits: list, labels: list, T: float, blank: int) -> dict:
    p, top = pooled_p1(logits, T, blank)
    ok = top == np.array(labels)
    return {"T": T, "ece": ece(p, ok), "brier": float(((p - ok) ** 2).mean()), "mean_p1": float(p.mean()),
            "top1": float(ok.mean())}


def decode_all(logits: list, refs: list, blank: int, beams: list, biases: list) -> dict:
    res = {"greedy": [errors(r, greedy(z, blank)) for z, r in zip(logits, refs)]}
    for b in biases:
        if b:
            res[f"blank{b:+g}"] = [errors(r, greedy(np.concatenate([z[:, :blank], z[:, blank:] + b], 1), blank))
                                   for z, r in zip(logits, refs)]
    for B in beams:
        lps = (torch.from_numpy(z).log_softmax(-1).numpy() for z in logits)
        res[f"beam{B}"] = [errors(r, prefix_beam(lp, blank, B)) for lp, r in zip(lps, refs)]
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path, help="the accepted ASL Signs release the run trained on")
    p.add_argument("--lmdb-path", type=Path)
    p.add_argument("--vocab", type=Path, help="the run's --vocab map (needed to rebuild its validation phrases)")
    p.add_argument("--phrases-spec", type=Path,
                   help="score on another run's validation phrases (its experiment_spec.json; same val fold and "
                        "phrase recipe required) instead of the checkpoint's own — e.g. seed replicates on one set")
    p.add_argument("--per-phrase", type=Path, help="CSV of greedy errors per phrase (paired comparisons)")
    p.add_argument("--beams", type=int, nargs="*", default=[5, 10])
    p.add_argument("--blank-bias", type=float, nargs="*", default=[-2.0, -1.0, -0.5, 0.5, 1.0])
    p.add_argument("--temperatures", type=float, nargs="*", default=[0.5, 0.75, 1.25, 1.5, 2.0, 2.5, 3.0])
    p.add_argument("--confirm-data-dir", type=Path)
    p.add_argument("--confirm-lmdb-path", type=Path)
    p.add_argument("--confirm-partition", help="MANIFEST:development (cross_dataset --partition)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()

    spec = json.loads(a.checkpoint.with_name("experiment_spec.json").read_text())
    if a.phrases_spec:
        other = json.loads(a.phrases_spec.read_text())
        keys = ("val_fold", "n_folds", "val_phrases", "max_frames", "random_frac", "max_signs", "trans_min",
                "trans_max", "min_detected", "holdout_frac")
        diff = [k for k in keys if other["recipe"][k] != spec["recipe"][k]]
        if diff:
            raise SystemExit(f"--phrases-spec recipe differs from the checkpoint's on {diff}")
        spec = other  # its seed and val_set digest define the phrases
    meta = json.loads(a.checkpoint.with_name("phrases_meta.json").read_text())
    r = spec["recipe"]
    base = canonical()
    blank = len(base)
    model = load_ctc_model(a.checkpoint, meta, blank).eval()
    sign2idx = json.loads(a.vocab.read_text()) if a.vocab else base
    idx2sign = {v: k for k, v in sign2idx.items()}

    # --- selection set: the run's validation phrases, exactly
    lmdb = a.lmdb_path or a.data_dir / "is.lmdb.mdb"
    require_accepted(a.data_dir, lmdb)
    _, vl, _ = get_data_loaders(str(a.data_dir), lmdb_path=str(lmdb), num_workers=0, val_fold=r["val_fold"],
                                n_folds=r["n_folds"], max_frames=1 << 20)
    _, val = phrase_datasets(vl.dataset, vl.dataset, idx2sign, 1, r["val_phrases"], seed=r["seed"],
                             max_frames=r["max_frames"], random_frac=r["random_frac"], max_signs=r["max_signs"],
                             transition=(r["trans_min"], r["trans_max"]), min_detected=r["min_detected"],
                             holdout_frac=r["holdout_frac"])
    paths = val.source.df["path"].tolist()  # digest in build order: train.py writes the spec before sorting
    digest = hashlib.sha256(json.dumps([(s[0], s[1], [paths[c] for c in s[3]], s[4]) for s in val.specs]).encode()).hexdigest()[:16]
    if digest != spec["val_set"]:
        raise SystemExit(f"rebuilt validation phrases {digest} ≠ the run's val_set {spec['val_set']}")
    val.specs = [val.specs[i] for i in np.argsort(val.lengths(), kind="stable")]  # then sorted, as train.py
    print(f"validation phrases rebuilt: {len(val)} = the run's val_set {digest}", flush=True)
    items = [val[i] for i in range(len(val))]
    xs, refs = [it[0] for it in items], [list(it[2]) for it in items]
    logits = [o.numpy() for o in batched_forward(model, xs, a.batch_size)]
    sel = decode_all(logits, refs, blank, a.beams, a.blank_bias)
    if a.per_phrase:
        pd.DataFrame(sel["greedy"]).to_csv(a.per_phrase, index_label="phrase")
    summary = {"checkpoint": str(a.checkpoint), "val_set": digest, "phrases_spec": str(a.phrases_spec or ""),
               "selection": {k: summarise(v) for k, v in sel.items()}}
    g = pd.Series([e["exact"] for e in sel["greedy"]])
    summary["selection_mcnemar_exact_vs_greedy"] = {k: mcnemar(g, pd.Series([e["exact"] for e in v]))
                                                    for k, v in sel.items() if k != "greedy"}
    biases = {k: v["wer"] for k, v in summary["selection"].items() if k == "greedy" or k.startswith("blank")}
    best_bias = min(biases, key=biases.get)
    one = [i for i, rf in enumerate(refs) if len(rf) == 1]
    cal = [calibration([logits[i] for i in one], [refs[i][0] for i in one], T, blank)
           for T in [1.0] + a.temperatures]
    best_T = min(cal, key=lambda c: c["ece"])["T"]
    p_1, _ = pooled_p1([logits[i] for i in one], 1.0, blank)
    p_T, _ = pooled_p1([logits[i] for i in one], best_T, blank)
    summary["selection_calibration"] = {"single_sign_phrases": len(one), "grid": cal, "chosen_T": best_T,
                                        "rank_spearman_T_vs_1": float(pd.Series(p_1).corr(pd.Series(p_T), method="spearman"))}
    summary["chosen"] = {"decoder_by_wer": min(summary["selection"], key=lambda k: summary["selection"][k]["wer"]),
                         "blank_setting_by_wer": best_bias, "temperature_by_ece": best_T}
    print(json.dumps({k: summary[k] for k in ("selection", "chosen")}, indent=1), flush=True)

    # --- confirmation set, once, with the chosen settings
    if a.confirm_data_dir:
        clmdb = a.confirm_lmdb_path or next(a.confirm_data_dir.glob("*.lmdb.mdb"))
        release = require_accepted(a.confirm_data_dir, clmdb)
        df = pd.read_csv(a.confirm_data_dir / "train.csv")
        part = None
        if a.confirm_partition:
            df, part = partition_rows(df, release, a.confirm_partition, False)
        with _open_lmdb_env(str(clmdb)).begin() as txn:
            cx = [clip_input(*load_clip(txn.get(lmdb_key(pth))), r["max_frames"], trim=True) for pth in df["path"]]
        clog = [o.numpy() for o in batched_forward(model, cx, a.batch_size)]
        crefs = [[base[s]] for s in df["sign"]]
        chosen = [best_bias] if best_bias != "greedy" else []
        dec = decode_all(clog, crefs, blank, a.beams, [float(best_bias[5:])] if chosen else [])
        cg = pd.Series([e["exact"] for e in dec["greedy"]])
        summary["confirmation"] = {"partition": part, "clips": len(df),
                                   **{k: summarise(v) for k, v in dec.items()},
                                   "mcnemar_exact_vs_greedy": {k: mcnemar(cg, pd.Series([e["exact"] for e in v]))
                                                               for k, v in dec.items() if k != "greedy"},
                                   "calibration": [calibration(clog, [c[0] for c in crefs], T, blank)
                                                   for T in sorted({1.0, best_T})]}
        print(json.dumps(summary["confirmation"], indent=1), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
