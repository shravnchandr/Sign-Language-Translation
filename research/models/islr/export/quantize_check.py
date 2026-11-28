"""Benchmark smaller browser exports of a phrase model: dynamic int8 weights and fp16 (CPU).

From the verified fp32 `sign_ctc.onnx`, writes to --out-dir (a benchmark, not a bundle):
  int8.onnx  onnxruntime quantize_dynamic, QUInt8 weights (after quant_pre_process)
  fp16.onnx  fp16 weights and activations, float32 inputs / outputs, Cast nodes kept in fp32
They cannot pass export_onnx's logit gate (|Δlogit| ≤ 1e-3) by design, so they are judged on what
the app shows: per clip the greedy decode and the pooled top-1, against fp32 on the same clips —
decodes changed, exact-decode accuracy with a paired McNemar test — plus file size and CPU latency
per clip (onnxruntime CPU here; the app runs onnxruntime-web WASM / WebGPU, so latency is relative
only). Clips: selection-side sets only, never a test set — the PopSign development partition
(--popsign-dir + --partition) and the ASL Signs release's frozen held-out fold (--aslsigns-dir).

  PYTHONPATH=research/models uv run --with onnx --with onnxruntime --with onnxconverter-common \
      python -m islr.export.quantize_check --onnx exports/frozen-phrases07/browser/sign_ctc.onnx \
      --popsign-dir <PopSign test release> --partition research/models/islr/core/data/popsign_test_split.json:development \
      --aslsigns-dir <accepted ASL Signs release> --out-dir results/export/quantize-frozen07
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.data._cache_keys import lmdb_key
from ..core.data.contract import clip_input, load_clip
from ..core.data.dataset import _open_lmdb_env, signer_fold_split
from ..core.data.validate import require_accepted
from ..core.data.vocab import canonical
from ..evaluation.cross_dataset import mcnemar, partition_rows


def build_variants(src: Path, out: Path) -> dict:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from onnxruntime.transformers.float16 import convert_float_to_float16

    out.mkdir(parents=True, exist_ok=True)
    pre = out / "pre.onnx"
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    quantize_dynamic(str(pre), str(out / "int8.onnx"), weight_type=QuantType.QUInt8)
    pre.unlink()
    onnx.save(convert_float_to_float16(onnx.load(str(src)), keep_io_types=True, op_block_list=["Cast"]),
              str(out / "fp16.onnx"))
    return {"fp32": src, "int8": out / "int8.onnx", "fp16": out / "fp16.onnx"}


def clips(a) -> list:
    """[(set name, [features], [label])] for the selection-side sets given."""
    base = canonical()
    sets = []
    if a.popsign_dir:
        lm = next(a.popsign_dir.glob("*.lmdb.mdb"))
        release = require_accepted(a.popsign_dir, lm)
        df, _ = partition_rows(pd.read_csv(a.popsign_dir / "train.csv"), release, a.partition, False)
        sets.append(("popsign_development", df, lm))
    if a.aslsigns_dir:
        lm = a.aslsigns_dir / "is.lmdb.mdb"
        require_accepted(a.aslsigns_dir, lm)
        df = pd.read_csv(a.aslsigns_dir / "train.csv")
        df = df.iloc[signer_fold_split(df, a.val_fold)[1]]
        if a.max_clips and len(df) > a.max_clips:
            df = df.sample(a.max_clips, random_state=0)
        sets.append((f"aslsigns_fold{a.val_fold}", df, lm))
    out = []
    for name, df, lm in sets:
        with _open_lmdb_env(str(lm)).begin() as txn:
            xs = [clip_input(*load_clip(txn.get(lmdb_key(p))), a.max_frames, trim=True).numpy() for p in df["path"]]
        keep = [i for i, x in enumerate(xs) if len(x) >= 8]  # the export's minimum T (the app skips shorter)
        out.append((name, [xs[i][None].astype(np.float32) for i in keep], [base[s] for s in df["sign"].iloc[keep]]))
        print(f"{name}: {len(keep)} clips ({len(xs) - len(keep)} under 8 frames skipped)", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--onnx", required=True, type=Path, help="the verified fp32 sign_ctc.onnx")
    p.add_argument("--popsign-dir", type=Path)
    p.add_argument("--partition", default="research/models/islr/core/data/popsign_test_split.json:development")
    p.add_argument("--aslsigns-dir", type=Path)
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--max-clips", type=int, default=3000, help="ASL Signs fold: random sample of this many")
    p.add_argument("--max-frames", type=int, default=384)
    p.add_argument("--out-dir", required=True, type=Path)
    a = p.parse_args()
    import onnxruntime as ort

    blank = len(canonical())
    variants = build_variants(a.onnx, a.out_dir)
    sets = clips(a)
    summary = {"onnx": str(a.onnx), "size_mib": {k: round(v.stat().st_size / 2**20, 2) for k, v in variants.items()},
               "sets": {}}
    for name, xs, ys in sets:
        res = {}
        for k, path in variants.items():
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1  # comparable latency, one core like a WASM worker
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            dec, top, secs = [], [], []
            for x in xs:
                t = time.perf_counter()
                z = sess.run(None, {"features": x})[0][0]
                secs.append(time.perf_counter() - t)
                hyp, prev = [], None
                for c in z.argmax(-1).tolist():
                    if c != prev and c != blank:
                        hyp.append(c)
                    prev = c
                dec.append(tuple(hyp))
                e = np.exp(z - z.max(-1, keepdims=True))
                top.append(int((e / e.sum(-1, keepdims=True))[:, :blank].max(0).argmax()))
            res[k] = {"dec": dec, "top": top, "ms_median": 1000 * float(np.median(secs)),
                      "ms_p90": 1000 * float(np.quantile(secs, 0.9))}
        ref = res["fp32"]
        ok32 = pd.Series([d == (y,) for d, y in zip(ref["dec"], ys)])
        out = {"clips": len(xs)}
        for k, r in res.items():
            ok = pd.Series([d == (y,) for d, y in zip(r["dec"], ys)])
            out[k] = {"exact": float(ok.mean()), "pooled_top1": float(np.mean(np.array(r["top"]) == np.array(ys))),
                      "decode_changed_vs_fp32": int(sum(a_ != b_ for a_, b_ in zip(r["dec"], ref["dec"]))),
                      "pooled_top1_changed_vs_fp32": int(sum(a_ != b_ for a_, b_ in zip(r["top"], ref["top"]))),
                      "ms_median": r["ms_median"], "ms_p90": r["ms_p90"],
                      **({"mcnemar_exact_vs_fp32": mcnemar(ok32, ok)} if k != "fp32" else {})}
        summary["sets"][name] = out
        print(name, json.dumps(out, indent=1), flush=True)
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["size_mib"]))


if __name__ == "__main__":
    main()
