"""Where a phrase-training step spends its time (GPU), without touching phrases/train.py.

The run's arguments go through phrases.train's own parser (its train() stubbed out, as
check_freeze does), so the profiled setup is the real recipe: the same data mixture, phrase
datasets, model, --init backbone, AdamW / OneCycleLR / GradScaler, length-bucketed batches and
spatial affine. Release acceptance and the experiment spec are skipped (nothing is trained or saved).

Per setting of torch.backends.cudnn.benchmark (False, then True), on the same batch sequence and
from the same model / optimizer / GradScaler snapshot:
  wall    --steps steps without per-phase syncs (one sync per segment): seconds per step for the
          first --cold steps (new padded lengths, autotuning) and the rest
  phases  the same steps again with torch.cuda.synchronize() at every boundary: data wait (sync
          before next(): only the unhidden wait), H2D copy, spatial affine, forward, CTC loss,
          backward, optimizer step (median / p90 over the steps where it runs — every
          --accum-steps — and its share from the full sum)
An untimed warm-up (--warmup steps, benchmark False) runs first, so neither setting pays CUDA
context, kernel loading or allocator growth. synced sum − wall = overlap the async pipeline hides.

  python3 scripts/kaggle_run.py push profile-phrases07 --gpu --bare … -- islr.phrases.profile_train <phrases07 recipe>
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..core.data.augmentation import AdvancedAugmentation
from ..core.data.dataset import BucketBatchSampler, get_data_loaders, worker_context
from ..core.data.fingerspelling_dataset import collate_ctc
from ..core.data.vocab import load_base
from . import train as T
from .dataset import phrase_datasets

PHASES = ("data_wait", "h2d", "affine", "forward", "loss", "backward", "optimizer_step")


def parse_train_args(argv: list):
    """phrases.train's parser on argv (its own defaults and checks), training stubbed out."""
    got = {}
    old_train, old_argv = T.train, sys.argv
    T.train, sys.argv = (lambda args: got.setdefault("args", args)), ["phrases.train", *argv]
    try:
        T.main()
    finally:
        T.train, sys.argv = old_train, old_argv
    return got["args"]


def build(args, device):
    """train.py's setup up to the optimizer (same functions, same order, same seeds)."""
    import random

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sign2idx = load_base(Path(args.data_dir) / "sign_to_prediction_index_map.json")
    if args.vocab:
        sign2idx = json.load(open(args.vocab))
    idx2sign = {v: k for k, v in sign2idx.items()}
    n_classes = len(sign2idx)
    tl, vl, _ = get_data_loaders(args.data_dir, lmdb_path=args.lmdb_path, num_workers=0,
                                 val_fold=args.val_fold, n_folds=args.n_folds, max_frames=1 << 20)
    train_source, signer_weights = tl.dataset, None
    if args.extra_data_dir:
        train_source, signer_weights = T.extra_source(args, tl.dataset, sign2idx)
    phrase_kw = dict(max_frames=args.max_frames, random_frac=args.random_frac, max_signs=args.max_signs,
                     transition=(args.trans_min, args.trans_max), min_detected=args.min_detected,
                     holdout_frac=args.holdout_frac)
    train_ds, _ = phrase_datasets(
        train_source, vl.dataset, idx2sign, args.train_phrases, args.val_phrases, seed=args.seed,
        tempo=(args.tempo_min, args.tempo_max), signer_weights=signer_weights,
        bone_aug=(args.bone_aug_prob, args.bone_aug_hand, args.bone_aug_bone), **phrase_kw)
    model = T.build_model(args, n_classes).to(device)
    if args.init:
        T.load_backbone(model, args.init)
    return train_ds, model, n_classes


def run(args, train_ds, model, n_classes, device, steps: int, synced: bool, cold: int, seed: int) -> dict:
    """steps training steps exactly as train.py's loop (fresh optimizer state per call is the
    caller's snapshot); per-phase times when synced, else segment wall times."""
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    criterion = nn.CTCLoss(blank=n_classes, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = -(-len(BucketBatchSampler(train_ds.lengths(), args.batch_size)) // args.accum_steps)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=max(steps_per_epoch * args.epochs, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    np.random.seed(seed)  # the same batches and affine draws for every pass
    torch.manual_seed(seed)
    train_ds.set_epoch(0)
    loader = DataLoader(train_ds, batch_sampler=BucketBatchSampler(train_ds.lengths(), args.batch_size),
                        num_workers=args.num_workers, collate_fn=collate_ctc,
                        multiprocessing_context=worker_context(args.num_workers), pin_memory=use_amp)
    sync = torch.cuda.synchronize if use_amp else (lambda: None)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    times = {k: [] for k in PHASES}
    lengths, seg = [], {}
    it = iter(loader)
    sync()
    t_seg = time.perf_counter()
    for step in range(steps):
        if step == cold:
            sync()
            seg["cold"] = time.perf_counter() - t_seg
            t_seg = time.perf_counter()
        t = time.perf_counter()
        if synced:
            sync()
            t = time.perf_counter()
        coords, mask, targets, _, target_lengths = next(it)
        lengths.append(coords.shape[1])

        def mark(name):
            nonlocal t
            if synced:
                sync()
                now = time.perf_counter()
                times[name].append(now - t)
                t = now

        mark("data_wait")
        coords, mask = coords.to(device), mask.to(device)
        mark("h2d")
        sel = torch.rand(coords.shape[0], device=device) < args.aug_affine_prob
        if sel.any():
            i = torch.where(sel)[0]
            coords[i] = AdvancedAugmentation.spatial_affine(coords[i], args.aug_rotate, args.aug_shear, args.aug_scale)
        mark("affine")
        input_lengths = mask.sum(1).long()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(coords, mask)
        mark("forward")
        log_probs = logits.float().log_softmax(-1).permute(1, 0, 2)
        loss = criterion(log_probs, targets.to(device), input_lengths, target_lengths.to(device))
        mark("loss")
        scaler.scale(loss / args.accum_steps).backward()
        mark("backward")
        if (step + 1) % args.accum_steps == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            mark("optimizer_step")
        elif synced:
            times["optimizer_step"].append(None)  # inactive step: excluded from median / p90
    sync()
    seg["warm"] = time.perf_counter() - t_seg
    del it, loader
    out = {"steps": steps, "distinct_padded_lengths": len(set(lengths)),
           "padded_length_median": float(np.median(lengths)),
           "s_per_step_first": seg["cold"] / cold, "s_per_step_rest": seg["warm"] / (steps - cold),
           "s_total": seg["cold"] + seg["warm"]}
    if synced:
        total = sum(sum(v for v in times[k] if v is not None) for k in PHASES)
        out["phases"] = {}
        for k in PHASES:
            active = [v for v in times[k] if v is not None]
            out["phases"][k] = {"median_ms": 1000 * float(np.median(active)), "p90_ms": 1000 * float(np.quantile(active, 0.9)),
                                "share": float(sum(active) / total), "steps_active": len(active)}
        out["synced_phase_sum_s"] = total
    return out


def main() -> None:
    argv = sys.argv[1:]
    own = {"--steps": 300, "--cold": 50, "--warmup": 10}
    for k in list(own):  # this module's options, the rest is the training recipe
        if k in argv:
            i = argv.index(k)
            own[k] = int(argv[i + 1])
            del argv[i:i + 2]
    out_path = None
    if "--profile-out" in argv:
        i = argv.index("--profile-out")
        out_path = Path(argv[i + 1])
        del argv[i:i + 2]
    if "--out-dir" not in argv:  # required by the parser; nothing is written there
        argv += ["--out-dir", "/tmp/profile_train"]
    args = parse_train_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    train_ds, model, n_classes = build(args, device)
    snapshot = copy.deepcopy(model.state_dict())
    torch.backends.cudnn.benchmark = False
    run(args, train_ds, model, n_classes, device, own["--warmup"], synced=False, cold=1, seed=12345)  # untimed
    report = {"recipe_argv": argv, "settings": {}}
    for bench in (False, True):
        torch.backends.cudnn.benchmark = bench
        res = {}
        for synced in (False, True):
            model.load_state_dict(snapshot)  # the same weights; optimizer / scaler fresh in run()
            res["phases" if synced else "wall"] = run(args, train_ds, model, n_classes, device, own["--steps"],
                                                      synced, own["--cold"], seed=args.seed)
            print(f"cudnn.benchmark={bench} {'synced' if synced else 'wall'}: "
                  f"{json.dumps(res['phases' if synced else 'wall'], indent=1)}", flush=True)
        res["overlap_hidden_s"] = res["phases"]["synced_phase_sum_s"] - res["wall"]["s_total"]
        report["settings"][f"benchmark_{bench}"] = res
    print(json.dumps(report, indent=1))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
