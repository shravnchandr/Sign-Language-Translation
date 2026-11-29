# 06 — Frozen comparisons, holdouts and seed noise (2026-11-15 –)

The experiments run on the audited pipeline (contract v4, accepted releases, `--frozen-spec`; the audit
and the frozen inputs are in [05](05_data_pipeline_audit.md)): frozen phrases05 / 06 / 07, the
pre-registered mixture and PopSign-expansion tests, the PopSign game-test holdout, failure review and
sign reliability of frozen phrases07, the seed baseline (noise floors) and the ablations judged against
it. Moved here unchanged from 05 on 2026-11-28; entries in chronological order.

### Frozen comparison: phrases05 / 06 / 07 at 2de95c1 (2026-11-15)

**Frozen comparison (`islr-frozen-<run>` at 2de95c1, Kaggle T4, `--frozen-spec` = the reference spec,
`--allow-diff spec_only`).** Each run's own `experiment_spec.json` is checked with
`check_freeze --commit 2de95c1 --profile <run>`.

| run | check_freeze | best val WER | WLASL test exact / top-5 | ASL Citizen test exact / top-5 |
|---|---|---|---|---|
| phrases05 (retrained on the accepted releases) | 15 / 15 | 0.2826 (epoch 27 / 30) | 82.5 / 95.4 % | 70.4 / 88.6 % |
| phrases07 (+ PopSign, 20 % of phrases) | 16 / 16 | 0.2326 (epoch 29 / 30) | 84.0 / 95.7 % | 73.2 / 89.9 % |
| phrases06 (research only; + ASL Citizen train) | 17 / 17 | 0.2857 (epoch 23; early stop at 29, patience 6) | 85.0 / 97.8 % | 87.1 / 97.2 % (in-domain) |

Paired against the re-scored legacy checkpoints (same clips): phrases05 legacy → frozen WLASL 82.7 →
82.5 % (+28 / −29, p = 1), ASL Citizen 71.4 → 70.4 % (+149 / −183, p = 0.07). Broadly similar, with no
statistically detectable difference — not shown equivalent (the ASL Citizen point estimate is 1.0 point
lower). The frozen phrases05 is a valid baseline because its configuration and evaluation protocol pass
the freeze checks, not because of this agreement. (legacy phrases07 → frozen phrases05: ASL Citizen 73.5 → 70.4 %, +116 / −220, p = 1.5e-8;
this compares models, not data, and is not the planned test, which is frozen 05 vs frozen 07.)

**Frozen phrases05 → frozen phrases07 (the planned test; same code, releases, init, seed, validation
phrases; only the PopSign source added).** ASL Citizen test 70.4 → 73.2 % (+207 / −114, McNemar p =
2.3e-7), higher for 9 of the 11 test signers (the two lower: −0.7 points each); WLASL test half 82.5 →
84.0 % (+39 / −27, p = 0.18) — no statistically detectable difference there. Against the legacy
phrases07 checkpoint, frozen phrases07 shows no detectable difference on either test (WLASL +24 / −26,
p = 0.89; ASL Citizen +129 / −140, p = 0.54). The val WER drop (0.2826 → 0.2326) is not independent
evidence: PopSign is likely to share signers with ASL Signs (same game), and the validation phrases are
built from ASL Signs fold-0 signers, so some of it may be the val signers' own PopSign clips; the
WLASL test half and ASL Citizen test split are signer-disjoint from their own datasets' training
signers, and no shared signers with ASL Signs or PopSign are known (only WLASL vs ASL Signs was
screened, `signer_overlap`, and a screen is not proof).

**Frozen phrases06 (research only).** Same freeze record; the profile check confirms it read the
research-only ASL Citizen release. WLASL test half: frozen phrases05 → phrases06 82.5 → 85.0 % (+56 /
−36, p = 0.047); frozen phrases07 → phrases06 84.0 → 85.0 % (+46 / −38, p = 0.45, no detectable
difference). Its ASL Citizen score (87.1 %) is in-domain and not compared with the others. Against the
legacy phrases06 (85.9 / 86.8 %) only unpaired: the research re-score kept no per-clip CSVs. It stopped
early at epoch 29 under the same patience rule the other two ran with (they never triggered it). Not
exportable (`research_only` meta).

**ASL Citizen official validation split (`islr-aslc-val`, 1,045 clips / 5 signers; never scored before
2026-11-15).** Frozen phrases05 → frozen phrases07: 74.4 → 76.8 % (+51 / −26, McNemar p = 0.006); two-hand
clips (442) 67.2 → 70.4 % (+29 / −15, p = 0.049); one-hand clips (603) 79.8 → 81.6 % (+22 / −11, p = 0.08);
4 of 5 signers higher, one unchanged. Same direction as the test split. (This is not a minimum detectable
change: McNemar depends on the discordant pairs, e.g. +11 / −0 on the same clips is a 1.05-point gain at
p ≈ 0.001.)

**Two-hand exposure of the mixture (`islr.phrases.exposure`, `islr-mix-exposure`, 4,000 epoch-0 training
phrases per mix, seed 42; model-input frames with both presence flags).** ASL Signs / WLASL-all / PopSign
50 / 30 / 20 (frozen phrases07): 10.48 %; 40 / 40 / 20: 14.23 % (1.36×); 30 / 50 / 20: 18.82 % (1.80×). WLASL-all
supplies 97–99 % of the two-hand frames in every mix (≈ 35 % of its frames; ASL Signs 0.2–0.3 %, PopSign
0.4–0.9 %).

### Pre-registration: phrases07-w50 (30 / 50 / 20) vs frozen phrases07 (registered 2026-11-15, before launch)

Hypothesis: more two-hand exposure (via WLASL-all's phrase share) improves recognition on unseen signers.
A gain would support the mixture change, not isolate two-hand coverage as its cause (WLASL's recording
style and extra-gloss labels rise with it).

- **Arms.** Baseline = the existing frozen phrases07 run (seed 42). New arm = profile `phrases07-w50` in
  `frozen_inputs.json` (differs from `phrases07` only in `--extra-frac 0.5 0.2`), code at the commit that
  registers this, same reference spec (`--frozen-spec`, `--allow-diff spec_only`); its spec must pass
  `check_freeze --profile phrases07-w50`.
  *Amendment (before any w50 result):* the reference spec records code 2de95c1, so the run also needs
  `--allow-diff spec_only code` (the first launch at 74a699c, without it, stops at the frozen-spec check).
  Between 2de95c1 and the run's commit no training-path file changed (`phrases/train.py`, `phrases/dataset.py`,
  `core/data/contract.py`, `core/data/dataset.py`, `core/model/` identical; the diff is evaluation, export,
  fixtures, `check_freeze`, the runner and data records); every other dependency check stays strict, and
  `check_freeze` still requires a clean commit. Everything else fixed (releases, init, vocabulary, folds,
  validation phrases, seed 42, epochs / patience, augmentation, runtime).
- **Checkpoint.** The trainer's rule, as for the baseline: lowest synthetic validation WER
  (`best_phrases.pth`). That checkpoint is scored once on each set below; no other checkpoint is scored.
- **Primary.** ASL Citizen validation split, single-sign exact decode, paired by clip. Adopt only if the
  gain is ≥ 1.0 point and exact two-sided McNemar p < 0.05.
- **Guards (all must hold).**
  1. ASL Signs fold-0 held-out signers (`cross_dataset --val-fold 0`: 14,076 clips, signers 34503 / 49445 /
     62590), single-sign exact: lower bound of the 95 % paired-difference interval (w50 − baseline) > −2.0
     points. Method fixed now: clip-level Wald interval, d = (b − c) / n, SE = √(b + c − (b − c)² / n) / n,
     d − 1.96 · SE (b = clips right only in w50, c = right only in baseline). Scope: these three signers'
     clips only — it guards the cohort, not non-inferiority for new signers. Each signer's change is reported.
     PopSign may contain these signers (shared game), which affects both arms.
  2. Synthetic validation WER (same 3,000 fixed phrases, ASL Signs fold-0 signers) ≤ 0.25262946797215996
     (baseline 0.23262946797215997 + 0.02; the margin is a judgment, not a noise estimate).
- **Reported, not decisive.** ASL Citizen validation two-hand / one-hand / per-signer changes; ASL Signs
  per-signer changes; ASL Citizen test and WLASL test half, scored once after the decision (both inspected
  repeatedly before; WLASL is in-domain for the source being increased).
- **Replication (only if adopted).** Both arms again with seed 43, otherwise identical. The trainer draws
  validation phrases with seed + 1000, so seed 43 changes all 3,000 validation phrases: the replication
  uses the seed-43 validation set, shared by both seed-43 arms, and its WER guard is **the seed-43
  control's best WER + 0.02** (unrounded) — never the seed-42 threshold. Primary metric and the ASL Signs
  fold-0 guard are unchanged (real clips, seed-independent). Needs a `check_freeze` option for an expected
  seed and `--allow-diff` for `seed` / `val_set` against the reference, added and committed before launch.
  Replicated iff the seed-43 pair also meets the primary rule and both guards (with that WER threshold). If it does not, the result is reported as not
  replicated and no further mixture search starts from it.
- **Not established by any of this:** a product improvement — that needs the consented camera holdout.

**Result (`islr-frozen-phrases07-w50` at 0ffdde3; spec matched the reference with `--allow-diff spec_only
code`; `check_freeze --commit 0ffdde3 --profile phrases07-w50`: 16 / 16). Not adopted — all three
registered criteria fail; no replication.**

| criterion (registered) | baseline frozen phrases07 | w50 (30 / 50 / 20) | rule | result |
|---|---|---|---|---|
| ASL Citizen val exact (1,045) | 76.84 % | 75.69 % (+31 / −43, McNemar p = 0.20) | gain ≥ 1.0 point and p < 0.05 | fail |
| ASL Signs fold 0 exact (14,076) | 67.87 % | 64.64 % (+724 / −1,179; d = −3.23, Wald lower bound −3.84 points) | lower bound > −2.0 | fail |
| synthetic val WER | 0.23262946797215997 | 0.2701427391765955 (epoch 28) | ≤ 0.25262946797215996 | fail |

Reported, not decisive: ASL Citizen val two-hand clips (442) 70.4 → 67.4 % (+15 / −28, p = 0.066), one-hand
(603) 81.6 → 81.8 % (+16 / −15); per signer 4 of 5 lower (800005 82.7 → 80.8, 800012 81.1 → 82.2, 800021
78.0 → 77.0, 800026 71.5 → 70.6, 800039 78.9 → 76.9 %). ASL Signs per signer: 34503 59.5 → 57.4, 49445 64.9 →
59.6, 62590 79.5 → 77.3 %. Raising WLASL-all's share to 50 % (1.8× two-hand input frames) did not improve
two-hand recognition on unseen ASL Citizen signers — the point estimate went the other way — and cost
ASL Signs accuracy. One seed; this rejects the 30 / 50 / 20 mix as registered, it does not show that
two-hand coverage is irrelevant (WLASL's two-hand frames come with its recording style and 1,767
extra-gloss labels). Test splits (post-decision, `islr-w50-tests`, reported only): WLASL test half 84.0 → 82.5 % (+33 / −45,
p = 0.21); ASL Citizen test 73.2 → 72.7 % (+155 / −170, p = 0.44), two-hand clips 64.7 → 64.7 %, one-hand 79.7 →
78.9 %. No detectable difference on either, and no two-hand gain — consistent with the decision.

Note for any future canonical-only WLASL experiment: filter the WLASL-all release to the canonical 250
(1,508 clips: 725 train half / 783 test half), do not swap in the shared-sign `accepted-wlasl` release
(1,605 clips — a superset with 97 extra clips, none missing), or the 97 become a second difference.

### Failure review: the 8 zero-accuracy ASL Citizen signs (frozen phrases07; started 2026-11-16)

Queue: all 93 ASL Citizen **test** clips of cowboy, finger, hate, hen, into (ASL Citizen gloss IN, a
`synonym` mapping), listen, pretend, yucky — every test clip of these signs fails, across 10–11 of the 11
test signers each (so not one signer's tracking). Dropping the less active hand rescues 5 of 93 (into 3,
yucky 2). Labels stay frozen during the review.

**Automatic pre-screen (`evaluation.sign_form`, `islr-sign-form` / `islr-sign-form-reverse`; derived numbers
only, the ASL Citizen data stays on Kaggle).** Per clip: dominant-hand location (wrist relative to the
nose, shoulder widths, chirality folded), motion (wrist path), handshape (15 joint-angle cosines), share
of two-hand frames; each ASL Citizen clip (all splits, 30–31 per sign) is called "like the confusion" in
a feature group when it is nearer the ASL Signs centroid of the model's confusion than of its own label
(units: pooled within-sign MAD). Two controls: ASL Signs' own clips (how separable the pair is in the
training data), and the reverse pair on ASL Citizen (its clips of the confusion sign scored against the
failing sign — how much is plain dataset shift: landscape webcam, hands entering from below, longer
paths).

Rerun with one calibration (`islr-sign-form-v2`, `--ref-pool` = the 15 labels, per-label seeded samples;
the three calibration files are byte-identical). The first run (`islr-sign-form`) fitted centroids and
scales on 15 labels forward but 13 in reverse, so its controls were not comparable; superseded.

| sign → confusion | location like confusion: ASLC / ASL Signs ctrl / reverse | handshape: ASLC / ctrl / reverse | reading |
|---|---|---|---|
| cowboy → dog | 93 / 12 / 2 % | 20 / 3 / 29 % | location differs: ASL Signs cowboy is at head height (median wrist 0.08 shoulder widths below the nose), ASL Citizen's at the hips (0.82) with both hands in 47 % of frames — likely another form |
| pretend → mouse | 94 / 20 / 3 % | 81 / 14 / 10 % | location and handshape differ, specific to this sign |
| hen → pen | 81 / 34 / 13 % | 87 / 27 / 42 % | location and handshape differ |
| finger → first | 53 / 40 / 61 % | 80 / 7 / 3 % | handshape differs (location difference is dataset shift) |
| hate → grandma | 71 / 28 / 45 % | 81 / 18 / 14 % | differs; and ASL Citizen *hate* is nearer ASL Signs *yucky* than ASL Signs *hate* in 87 % of clips overall (location 84 %, handshape 74 %) |
| yucky → hate | 13 / 38 / 84 % | 71 / 46 / 74 % | location as ASL Signs yucky; the handshape gap is as large in reverse (dataset shift) — a recognition error, or hate / yucky forms crossed between the datasets |
| listen → hear | 70 / 43 / 13 % | 67 / 49 / 37 % | hard within ASL Signs already (43–49 % of its own listen clips are nearer hear); ASL Citizen listen sits further toward hear than either control |
| into (IN) → store | 3 / 25 / — | 55 / 38 / — | location matches; no ASL Citizen *store* for the reverse control; the IN → into mapping is a non-signer's choice — check first |

Motion is mostly dataset shift (reverse rates 72–97 % for dog / first / hate) and is not used above.
This is a screen: "differs" says where the forms differ, not why (variant, mapping, tracking or
recording). It cannot replace the semantic review.

**Human review (outstanding — needs a reviewer who knows ASL).** Sheet
`results/evaluation/frozen-phrases07-model-diagnostics/review_sheet.csv` (93 rows, one per failing test
clip): ASL Citizen gloss and video file (`videos/<id>-<GLOSS>.mp4` in the Kaggle dataset
`abd0kamel/asl-citizen`; watch it there, do not download or redistribute — research use only), the
model's top sign, and the screen's location / handshape calls. Fields to fill, per clip:
- `review_semantics`: `same` (the ASL Citizen gloss means the ASL Signs label) / `different` (mapping
  error) / `unsure`;
- `review_variant`: `citation` (the form the reviewer expects for the label) / `variant` (another accepted
  form of the same sign) / `other_sign`;
- `review_tracking`: `ok` / `hand_missing` / `wrong_hand` / `other` (from the video: is MediaPipe's view
  plausible — needs the landmark overlay, optional);
- `review_ctc_segmentation`: leave empty unless the clip contains more than the sign (extra signs, long
  rest);
- `review_notes`: free text, e.g. what the clip actually shows.
Order of review: into (IN) first (a mapping question, cheapest to settle), then cowboy, pretend, hen
(strongest form differences), then hate / yucky together (possible crossing), finger, listen. A per-sign
decision only after all its clips:
- **Blind first pass.** The reviewer first sees only the video and writes what sign it is; the dataset
  label, the model's prediction and the pre-screen are shown only after that answer is saved. The
  pre-screen columns of the sheet are hidden for this pass.
- **Unresolved is an outcome.** Unclear meaning or too little visibility stays `unresolved`; a sign is
  called a recognition error only when the reviewer confirms the clip shows the label's sign in a form
  the training data covers — never by default.
- **Corrections need agreement across clips.** A mapping correction only when the reviewer's reading
  holds across several signers' clips of that gloss, ideally confirmed by a second reviewer; then a
  versioned label correction, separate from any training experiment. A confirmed variant is reported as a
  variant and treated as a coverage question.
Status (2026-11-16): no ASL-knowledgeable reviewer is available; the semantic review is blocked on one.
A Kaggle-hosted review page (blind pass, then reveal) is to be built only once a reviewer is lined up,
scoped to this queue.

### PopSign game-test split as a holdout candidate (2026-11-16)

Only the four game-*train* parts of the PopSign Kaggle mirror were ever extracted. The mirror also has
`mrgeislinger/popsign-asl-v1-0-game-test` (131 GB). Its participants, from file names only
(`core.data.popsign_signers`, `islr-popsign-test-signers` at 67c16d0): **33,600 videos, 8 participants
(users 8031, 8032, 8033, 8035, 8036, 8037, 8038, 8039), all 250 signs; none of them among the 31 users of the
accepted PopSign training release.** (The `gtsignstudy4a.` prefix does not mark another study: training has
`gtsignstudy4a.8040`; the test users are numbered among the training users' 8027–8054 — likely the same
recording programme, different people by id.) The rest of the game-train videos are not a holdout (the
same 31 training signers).

**Extraction and release (2026-11-16).** `extract_popsign.py --split test` at 0878858, 4 per participant
and sign (7,274 selected, 4 shards; 1 failed), fps probe `fps-popsign-test` (632 clips at 120 fps → step 4,
1 at 60). Frame sizes: 5 participants 1080×1920, 3 participants 1944×2592 (one size per participant;
both portrait, no aspect correction). Raw audit `islr-audit-popsign-test` at cfcccbb:
7,273 clips, no read / structure errors, no exact duplicates, 8 signers, 250 glosses. **Same recording as
ASL Signs:** 4,680 clips comparable (same sign and frame count); 37 at ≤ 0.095 — but none below 0.074,
whereas the training split's 257 matches include a cluster far below (104 under 0.07 of 13,271); and two
*different* test participants come within 0.075 of each other (23 cross-participant near-duplicate pairs),
so this range occurs between different recordings. The 37 are excluded anyway, as a precaution
(`core/data/popsign_test_asl_signs_matches.csv`, aaf3f35). Release `islr-release-popsign-test` at aaf3f35:
**7,236 clips, 250 signs, 8 signers**, validated with `--raw-root` (policy 7, 200 clips re-prepared;
content 44b2d0de445f5f71, train.csv d0ef418227c9d912); two-hand clip rate 1.8 %.

**Signer fingerprint screen** (`evaluation.signer_overlap`, run locally on the accepted releases;
`results/evaluation/popsign-test/`). Within the test release the fingerprint separates the 8 signers
(split-half AUC 1.000, same-person max 0.40, different-person min 0.95).

| Test signer | Nearest ASL Signs signer | Nearest PopSign training signer |
|---|---|---|
| 708033 | 28656 0.59 | **708053 0.50 — flagged** (training same-person max 0.58; 0.8 % of different-person pairs closer) |
| 708036 | 4718 0.76 | 708046 0.68 |
| 708035 | 22343 0.88 | 707041 0.82 |
| 708032 | 37055 1.03 | 708902 0.83 |
| 708031 | 4718 1.11 | 708040 0.85 |
| 708038 | 2044 1.31 | 708902 0.80 |
| 708037 | 37055 1.43 | 707042 1.25 |
| 708039 | 37055 1.58 | 708902 1.01 |

ASL Signs reference: same-person max 0.41, so no test signer is flagged there. 708033 / 708053 (ids one
digit apart) is plausibly one person under two ids, and phrases07 trained on 708053. The screen is
calibrated within a dataset; "not flagged" does not establish absence.

**Split (committed before any model is scored on it; `core/data/popsign_test_split.json`).** Drop flagged
signers (708033); sort the rest by frame width, then `crc32(str(participant_id))`; assign alternately
final, development, … → **development 708031, 708036, 708037 (2,677 clips; 918 at 1944×2592)**, **sealed
final 708032, 708035, 708038, 708039 (3,686 clips; 893 at 1944×2592)**. The final part is scored once, for
a model already chosen on development, with the decision rule written down first. Coverage: development has all
250 signs; final has 248 (**dog** and **shower** absent — none of its four signers has a clip of them).

**Scoring a part** (`cross_dataset --partition core/data/popsign_test_split.json:development`; `:final`
also needs `--score-final`). The release's `split` column is `test` for all 7,236 clips, so `--split`
cannot select a part (it would include both parts and 708033). `--partition` refuses a manifest whose
release digests differ from the opened release, one that does not account for exactly the release's
signers (missing, extra, or one signer in two parts), any part other than development / final, and
combination with `--signers` / `--split` / `--val-fold`; it prints the selected signers and clip count
before inference and records manifest, sha256, part and signers in the summary. Checked on the release:
development 2,677 clips (708031 / 708036 / 708037), final 3,686 with `--score-final`, refused without it,
and each refusal on an edited manifest copy.

**Frozen phrases07 on PopSign test development (2026-11-16, local CPU, manifest sha256 a883056c1d960e28).**
2,677 clips, 3 signers, 250 signs: **87.1 % exact single-sign decode** (pooled top-1 88.7 %, top-5 98.2 %).
Per signer 81.0 / 84.4 / 94.4 % (708031 / 708036 / 708037); no sign at 0 %, 5 below 50 %. By camera
1080×1920 88.5 %, 1944×2592 84.4 % — but the larger size is one signer (708036) here, so camera and
signer are not separable. Two-hand clips: 25 (88 %). Higher than WLASL test half (84.0 %) and ASL Citizen
test (73.2 %), as expected for the training sources' own recording setup; with 3 signers, the per-signer
spread (13 points) is as large as the gap to WLASL. The sealed final part was not scored.

**Paired with frozen phrases05 (no PopSign in training), same 2,677 development clips:** 72.8 → 87.1 %
(+433 / −51, McNemar p = 1.6e-76); every signer up (708031 66.5 → 81.0, 708036 64.8 → 84.4, 708037 85.3 →
94.4 %). PopSign training data helps held-out PopSign participant ids, not only the training signers (ids screened for overlap — the fingerprint screen cannot prove these are different people).
Of phrases07's 346 failures, 301 never emit the label in the greedy decode (45 emit it among extra
tokens), so extra-token cleanup would reach few. Signs below 50 % (8–12 clips each, so rough): duck
(→ no), glasswindow (→ tooth), go, hide (→ not), say (→ chin; 05 → 07: 8 → 42 %); the confusions are
pooled top-1 and are hypotheses about similar forms, for a reviewer, not findings. 25 two-hand clips are
too few to guide two-hand changes.

### PopSign 4 → 8 recordings per (signer, sign): nested expansion (2026-11-16 – 17; not adopted)

Motivation: PopSign training data raised held-out PopSign development signers 72.8 → 87.1 %; does more
of the same 31 signers' recordings help further? (The 14-point gain does not predict this.)

**Selection (nested, `extract_popsign.py --base-per-pair 4 --per-pair 4`, 66e9ff8).** `PER_PAIR=8`
would not contain the accepted 4 (evenly spaced 4 and 8 are not nested), so the accepted selection is
recomputed, left out, and 4 more are spaced over the remaining recordings. `inventory-popsign-add4`
(selection only, every added video probed): the recomputed base equals the accepted inventory exactly
(26,278 paths); **24,945 additions**, disjoint from it, no duplicates (pairs with < 8 recordings get
fewer); fps 30: 19,393, 120: 5,449, 60: 12, 29–31: 91. Extraction `extract-popsign-add4-s0..11` at
26c2a9d (cells unchanged since 66e9ff8).

**Signer weighting (registered, not frozen).** `extra_source` weights PopSign signers by clip count.
With the additions, each signer's share of PopSign phrases changes by ×0.872 (gtsignstudy4a.8043, fewer
remaining recordings) to ×1.054 (gtsignstudy4a.8049); total variation 0.87 % of PopSign phrases. Small
enough to report rather than freeze; the realised shares go in the pre-registration.

**Builder (333f84c, 45928b2).** One release from both versions (`--expect-shards extract-popsign-v2=12
extract-popsign-add4=12`): every version complete, selections disjoint across all shards (single-version
builds too), at most one version on `--inventory`; several `--fps-csv`, a clip probed at two rates
refused.

**Extraction.** All 12 shards complete (shard 5 was refused at push — 5 CPU sessions busy — and the queue
script recorded it as pushed; relaunched at the same ref, 2026-11-17).

**Combined audit (`islr-audit-popsign-add4` at 80418d9: accepted v2 s0–11 + add4 s0–11 + test s0–3,
`--asl-signs-lmdb`).** 58,496 clips (26,278 / 24,945 / 7,273; no path in two extractions), no structure
errors, no frame gaps, no exact duplicates, no signer in both splits, no mirrored clip.
- **Same recording as ASL Signs.** The frozen lists reproduce exactly (accepted 257 of 257, test 37 of 37).
  Additions: 249 of 13,143 comparable (accepted: 257 of 13,271), 98 below 0.07 (accepted: 104) — same
  rate and profile, so the same rule: all 249 appended to `popsign_asl_signs_matches.csv` (fc25fcd; 506 rows,
  the first 257 unchanged).
- **Training ↔ test recordings.** 312 near-duplicate pairs (same gloss and length, frame-wise pose distance
  ≤ 0.095) between training (162 accepted, 150 additions) and test clips. Triage: none looks like one
  recording listed twice. Closest training ↔ test pair 0.0546, none below 0.05; pairs between *different
  training signer ids* reach 0.0544 (none below 0.05), whereas the PopSign ↔ ASL Signs matches (likely the
  same game players) include 72 below 0.05; same-signer repeat takes go down to 0.0315. By test signer:
  708033 (already excluded) 166 pairs over 17 training signers, most with 708044 (69) — not 708053, which
  the fingerprint screen flagged (no recording-level pairs); 708031 54 over 13 signers; 708032 33; 708038
  30; 708039 21; 708035 2; 708036 2; 708037 4. One training signer (708902) is the top partner of three
  different test signers — a shared posture, not one person. Conclusion: no test clip or signer excluded;
  this is a pose-trajectory screen, it does not prove the people differ (as for the fingerprint screen).
- **Read errors: 2 additions** (water / 8045, fall / 7043) with nothing tracked in any frame (no pose,
  hand or face). `contract.prepare` crashed on them instead of returning T = 0 (fixed in 73a6c4f, contract
  case added); builders refuse T = 0 clips either way, so they are build errors under `--allow-errors 2`.
  The release below was built at fc25fcd, so its manifest shows the old message ("cannot reshape …"); the
  fix touches only T = 0, every stored clip is the same.

**Release (`islr-release-popsign-add4` at fc25fcd, built + validated in one notebook).** `--expect-shards
extract-popsign-v2=12 extract-popsign-add4=12 --allow-errors 2 --inventory <inventory-popsign> --fps-csv
<fps-popsign> <inventory-popsign-add4>`: listed 51,223 = filtered 506 (listed exclusions) + errors 2 +
duplicates 0 + **written 50,715** (250 signs, 31 signers; frame steps 1: 38,846, 4: 11,835, 2: 34; both hands
in a frame 2.6 %, 89 clips with no hand ever). Validation policy 7 passed (200 clips re-prepared from raw =
stored). Content d721bffbe279f779, train.csv 1564a1e3f3f909c6. **Old clips unchanged:** the accepted
release's 26,021 paths give content digest 81ed6e98b3858883 in this LMDB (= the accepted release) and
identical train.csv rows; additions 24,694. Pinned in `frozen_inputs.json` as `popsign-add4`, used only by
profile `phrases07-add4` (`check_freeze` resolves a release by profile, since both PopSign releases are
`popsign.lmdb.mdb`; frozen phrases07's own spec still passes `--profile phrases07`, 16 / 16, and fails
`--profile phrases07-add4` on the PopSign release only).

**Signer weights, realised (after exclusions).** Each PopSign signer's share of PopSign phrases ×0.876
(708043) to ×1.033 (708006) vs the accepted release; total variation 0.80 % of PopSign phrases, 0.16 % of
all phrases (PopSign is 20 %). Registered, not frozen.

### Pre-registration: phrases07-add4 (PopSign 8 per pair) vs frozen phrases07 (registered 2026-11-17, before launch)

Hypothesis: twice the recordings per (signer, sign) from the same 31 PopSign signers improve recognition of
held-out PopSign participants without costing the other sources. A gain would support more same-signer
recordings, not more signers (the signer set is unchanged).

- **Arms.** Baseline = the existing frozen phrases07 run (seed 42). New arm = profile `phrases07-add4`:
  the same recipe (`--extra-frac 0.3 0.2`), PopSign = release `popsign-add4` instead of `popsign`; code at
  the commit that registers this; reference spec `--frozen-spec`, `--allow-diff spec_only code` (as for
  w50). Since 2de95c1 no training-path file changed (`phrases/train.py`, `phrases/dataset.py`,
  `core/data/dataset.py`, `core/model/` identical; `core/data/contract.py` differs only in `prepare`'s T = 0
  branch, used by builders). Its spec must pass `check_freeze --profile phrases07-add4`. Everything else fixed.
- **Checkpoint.** Lowest synthetic validation WER (`best_phrases.pth`), scored once on each set below.
- **Primary.** PopSign test development part (`cross_dataset --partition
  core/data/popsign_test_split.json:development`, test release 44b2d0de445f5f71; 2,677 clips, 708031 /
  708036 / 708037), single-sign exact decode, paired by clip with frozen phrases07 (87.1 %). Adopt only if
  the gain is ≥ 1.0 point and exact two-sided McNemar p < 0.05. Scored locally (the test release and the
  training release cannot be mounted together: same LMDB name).
- **Guards (all must hold).** Clip-level Wald lower bound of the paired difference (add4 − baseline),
  d − 1.96 · SE with d = (b − c) / n, SE = √(b + c − (b − c)² / n) / n, as registered for w50:
  1. ASL Citizen validation split (1,045 clips; baseline 76.84 %): lower bound > −2.0 points.
  2. ASL Signs fold-0 held-out signers (14,076 clips; baseline 67.87 %): lower bound > −2.0 points.
  3. Synthetic validation WER (same 3,000 phrases) ≤ 0.25262946797215996 (baseline 0.23262946797215997 + 0.02).
- **Reported, not decisive.** Development per signer and per frame size (camera and signer not separable);
  ASL Citizen val two-hand / one-hand; ASL Signs per signer; WLASL test half and ASL Citizen test, scored once
  after the decision.
- **Replication (only if adopted).** As registered for w50: both arms with seed 43, the seed-43 control's
  WER + 0.02 as the WER guard, primary and real-clip guards unchanged.
- **Final part.** Stays sealed in this experiment. Whether a chosen model is scored on it is a separate
  decision, with its rule written down first.
- **Not established by any of this:** a product improvement — that needs the consented camera holdout.

**Result (`islr-frozen-phrases07-add4` at 2402964, 30 epochs, Kaggle T4, 2.4 h; `check_freeze --commit
2402964 --profile phrases07-add4`: 16 / 16; development scored locally with `--partition …:development`,
manifest a883056c1d960e28). Not adopted — the primary criterion fails; guards hold; no replication.**

| criterion (registered) | baseline frozen phrases07 | add4 (PopSign 8 per pair) | rule | result |
|---|---|---|---|---|
| PopSign development exact (2,677) | 87.08 % | 86.96 % (+91 / −94, McNemar p = 0.88) | gain ≥ 1.0 point and p < 0.05 | **fail** |
| ASL Citizen val exact (1,045) | 76.84 % | 77.89 % (+40 / −29; d = +1.05, Wald lower bound −0.50 points) | lower bound > −2.0 | pass |
| ASL Signs fold 0 exact (14,076) | 67.87 % | 67.77 % (+679 / −694; d = −0.11, lower bound −0.62 points) | lower bound > −2.0 | pass |
| synthetic val WER | 0.23262946797215997 | 0.23015217647752742 (epoch 27) | ≤ 0.25262946797215996 | pass |

Reported, not decisive. Development per signer: 708031 81.0 → 79.4 % (+26 / −39), 708036 84.4 → 86.5 % (+51 /
−32), 708037 94.4 → 93.5 % (+14 / −23) — one up, two down, no consistent direction (708036 is also the only
1944×2592 development signer, so this is not a camera result either); 25 two-hand clips 88 → 84 %. ASL Citizen
val two-hand (442) 70.4 → 71.5 %, one-hand (603) 81.6 → 82.6 %; per signer 800005 82.7 → 75.0 (52 clips,
+0 / −4), 800012 81.1 → 81.1, 800021 78.0 → 79.0, 800026 71.5 → 74.8, 800039 78.9 → 79.6 %. ASL Signs per
signer: 34503 59.5 → 60.2, 49445 64.9 → 65.2, 62590 79.5 → 78.1 % (+152 / −217, p = 0.0008). Test splits
(post-decision, `islr-add4-tests` at 2402964, reported only): WLASL test half 84.0 → 83.2 % (+25 / −32, p =
0.43); ASL Citizen test 73.2 → 74.0 % (+150 / −120, p = 0.077), two-hand 64.7 → 65.3 %, one-hand 79.7 → 80.8 %.
No detectable difference on any of them.

Reading: under this recipe, training budget and seed, going from 4 to 8 recordings per (signer, sign) of
the same 31 PopSign signers gave no measurable gain on held-out PopSign participants (point estimate −0.1
point, 95 % interval about −1.1 to +0.9). The budget is fixed (30 epochs of 1,250 batches in both arms), so
each PopSign clip was drawn about half as often; a longer schedule or another seed is not tested. It passed
the aggregate regression guards, but not every signer held: ASL Signs 62590 fell 79.5 → 78.1 % (+152 / −217,
p = 0.0008; the other two fold-0 signers rose slightly) and ASL Citizen val 800005 82.7 → 75.0 % (52 clips,
+0 / −4). More PopSign *signers* remains a plausible experiment (the game-train release has no more — its 31
are all used). One seed; this rejects the 8-per-pair release as registered. Frozen phrases07 stays the
candidate browser model. Outputs: `results/phrases/frozen-phrases07-add4/`.

### Frozen phrases07 sign reliability and the app's "not sure" cutoff (2026-11-16)

`sign_reliability` (31ec9c1: thresholds over whole tie groups, unrounded and re-verified; emitted-sign
calibration scored as ASL-App `decodeWithScores`, matching its TypeScript to 7e-7 on 400 sequences incl.
near-ties) on ASL Signs fold 0 (14,076) + WLASL test half (808), accepted releases, local CPU →
`exports/frozen-phrases07/sign_reliability.json` (next to the bundle, not in it). Pooled top-1 70.4 %
(ASL Signs 69.6, WLASL 84.4), exact 68.8 %. **Emitted signs** (14,984; 253 clips emit nothing): precision
by score 0–0.2 7 %, 0.2–0.4 20 %, 0.4–0.5 29 %, 0.5–0.6 41 %, 0.6–0.7 44 %, 0.7–0.8 55 %, 0.8–0.9 64 %,
0.9–1 92 %. Cutoffs: 80 % precision at 0.5480 (keeps 82 %), 90 % at 0.8497 (62 %), 95 % at 0.9541 (49 %).
The app's 0.7 (from phrases05) on frozen 07: kept 71.8 % at 85.3 % correct, signs below it 31.9 % correct;
the 0.55–0.7 band is right less than half the time, so 0.7 stays (an 80 % cutoff would show those as
sure). Limits: single-sign clips (94 % ASL Signs), not phrases, not live camera.


### Pre-registration: seed baseline — frozen phrases07 recipe × seeds 42 / 43 / 44 (registered 2026-11-28, before launch)

Purpose: (1) a baseline at current code for every later ablation (frozen phrases07 was trained once,
at 2de95c1); (2) the run-to-run noise of this recipe, which no comparison so far has measured.

- **Arms.** Profile `phrases07` unchanged; seeds 42, 43, 44; code at the commit that registers this;
  Kaggle `islr-seed07-s42` / `-s43` / `-s44` (T4); reference spec `islr-reference-spec-phrases05`,
  `--allow-diff spec_only code`, plus `seed val_set` for 43 / 44 (the trainer draws validation phrases
  with seed + 1000, so each replicate has its own 3,000 phrases). Each run's spec must pass
  `check_freeze --commit <this commit> --profile phrases07 [--seed N]`. Training-path changes since
  2de95c1: `phrases/train.py` step guard (identical whenever an accumulation window holds a backward;
  runs log non-finite skips) and `core/data/contract.py` (only clips with no pose in any frame, which the
  accepted releases do not contain). Same releases (accepted ASL Signs, WLASL-all, PopSign), init,
  vocabulary, folds, epochs / patience, augmentation; `cudnn.benchmark` off as before.
  *Amendment (2026-11-28, before any result):* the first `islr-seed07-s42` stopped at the frozen-spec check on
  `runtime_packages` only — Kaggle's unpinned image changed 38 of 938 installed packages since the reference
  (cloud SDKs and tools, e.g. boto3 1.41.5 → 1.44.4; none of torch, numpy, scipy, pandas, lmdb, scikit-learn,
  triton or any CUDA / cuDNN / nvidia package). The core runtime (Python, torch, CUDA, cuDNN, device, numpy,
  pandas, scipy, lmdb, scikit-learn) matched and stays strict; the runs add `--allow-diff runtime_packages`.
- **Checkpoint.** The trainer's rule: lowest WER on the run's own validation phrases. Scored once on each
  set below; no other checkpoint.
- **Measured per run (no test set):** best own-set validation WER; WER of the chosen checkpoint on the
  **seed-42 validation phrases** (offline, `islr.evaluation.decoding`'s rebuild, so all runs are
  compared on one set); single-sign exact decode on ASL Signs fold 0 (`cross_dataset --val-fold 0`,
  14,076 clips), ASL Citizen validation (1,045 clips), PopSign development (2,677 clips, local
  `--partition …:development`); paired McNemar for every pair of runs on each real-clip set.
- **Reproduction check (seed 42 vs frozen phrases07).** GPU training is not bitwise deterministic, so
  no exact match is expected. Passes iff on each real-clip set |seed 42 − frozen 07| ≤ the largest
  pairwise difference among seeds 42 / 43 / 44. If it fails, report it and find the cause before any
  ablation.
- **Threshold rule for later ablations (fixed now, values after the runs).** Per metric, the noise
  floor = the largest pairwise difference among the seed runs (plus frozen phrases07 if the
  reproduction check passes). A later ablation's registered gain on its primary metric must exceed that
  floor, in addition to its own paired test against the seed-42 baseline (a paired test against one
  run cannot see training-seed noise).
- **Not established by any of this:** a product improvement.

### Result: seed baseline (2026-11-28) — reproduction passes; seed noise is larger than several earlier "significant" gaps

Runs `islr-seed07-s42` / `-s43` / `-s44` at 17d8adc (T4); every spec passed `check_freeze --commit 17d8adc
--profile phrases07 [--seed N]` (16 checks). Launch notes: queued attempts cancelled by hand were relaunched
unchanged; one s44 attempt stopped before training because Kaggle mounted the reference-spec dataset at
`/kaggle/input/<slug>` instead of `/kaggle/input/datasets/<user>/<slug>` — relaunched with the
`{DATASET_islr_reference_spec_phrases05}` placeholder (no recipe change). Frozen phrases07 was scored on
ASL Citizen validation and ASL Signs fold 0 inside the s42 notebook (mounted `islr-frozen-phrases07` output).

Single-sign exact decode (selection-side sets only):

| Set | Clips | frozen 07 | s42 | s43 | s44 | Seed floor (max seed pair) | \|s42 − f07\| |
|---|---|---|---|---|---|---|---|
| PopSign development | 2,677 | 87.08 % | 87.45 % | 86.55 % | 86.51 % | 0.93 pt | 0.37 pt |
| ASL Signs fold 0 | 14,076 | 67.87 % | 67.53 % | 67.83 % | 67.28 % | 0.55 pt | 0.35 pt |
| ASL Citizen validation | 1,045 | 76.84 % | 76.27 % | 78.28 % | 75.50 % | 2.78 pt | 0.57 pt |

Greedy WER on the seed-42 validation phrases (`decoding --phrases-spec`, 3,000 phrases, digest 7762260cf014928e —
the same set frozen 07 used, same seed): frozen 07 0.2327, s42 0.2323 (= its training log), s43 0.2394,
s44 0.2425; seed floor 0.0103 (s42 vs s44, paired bootstrap 95 % CI [−0.0176, −0.0031]). Caveat: frozen 07 and
s42 chose their checkpoint on this set, s43 / s44 on their own, so this set favours the first two; the
real-clip sets have no such bias.

- **Reproduction check: passes** on all three real-clip sets (|s42 − f07| below the seed floor each time);
  current code reproduces frozen phrases07 within seed noise.
- **Noise floor for later ablations** (pre-registered rule, frozen 07 included since the check passed —
  unchanged by including it): PopSign development 0.93 points, ASL Signs fold 0 0.59 points
  (f07 vs s44), ASL Citizen validation 2.78 points, seed-42-phrase WER 0.0103.
- **Paired tests see seed noise as significant.** Same recipe, different seed: s43 vs s44 on ASL Citizen
  validation McNemar p = 0.0015 (+25 / −54); frozen 07 vs s44 on ASL Signs fold 0 p = 0.049; s42 vs s44
  exact-phrase p = 0.0075. A paired test between two single runs measures clip-sampling noise only, which is
  why the floor rule is required on top of it. Earlier single-run comparisons in this log should be read
  with this in mind: phrases07 vs phrases05 on ASL Citizen test (+2.5 points, p = 2e-5) is inside the
  ASL Citizen validation seed spread (different split, same kind of set); PopSign development 72.8 → 87.1 %
  (frozen 05 → 07) is far outside it; phrases07-add4's −0.1 point on PopSign development was within it.
- Results: `results/phrases/seed07/` (runs, `real_clip_pairs.json`, `wer_on_s42val.json`, per-phrase CSVs).

### Follow-ups on the seed baseline (2026-11-28): seed ensemble, per-signer AdaBN, weight averaging — all offline, no GPU

**Seed ensemble** (`evaluation.seed_ensemble`; frame-averaged log-probabilities → greedy; every member first
reproduces its own `cross_dataset` per-clip result exactly). Fold 0 and ASL Citizen validation scored in
the private CPU notebook `islr-seed07-ensemble` (ASL Citizen never leaves Kaggle).

| Set | Members (s42 / s43 / s44) | s42+s43+s44 | vs best member | + frozen 07 | Seed floor |
|---|---|---|---|---|---|
| ASL Signs fold 0 (14,076) | 67.53 / 67.83 / 67.28 % | **69.99 %** (pooled 71.70) | +2.16 pt, +701 / −397, p = 3.5e-20 | 70.16 % | 0.59 pt |
| PopSign development (2,677) | 87.45 / 86.55 / 86.51 % | 88.38 % (pooled 89.88) | +0.93 pt, +79 / −54, p = 0.037 | 88.05 % | 0.93 pt |
| ASL Citizen validation (1,045) | 76.27 / 78.28 / 75.50 % | 78.37 % (pooled 79.52) | +0.09 pt, +22 / −21, p = 1 | 78.66 % | 2.78 pt |

Run-to-run variance holds real accuracy on fold 0 (well above the floor, every 2-member pair already
+1.6 to +1.8 points), at the floor on PopSign development, none detectable on ASL Citizen validation.
Fold 0 signers are the checkpoint-selection signers (validation phrases are stitched from their clips),
so its gain may be partly selection-side. Shipping the ensemble = 3× size and latency; a single-model
route (EMA weights, distillation) would recover only part of it.

**Weight averaging of the three seeds** (uniform soup, same init fold0-graph, BatchNorm buffers averaged),
PopSign development: exact 30.07 %, pooled 80.61 % (best member 87.45 / 88.79 %) — the fine-tuned seeds
are not in one linearly connected basin (decoding collapses first). Not pursued.

**Per-signer AdaBN on the phrase model** (`evaluation.adabn`; PopSign development, per signer two-fold
held-out halves, BatchNorm statistics re-estimated on 10 / 25 / 50 / all ≈ 445 unlabelled single-sign clips):
every model and every signer loses — exact decode −5.5 to −7.7 points with all clips, −6.0 to −9.4 with 10
(all p < 1e-20); pooled top-1 −0.4 to −1.0 with all clips. The isolated classifier's +1.1 to +1.5
(02_isolated_folds.md) adapted on the same kind of input it was trained on; the phrase model's statistics
come from stitched multi-sign phrases (transitions, holds), and single-sign clips move them off that
distribution — most visible in decoding. Not established: the implementation's positive control
(adapting on held-out signers' synthetic phrases should not hurt) has not been run. Per-signer BatchNorm
adaptation for single-sign use is dropped; it is also no evidence for a LayerNorm swap.

### Pre-registration: EMA weights — phrases07 recipe + `--ema-decay 0.999`, seed 42 (registered 2026-11-28, before launch)

Question: does an exponential moving average of the weights recover part of the accuracy the seed ensemble
shows sits in run-to-run variance (fold 0 +2.16 points), in one model of the same size and cost?

- **Arm.** Profile `phrases07-ema` (= `phrases07` + `--ema-decay 0.999`, e5fd5c4); seed 42; code at the
  commit that registers this; Kaggle `islr-ema07-s42` (T4); reference spec `islr-reference-spec-phrases05`,
  `--allow-diff spec_only code runtime_packages ema_decay`; the spec must pass `check_freeze --commit <this
  commit> --profile phrases07-ema`. Decay fixed a priori, not tuned: 0.999 per optimizer step (~625 steps per
  epoch → averaging horizon ~1,000 steps ≈ 1.6 epochs), warm-up d = min(0.999, (1 + n) / (10 + n)); BatchNorm
  statistics averaged with the weights. Everything else = the seed-42 baseline (`islr-seed07-s42`).
- **Checkpoint.** The EMA weights with the lowest WER on the run's own validation phrases (= the seed-42
  phrases, digest 7762260cf014928e, the baseline's set); the raw model's WER is logged per epoch, not used.
- **Comparator.** The seed-42 baseline (same seed, phrases, selection rule); noise floors from the seed
  baseline.
- **Primary (ASL Signs fold 0 exact decode, 14,076 clips).** Passes iff EMA − s42 > 0.59 points (the floor)
  and paired McNemar p < 0.05.
- **Guards.** PopSign development (2,677) not below s42 by more than 0.93 points; ASL Citizen validation
  (1,045) not below s42 by more than 2.78 points.
- **Adoption** additionally requires PopSign development ≥ s42 (fold 0 signers are the checkpoint-selection
  signers, so a fold-0-only gain may be selection-side) and a second seed (43, against `islr-seed07-s43`)
  passing the same primary. Reported either way: WER on the seed-42 phrases vs 0.2323 (floor 0.0103),
  EMA vs raw WER per epoch.
- **Not established by any of this:** a product improvement.

### Result: EMA weights (2026-11-29) — primary fails; no detectable difference from the seed-42 baseline

`islr-ema07-s42` (T4). **Deviation from the registration:** launched at 4044084, not dc464b4 — the only
commit between them is the docs split of this log (`git diff --stat dc464b4 4044084`: docs/experiments
only); against its own commit the spec passes `check_freeze --profile phrases07-ema --seed 42` (16 checks).

| Set | s42 | EMA | Δ | Floor | McNemar |
|---|---|---|---|---|---|
| ASL Signs fold 0 (primary) | 67.53 % | 67.52 % | −0.01 pt | 0.59 | +697 / −698, p = 1.0 |
| PopSign development (guard) | 87.45 % | 87.26 % | −0.19 pt | 0.93 | +93 / −98, p = 0.77 |
| ASL Citizen validation (guard) | 76.27 % | 76.46 % | +0.19 pt | 2.78 | +28 / −26, p = 0.89 |

Validation WER (the seed-42 phrases, the run's own set): EMA 0.2319 vs 0.2323, inside the 0.0103 floor.
Primary fails; guards pass; **not adopted**, no second seed. Raw vs EMA WER per epoch explains it: EMA is
far ahead mid-run (epoch 7 0.299 vs 0.346, epoch 14 0.247 vs 0.278) and the gap closes as OneCycleLR
anneals to ~0 (epoch 30: 0.2319 both; best EMA = last epoch). The annealed schedule already gives the
weight averaging EMA would add, so the ensemble's gain (fold 0 +2.16) is not variance that averaging
along one trajectory removes — it comes from different trajectories. EMA could still matter for a shorter
or constant-LR schedule (not tested). Results: `results/phrases/seed07/ema42/`, `ema42_vs_s42.json`.
