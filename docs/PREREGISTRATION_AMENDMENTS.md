# Pre-registration amendments (dated)

`docs/PREREGISTRATION.md` (added `fcc8acc`, anchor `569cfbb`, 2026-09-05) stays **frozen**. Its evidentiary
value depends on never being edited (`docs/conflicts.md` #13). A change to a pre-registered commitment is
recorded here instead. Each amendment is dated and numbered, names the register item it resolves, and
leaves the original readable beside it.

**Ordering evidence.** All amendments below are dated **2026-09-23** (B64). At that date:
- the only completed thesis training run is **E1 seed 42**, scored on VALIDATION only
  (`reports/b52_e1_seed42_completion.md`);
- no teacher, E2–E7 or **TEST** result exists for any stage.

[AM-16 onward carry their own dates.]

| # | Resolves | Subject |
|---|---|---|
| AM-1 | M8; PREREGISTRATION §9, U5 | Seeds |
| AM-2 | M6; PREREGISTRATION §7, U1 | λ_logit sweep budget and tie rule |
| AM-3 | M7; PREREGISTRATION §6, U2 | E6-KD trigger and weights |
| AM-4 | M9 | QAT schedule and checkpoint selection |
| AM-5 | M10 | TEST images with zero disease pixels |
| AM-6 | G7 | A class absent from TEST ground truth |
| AM-7 | M1; PREREGISTRATION U3 | Gradient clipping for E1, E2 and E3 |
| AM-8 | — | Seed-stability criterion and per-seed table |
| AM-9 | — | **Withdrawn before recording** |
| AM-10 | — | PTQ calibration |
| AM-11 | — | Optional controls not run |
| AM-12 | G5 | Augmentation library naming |
| AM-13 | (record) | Teacher acceptance and the published comparison |
| AM-14 | conflicts #9; PREREGISTRATION §12 disagreement 1 | The inferential family |
| AM-15 | DL-14 (completes AM-11) | Contingencies not invoked |
| AM-16 | — (amends AM-1, AM-8, AM-10, AM-11 and AM-13; notes AM-9) | Run additions |
| AM-17 | — (extends AM-1, AM-8, AM-13, AM-14 and AM-16) | Teacher record, effect-size rules, CWD-only arm, strata, TEST schedule and a descriptive SegNeXt-L arm (~~DRAFT~~ approved by the adviser, DL-65) |
| AM-17b | — (extends AM-17 items 7, 9 and 1(f)) | Channel-wise decomposition arms and teacher–student gap robustness (~~DRAFT~~ reported as approved by the adviser in person, DL-83) |
| AM-8a | — (extends AM-8) | Repeat rule for failed runs |
| AM-4a | — (extends AM-4 and AM-1) | QAT recipe pins, converted-model selection and the U4 clipping pilot (~~DRAFT~~ reported as approved by the adviser in person, DL-83; amended by AM-21) |
| AM-7a | — (extends AM-7; applies to AM-2, AM-16 items 2–3, AM-17 item 9, AM-8a) | Divergence handling for sweep candidates; pre-committed clipping value (~~DRAFT~~ reported as approved by the adviser in person, DL-83) |
| AM-18 | — (extends AM-1, AM-7a item 3, AM-8a, AM-13, AM-17 items 1, 9 and 11, AM-17b items 2–4; for KD targets only, conditionally supersedes contract M4's non-adoption of multi-draw averaging) | Teacher diagnostics R0, descriptive arm teachers (R1, R2; B-avg not executable) and KD arms (E3-X, W, conditional K8), go rule, pre-set defect rules (D1, D4), dataset duplicates (DRAFT; item 3(a) amended for E6 by AM-23) |
| AM-19 | — (amends AM-7, AM-7a items 1–4 and 6, AM-8a and AM-17 item 9; extends AM-1, AM-2, AM-7a item 5, AM-8, AM-16 items 1–3 and its cut rule, AM-17 items 4 and 6, AM-17b item 3 and AM-18 items 1, 2(c), 3, 6 and 7) | Schedule T/R, sweep decision dates, stops, repeats and cut records, card and launch order, runs with a cut or diverged parent, seed-43/44 divergence, seed stability with a missing run, AM-7's consequence under a schedule (DRAFT; items 1(a), 1(c), 1(d) and 3(b) amended under Schedule T by AM-22; item 4(c) amended for E7-E2 by AM-23) |
| AM-20 | — (amends AM-18's header request rule and item 6(a)'s availability rule; settles a reading of AM-18 item 6(b)) | The unsent approval request; AM-18 item 6(a) state "no approval"; the 2026-10-05 in-person approval, as reported (DRAFT) |
| AM-21 | — (amends AM-4a items 2–3; extends AM-19 item 3(a) for E5 and E6 runs) | Non-finite states in QAT runs (DRAFT; items 1(g) and 2(b) amended by AM-23 for AM-23's runs) |
| AM-19a | — (settles readings of AM-19's Definitions and items 2 and 3) | Readings of AM-19 for the KD sweeps (DRAFT) |
| AM-22 | — (amends AM-19 items 1(a), 1(c), 1(d) and 3(b) under Schedule T; extends AM-16's cut rule, AM-17 item 9, AM-18 items 2(c), 7(a) and 7(b), and AM-19 items 3(c), 3(d), 4(c), 6(a), 8 and 9) | Early TEST freeze once every registered run is settled; a launch cutoff for cuttable runs (DRAFT) |
| AM-23 | — (amends AM-18 item 3(a), AM-21 items 1(g) and 2(b) and the seed-42 QAT STOP of AM-22's Definitions for its own runs, and AM-19 item 4(c) for E7-E2; extends AM-4a, AM-10, AM-16 item 4, AM-17b item 4, AM-18 items 3(d), 7(b) and 8(c), AM-19 items 3(d) and 4, and AM-22's Definitions and items 1(a) and 2(a)) | Descriptive quantizations of E2 seed 42 (E6-E2, E7-E2) and of the arms' KD runs (E6-X) (DRAFT) |
| AM-24 | — (amends no registered run; adds no test) | Exploratory items after the freeze (EXPLORE-2): INT8-loss diagnostics and QAT variants, FP32 KD variants and, after TEST, PTQ variants, a float-head QAT, the x86-copy parity, the phone's latency and the phone demo (DRAFT) |

Code that implements an amendment is named by lane (L-AM…). Until that lane lands, the committed runtime
keeps its pre-amendment behaviour and its launch gates.

## AM-1 — Seeds (resolves M8; amends PREREGISTRATION §9 and U5)

Seeds **42 (primary), 43 and 44** for **E1 and E3**.
- E4/E7 are recomputed per seed.
- E5/E6 run once per seed and take the seed of their FP32 parent.
- **E2 runs at seed 42.** Seeds 43 and 44 are optional, budget permitting, with λ fixed from the seed-42
  sweep (ch3 f.136–137 treats E2 repetition as optional).
- The teacher is trained once.

All training randomness derives from the run seed, including data order and augmentation: the student
DataLoader generator follows `--seed` (B64 C1).

The frozen teacher's NMF inference stream stays seeded at 42 in every KD run (M4-KD), so teacher behaviour
does not depend on the student seed. QAT seeding and determinism flags arrive in lane L-AM1q.

The eight-test Holm family and the E3-vs-E6 non-inferiority check use the **seed-42 models only**. Seeds 43
and 44 enter only AM-8 and the per-seed table.

[Extended by AM-16: E2 seeds 43 and 44 also run.]

[Extended by AM-17 item 4.]

[Extended by AM-4a items 3 and 4: E5 seed 42 runs twice for the U4 clipping pilot, and the winner is the run of record; the QAT loader follows the run seed.]

[Extended by AM-18: the teacher of record is still trained once. Arm teachers R1 and R2 are separate descriptive fine-tunes; B-avg, an average of the record run's checkpoints, is not executable (only iteration 24,000 was retained).]

[AM-19 item 4: E4–E7 are made at a seed only when their parent is complete. Item 6(f): seeds 43 and 44 still enter no test.]

## AM-2 — λ_logit sweep (resolves M6; extends PREREGISTRATION §7 and U1)

- **Grid and budget.** {0.25, 0.5, 1, 2, 4} at seed 42, with the **full 80,000 iterations per candidate**.
- **Selection.** Select the highest dataset-level VAL all-class mIoU. A candidate's value is its
  best-checkpoint VAL all-class mIoU (strict >, earliest tie, as E1).
- **Ties.** Candidates within **0.5 percentage points** of the best are tied, and the tie goes to the
  **smallest λ**.
- **Boundary.** A boundary winner is reported as such; the grid is not extended.
- **Reuse.** The winning run **is E2 seed 42**, and λ is reused unchanged in E3.

[Extended by AM-19 item 2: a λ decision date; a non-default candidate that is neither finished nor diverged by its end is cut, and λ is selected among the finished candidates.]

## AM-3 — E6-KD trigger and weights (resolves M7; supersedes PREREGISTRATION §6 and U2)

- **Trigger.** E6-KD runs if the E3 → E6 drop in dataset-level **VAL** all-class mIoU is **greater than
  1.0 percentage point at seed 42**, with E6 scored on the **converted INT8** model.
- **If triggered.** E6-KD runs at seed 42 only. The Logit-KD and CWD weights are **0.5×** their E3 values,
  and T is unchanged. E6-KD is descriptive and outside the Holm family.
- **Withdrawn.** The clean-TEST trigger. The `family.json` E6-KD block stays a descriptive TEST observation
  and never launches a model.

Code: lane L-AM3.

[Extended by DL-39: E6-KD uses E3's one-epoch ramp per term and retains the supervised CE + Dice loss.]

[Extended by DL-51: E6-KD's projection starts from E3's trained projection.pt weights paired with the E3 checkpoint; FP32, never fake-quantized.]

[Code: L-AM3 B-1 30b3060 (merged 574e9a0), B-2 a95b73b (merged ebc1201); DL-07, DL-140.]

## AM-4 — QAT (resolves M9)

**Schedule.**
- **15 epochs, fixed**, with no early stopping.
- BN statistics are frozen after epoch 10, and observers after epoch 12.
- Physical batch size **16** (`configs/quant.py` `qat_real_run.batch_size_physical`).

**Selection.**
- A checkpoint is saved every epoch.
- After training, each checkpoint is converted (QNNPACK) and scored on VAL on CPU.
- The evaluated checkpoint is the epoch with the highest converted VAL all-class mIoU; a tie goes to the
  earlier epoch.

**Supplementary, descriptive.** Each selected QAT model is also scored with fake quantization disabled (its
FP32 weights after QAT). This separates extra fine-tuning from INT8 adaptation.

**Clipping pilot.** The QAT clipping pilot (U4) stays as registered. Once L-AM4 lands, the pilot compares its
candidates on converted-model VAL mIoU (AM-4's scoring).

Code: lane L-AM4.

[Extended by AM-4a.] [Amended through AM-4a by AM-21, 2026-10-07: non-finite states in QAT runs.]

## AM-5 — Zero-disease TEST images (resolves M10)

- TEST images whose evaluated mask has **no disease pixels** are excluded from per-image disease-only
  analyses: the paired tests and the per-image effect sizes.
- Their count is reported. They remain in every dataset-level metric.
- The exclusion depends on ground truth only, so the eligible set is identical across models.
- **mIoU-C.** Per-image mIoU-C is the mean of the image's per-image disease-class mIoU over its 15 corrupted
  variants (five corruptions × severities 1–3). The same exclusion applies.

Code: lane L-AM5.

## AM-6 — A class absent from TEST ground truth (resolves G7)

The headline dataset-level mIoU uses the **union-present** convention: a class absent from TEST ground truth
enters only if it is predicted. A sensitivity mIoU over the classes present in TEST ground truth is reported
**descriptively**.

Code: lane L-AM6.

## AM-7 — Gradient clipping (resolves M1; withdraws PREREGISTRATION U3)

**Rule.** One clipping rule for E1, E2 and E3.
- If E1 seed 42 logged gradient norms: max_norm = the smallest value in the 1-2-5 series that is ≥ 1.5 ×
  its maximum logged norm, applied to all three stages.
- Otherwise: **no clipping** in any of the three.

A NaN or divergence in any E2/E3 run stops the stage. One clipping rule is then adopted for all three, and
the FP32 stages are rerun.

**Divergence** means either of:
- (a) any non-finite loss or gradient norm; [K8-1 (R8-1, DL-04): at iteration 1 a non-finite total loss or gradient
  norm is a step-1 check failure (STOP; AM-7a item 4), not (a); (a) applies from iteration 2.]
- (b) after the distillation ramp, the 100-iteration mean total loss exceeding 5× its running minimum.

Both are read from per-iteration telemetry. (b) becomes an in-trainer abort in lane L-AM7.

**Branch applied: "Otherwise".** E1 seed 42 logged no per-iteration gradient norm. Its telemetry `train`
rows carry `loss, ce, dice, lr, iter, iter_seconds, samples_per_sec, wall_clock`, and `run_meta.grad_clip_norm`
is null (run directory verified 2026-09-23 against its `SHA256SUMS.txt`). E1, E2 and E3 are therefore
**unclipped**. From B64 C1 onward, the E1 and KD trainers log the per-iteration total gradient norm.

**Withdrawn.** The 8,000-iteration E2/E3 clip pilot (`DISTILLATION_GRAD_CLIP_NORM`).

Code: lane L-AM7. The E2/E3 real-run launcher still requires `--grad-clip-norm` until that lane lands.

[Interpretation recorded 2026-09-30 (DL-04): the (b) window and its running minimum are both computed over post-ramp iterations only; (a)'s gradient norm is the pre-clip norm over all trainable parameters; scope for arms A/F/G and E6-KD as in DL-04. Code: lane L-KD-HARDEN, which folds L-AM7.]

[Extended by AM-7a: a non-default sweep candidate's divergence stops that run only; the clipping value, if ever adopted, is pre-committed (AM-7a item 5).]

[Amended by AM-19 item 5: a divergence of E2 or E3 at seed 43 or 44 follows the arm rule. Item 7: when the full consequence fires, the schedule's dates do not move and a rerun sweep keeps its decision date.]

## AM-8 — Seed stability (descriptive; reported at the single TEST evaluation)

Stable iff all three hold:
- the seed-paired E1 → E3 dataset-level mIoU gain is **positive at all three seeds**;
- its mean exceeds the larger of the across-seed standard deviations of E1 and E3;
- the E3 → E6 drop is **below 2.0 percentage points at every seed**.

A per-seed table of dataset-level effects is reported for every planned comparison (descriptive).

The eight-test Holm family and the E3-vs-E6 non-inferiority check use the seed-42 models only. Seeds 43 and
44 enter only this criterion and the per-seed table.

[Extended by AM-16: the table includes E2 vs E3 at all three seeds.]

[Extended by AM-17 item 4 and AM-8a.]

[Extended by AM-19 item 6: each condition holds, fails or is not evaluable; conditions 1 and 3 fail at any existing seed that violates them; the verdict keeps two values and "not stable" carries its reason; an E3 divergence at seed 43 or 44 makes it not stable.]

## AM-9 — Withdrawn before recording

Latency and memory stay on the approved x86 path, with the fbgemm/x86 copy (ch3 f.154).

[AM-16 adds a supplementary ARM latency measurement; the x86 path stays official.]

## AM-10 — PTQ calibration

- The configuration is fixed: the registered qconfig.
- **128 TRAIN images, seed 42, one image per mini-batch.**
- One identifier list is shared by E4 and E7.
- There is no validation-based calibration choice.

Code: lane L-AM10 (enforce a calibration batch of 1).

[AM-16 adds three descriptive calibration subsets; the official models keep this list.]

## AM-11 — Optional controls

The extended-schedule E2 and the α_CWD sensitivity sweep are **not run**. Both are recorded as future work.

[Partly superseded by AM-16: the extended-schedule E2 and the α_CWD sweep now run; the DIST fallback and 'E2 as deliverable' remain not invoked (AM-15).]

## AM-12 — Augmentation library (resolves G5)

The augmentation library is described as the hand-written NumPy/PIL implementation (`src/data/transforms.py`).
Code is unchanged.

## AM-13 — Teacher acceptance (record)

- **Acceptance.** Teacher acceptance is R3 on VAL: strictly greater than **0.36314016580581665**.
- **Published comparison.** The comparison with the published 42.05% is descriptive and made at TEST
  evaluation only.
- **Upstream-protocol score.** At the single TEST evaluation the teacher is additionally scored under the
  upstream PlantSeg protocol, descriptively. That protocol is the repository's aspect-ratio-preserving
  resize, scored against original-resolution ground truth. That score, not the 512-canvas score, is the one
  compared with 42.05%.

Code: lane L-AM13.

[Extended by AM-16: every student is also scored under the upstream protocol at TEST; E1 also on VAL before the first KD run.]

[Extended by AM-17 item 1.]

[Extended by AM-18 items 1(d) and 6(b): the R3 comparison is also computed on duplicate-free VAL; if the teacher's margin over E1 seed 42 there is ≤ 0, no KD run launches and R3 is restated by its own amendment.]

## AM-14 — The inferential family (resolves the family ambiguity, conflicts #9)

The inferential family is the eight tests listed at ch3 f.139. The primary test is a one-tailed Wilcoxon with
Pratt zeros; the paired t-test is a sensitivity check; correction is Holm step-down. E3 vs E6 is assessed only
by the paired-BCa non-inferiority check. E1 vs E3 is descriptive.

**Verified read-only, 2026-09-23 (B64). `src/stats` builds exactly this family.**
- `CANONICAL_COMPARISON_IDS` (`src/stats/tests.py:32-35`) lists these eight in ch3's order.
- The Holm input `primary_p` is the Wilcoxon p-value (`tests.py:257-258`), with the call pinned at
  `tests.py:29-30` (`zero_method="pratt"`, `alternative="greater"`). The t-test never enters the family.
- Holm is step-down with a strict boundary (`tests.py:306-351`).
- E3 vs E6 exists only as the one-sided BCa non-inferiority task, and E1 vs E3 only as descriptive tasks
  (`src/stats/bootstrap.py:40-41`, `:117-131`).

No code lane is needed.

[Extended by AM-17 items 2 and 10(d).]

## AM-15 — Contingencies not invoked (completes DL-14)
The DIST fallback and the 'E2 as distilled deliverable' switch are not invoked under any outcome: E6 is
always built from E3, and E3 is reported whatever its result against E2. Dated 2026-09-23; no teacher,
E2–E7 or TEST result exists.

## AM-16 — Run additions (amends AM-1, AM-8, AM-10, AM-11 and AM-13; notes AM-9)

Dated 2026-09-24. State at amendment: E1 seed 42 exists (best VAL all-class mIoU 0.3631; TEST not
evaluated); no teacher, E2–E7 or TEST result exists. No item adds a test to the Holm family. Item 2 fixes
E3's α_CWD on VAL before any E3 result, and E6 and E7 inherit it through the E3 checkpoint. Every other
item is descriptive and changes no primary analysis.

1. E2 seeds 43 and 44 are planned runs, with λ fixed from the seed-42 sweep. The per-seed effect table
   (AM-8) includes E2 vs E3 at all three seeds. [AM-19 item 6(e): missing cells of the per-seed table; an E2 divergence at seed 43 or 44 is reported with the verdict.]
2. α_CWD sweep: after λ is fixed, E3 runs at seed 42 with α_CWD in {25, 50, 100} (β and T unchanged),
   80,000 iterations each. The highest best-checkpoint VAL all-class mIoU wins. The tie band is the
   larger of 0.5 pp and √2·s, where s is the sample standard deviation (n = 3) of E1's best-checkpoint
   VAL all-class mIoU over seeds 42, 43 and 44; √2·s is the standard deviation of a difference between
   two single runs, and the 0.5 pp floor guards against the n = 3 estimate running small. It is wider
   than DL-06's fixed 0.5 pp λ band because α has a pre-registered default (50) that a single-seed pick
   should not override on noise. s, the band and the three E1 values are recorded in the decision log
   after B66 and before the sweep launches; the sweep does not launch before that entry exists.
   Candidates within the band of the best are tied; a tie goes to 50 when 50 is tied, because 50 is the
   Chapter 3 and Shu et al. (2021) default, otherwise to the smallest α, as in the Chapter 3 λ rule. A
   winner at 25 or 100 is reported as a boundary result, and the grid is not extended. This departs from
   Chapter 3 p. 98, which fixes α_CWD = 50 and treats the sweep as a stability check: selection on VAL is
   pre-registered here before any E3 run, otherwise mirrors the λ_logit protocol (pp. 104–105) and never
   consults TEST. The winning run is E3 seed 42, and its α is used for E3 seeds 43 and 44. All three
   runs are reported as the Chapter 3 neighborhood-stability check. [Extended by AM-19 item 2: an α decision date, with selection among the finished candidates. The α = 50 fallback applies when no non-default candidate was launched by then.]
3. Longer-schedule controls: E1, E2 and E3 at seed 42 with 160,000 iterations each (poly schedule over
   the 160,000-iteration horizon; VAL every 4,000 iterations; best-checkpoint selection as in the
   80,000-iteration runs; E2/E3 use the selected λ and α). Descriptive, on clean TEST mIoU, with each
   run's measured GPU-hours reported alongside: each 160,000-iteration run against its 80,000-iteration
   run; E3 at 80,000 against E2 at 160,000 (the Chapter 3 sanity check); and E2 and E3 at 80,000
   against E1 at 160,000 (a longer-trained-baseline control; the runs are not compute-matched, since a
   KD iteration also runs the teacher forward pass and E1 at 160,000 stays cheaper than E2 or E3 at
   80,000; the measured GPU-hours make the gap visible). [DL-44: GPU-hours = the run's wall-clock from
   run_meta to run_end, validations included, from the run's own telemetry.] [AM-19 item 7(d): a control run under a superseded recipe is reported as superseded.]
4. Every student is also scored under the upstream PlantSeg protocol at the single TEST evaluation
   (descriptive), as the teacher is under AM-13. E1 is also scored this way on VAL, on the existing
   seed-42 best checkpoint, before the first KD run.
5. PTQ calibration sensitivity: E4 and E7 at seed 42 are also calibrated on three further 128-image
   TRAIN subsets, drawn by the AM-10 procedure with seeds 43, 44 and 45. Descriptive: reported per
   subset, with the range over all four calibration sets. The official E4/E7 models keep the AM-10
   list.
6. Robustness: the four non-noise corruptions (motion blur, JPEG compression, brightness, fog) are also
   scored at severities 4 and 5 (descriptive), following Kamann & Rother (2020), who average non-noise
   corruptions over severities 1–5 and noise over severities 1–3. Reported per severity and as that
   average. The mIoU-C, RPD and rCD definitions (inferential and descriptive) stay on severities 1–3.
7. Supplementary latency: the INT8 models E4–E7 (the QNNPACK artifacts of record) and their FP32
   parents E1 and E3 are also timed on an AWS c6g.xlarge (c6g.2xlarge if that thread count exceeds 4)
   (Graviton2, Arm Neoverse N1, the Cortex-A76-derived server core and the closest EC2 analogue to a
   mobile big core), on-demand, with the QNNPACK engine for INT8 and the existing latency protocol at
   the x86 path's fixed thread count. The aarch64 runtime is recorded: torch 2.1.0 and torchvision
   0.16.0 aarch64 CPU wheels with their hashes, OS image, kernel, CPU model and RAM; the x86 training
   image does not run there. Before timing, the ARM INT8 outputs on
   the first 16 VAL images (sorted by file name) are compared with the accuracy outputs of record (the
   QNNPACK-configured models as evaluated on x86 with the QNNPACK engine, never the fbgemm/x86 latency
   copies), with pixel agreement computed over valid (non-255) pixels; ARM timings are reported only if
   agreement is at least 99%, and the agreement is reported either way. Descriptive: the x86
   fbgemm-copy path stays official, and ARM and x86 latencies are not compared with each other (the
   FP32 parents give the within-host reference). This is a server-class ARM measurement, not an
   on-device one: it supersedes Chapter 3 p. 154's statement that no tests run on actual ARM devices
   only to that extent, and p. 141's statement that on-device mobile latency is not claimed stands.

Cut order if the schedule slips: the longer-schedule E3, then ARM latency, then the longer-schedule
E1, then the longer-schedule E2; the α sweep and E2 seeds 43/44 are cut last; items 4–6 are never
cut. If item 2 is cut, E3 runs at α_CWD = 50 (the Chapter 3 default) and no sweep is reported. Any cut
is recorded here before the affected run.

[Schedule extended by AM-17 item 9 and AM-17b item 3: overall cut order, launch order, λ shortfall rule and freeze dates.]

[AM-19 item 3: cuts are made only by the listed rules and are recorded in the decision log on the day they are made. Item 2(g): the α sweep is settled at its decision date, the one exception to this order.]

## AM-17 — Teacher record, effect-size rules, CWD-only arm, strata, TEST schedule and a descriptive SegNeXt-L arm (extends AM-1, AM-8, AM-13, AM-14 and AM-16)

Dated 2026-09-28. Status: DRAFT (group-recorded; adviser approval pending). [Approved by the adviser: decision log DL-65, recorded 2026-10-05.] State at amendment: E1
seed 42 exists (best VAL all-class mIoU 0.36314016580581665); the SegNeXt-B teacher run exists and
passed R3 (item 1). No E1 seed-43/44, E2–E7, KD, SegNeXt-L or TEST result exists; TEST has not been
evaluated. No item adds a test to the Holm family or changes an existing test, threshold, family
member or the teacher of record. Provenance: the 1.0 pp smallest effect of interest (item 2) and the
CWD-only arm (item 7) were proposed in the 26 Sep 2026 design review (rows 7 and 14) before the
teacher's score existed; items 1(f) and 11 were proposed after it and are descriptive only.

1. Teacher record (AM-13 applied; no rule changed).
   (a) Teacher of record: SegNeXt-B (MSCAN-B), iteration 24000 of run teacher_official_20260925T122252Z
       (sha256 8c0e649a1457782c99e02a3c81867c3b5aa55d924b697cc859455e6022179c4e), the best-VAL
       checkpoint of the 40,000-iteration recipe. R3: VAL all-class mIoU 0.38576993346214294 >
       0.36314016580581665. PASS. The threshold and comparator were recorded in DL-08/AM-13 at commit
       8084671 (2026-09-23T05:22:41Z), before the run started (2026-09-25T12:22:52Z). Checkpoint selection by
       best VAL among the interval evaluations was fixed by M12 (reports/b61_teacher_nmf_checkpoint_selection_lock.md §6, commit 5ecdd84, 2026-09-22T10:00:09Z; its best-VAL intent was locked as M5 in reports/b60_teacher_methodology_lock.md §2.3, commit 161e735, 2026-09-22T00:50:37Z)
       before the run. E1's own checkpoint was selected by the same best-VAL rule (20
       evaluations), so the R3 comparison is symmetric.
   (b) Protocol identity: the R3 score and E1's comparator share the VAL manifest (846 images,
       35f6788e…), preprocessing (transforms.py blob b68c1d25…), class map (d1418242…), ignore index
       255 and metric implementation (9898d6dc…); F1 of the CP-007 fact-check, SAME on every field.
       Disclosed differences: execution context (teacher CPU, batch 1, evaluator at 3c43f89, NMF
       stream seeded 42; E1 A40, batch 16, train_e1 at f77d05d7; E1 re-scored on CPU differs by
       6.49e-5, immaterial against the 2.26 pp margin; the E1 GPU pass did not hash its manifest, which
       DL-17's B66 re-score closes) and the union-present outcome for class 69 (absent from VAL ground
       truth; predicted by E1, IoU 0 and eligible; not predicted by the teacher, not eligible).
       Excluding class 69 from both would put E1 at about 0.3663 and the margin at about 1.95 pp. The
       union-present rule is the MMSegmentation nanmean convention of the upstream benchmark and is
       unchanged. Descriptive addition (recorded after the teacher score; changes no decision): for
       every model on VAL and TEST, dataset-level mIoU is also reported restricted to classes with
       ground truth in that split ("GT-present"). On TEST day every model is scored under one
       evaluator commit and one execution context (item 9). Because the teacher head's NMF bases are
       randomly initialised (rand_init = True; seeded stream M4-V), a GPU re-score of the teacher is a
       tolerance check only, never a gate; if one is logged during B66 it is recorded next to E1's
       6.49e-5. [Superseded in part by AM-17b item 2(c): the teacher is not re-scored on a B66 pod.]
   (c) The teacher of record is final for every inferential run and for E4–E7: it is not retuned,
       replaced or re-selected under any E2–E7, SegNeXt-L or TEST outcome. A conditional replacement
       by SegNeXt-L was considered on 2026-09-27 and rejected as post-hoc (decision log entry
       DL-30). The descriptive SegNeXt-L arm of item 11 never becomes the teacher of record.
       ConvNeXt-L and teacher-assistant chains remain future work (Chapter 5).
   (d) The teacher VAL curve (4k–40k) is reported descriptively: VAL mIoU peaks at 24k (71.5 epochs
       over 5,367 TRAIN images) and does not improve through 40k. [AM-18 item 9(d) records the ten interval VAL scores.]
   (e) Descriptive diagnostic: alongside AM-16 item 4's VAL score for E1, the teacher of record is
       scored on VAL under the upstream protocol (AM-13). The pair reports the protocol effect
       (upstream minus 512-canvas) on VAL. The 42.05% comparison stays at TEST (AM-13).
   (f) Descriptive diagnostic from existing artifacts (no run, no decision): per-class VAL IoU of the
       teacher of record minus E1 seed 42, from the R3 summary and the DL-17 B66 re-score artifact,
       tabulated by the item 8 strata, so the size of the teacher's edge on rare classes is visible
       before any KD result. It is reported with the results and is not used to select anything.

2. Smallest effect of interest (defines Chapter 3 p. 144's "sizable"). For every superiority
   contrast in the Holm family (E1 vs E2, E2 vs E3, E4 vs E5, E7 vs E6, E4 vs E7, E5 vs E6, E1 vs E6
   clean, E1 vs E6 mIoU-C), an effect is called sizable only if its Holm-adjusted test rejects and
   the seed-42 difference in dataset-level TEST all-class mIoU (dataset-level mIoU-C for the
   robustness contrast) is at least 1.0 pp in the hypothesised direction. A rejection with a smaller
   difference is reported as "detected, below the smallest effect of interest". Per-image mean ΔmIoU
   and the Hodges–Lehmann shift are reported alongside (Chapter 3 p. 144) and carry no second
   threshold. 1.0 pp mirrors the E6-KD trigger (AM-3). The 2.0 pp non-inferiority margin for E3 vs
   E6 is unchanged.

3. Minimum detectable effect (descriptive; recorded before any KD result). After B66 and before the
   first KD run, in the same decision-log entry as AM-16 item 2's α tie band:
   (a) per-image VAL disease-only mIoU (class indices 1–115, GT-present rule, AM-5 eligibility) for
       E1 seeds 42, 43 and 44, all from scripts/evaluate_model.py at one pinned commit on the same
       device (seed 42 from the DL-17 B66 re-score artifact); differences for the pairs 43−42, 44−42
       and 44−43;
   (b) planning n = 1,561 × the VAL eligible fraction (TEST masks are not read);
   (c) primary MDE_W by shifted-null simulation: for each pair, a constant shift δ is added to the
       observed differences; B = 2,000 resamples of size n (RNG seed 42) are tested with the
       pre-registered call scipy.stats.wilcoxon(zero_method='pratt', alternative='greater',
       correction=True, method='approx') at α = 0.00625; MDE_W is the smallest δ on a 0.001 grid with
       power ≥ 0.80 at δ and at the next two grid points (Monte Carlo noise guard;
       docs/lane_specs/part1.md lane 6); the largest MDE_W over the three pairs is reported;
   (d) analytic cross-check: SD_Δ = the largest of the three standard deviations;
       dz_MDE = (2.4977 + 0.8416)/√n (one-tailed α/8 = 0.00625, power 0.80, paired normal
       approximation); MDE_t = dz_MDE × SD_Δ, with its Wilcoxon-efficiency range MDE_t × [1.023,
       1.076] (asymptotic relative efficiency 0.955 and 0.864);
   (e) label: planning proxy — seed-pair differences approximate noise, not the spread of
       between-recipe differences, so the true MDE may be larger. Reported with the results; it
       changes no test or decision.
   (f) Power caveat (interpretation only; no decision). For interpretation, the per-image planning
       threshold is τ_P = 1.0 pp per-image mean shift in disease-only mIoU; it is a convention on the
       test's own scale and is not a conversion of item 2's dataset-level SESOI (no such conversion
       exists). If MDE_W > τ_P, every non-rejection in the Holm family is reported as "inconclusive at
       the smallest effect of interest" rather than as absence of an effect, and the MDE is stated
       next to each such result. This caveat is fixed by the item 3 entry before any KD result.

4. Seeds (restates AM-8). Seed 42 is the only inferential seed. Seeds 43 and 44 are reported per seed
   as descriptive tables of the eight contrasts, pairing same-seed runs; E4 and E7 are recomputed per
   seed, E5 and E6 fine-tuned per seed (Chapter 3 p. 122). Images are never pooled across seeds into
   one test. [Extended by AM-19 item 6.]

5. Readings of the AM-16 item 3 controls (fixed before those runs exist; descriptive; dataset-level
   all-class mIoU on TEST as AM-16 specifies, and on VAL where available; none changes which
   80,000-iteration checkpoint enters a test, a sweep selection or a threshold). With
   δ1 = E2@80k − E1@160k, δ2 = E3@80k − E1@160k, δ3 = E3@80k − E2@160k: δ ≥ 1.0 pp → the
   distillation gain survives the longer-training control; 0 < δ < 1.0 pp → it survives but is
   below the smallest effect of interest; δ ≤ 0 → the gain is reported as not separable from
   additional training and H1a (δ1), the full pipeline (δ2) or CWD's increment (δ3, Chapter 3 p. 98)
   is caveated accordingly. Each arm's 160k vs 80k difference is reported as training-budget
   sensitivity, with GPU-hours as AM-16 requires.

6. Selection asymmetry. E3 seed 42 is selected from three α candidates after λ selection, so E3
   receives three VAL selections that E2 does not. Chapter 4 discloses this. VAL scores of every λ
   and α candidate are tabulated (Chapter 3 p. 105). At the single TEST evaluation, two default
   candidates are also scored, descriptively: E2 with λ = 1 (Chapter 3's unit weight) in place of
   the selected E2 for E1 vs E2, and E3 with α = 50 (the pre-registered default) in place of the
   selected E3 for E2 vs E3; where a default is the selected run the two coincide. The selected runs
   remain the runs of record whatever these comparisons show. No other candidate is evaluated on
   TEST. [AM-19 item 2(e): a candidate cut at a decision date is tabulated with its reason and partial scores. Under this item it is never scored on TEST.]

7. CWD-only arm (descriptive; identifies the pixel-wise Logit-KD term). One run, seed 42, 80,000
   iterations: E1's recipe plus both channel-wise terms (feature map at 32×32 through the bias-free
   1×1 160→320 projection against MSCAN-B Stage 3, T²/C with C = 320; logit map at 64×64, C = 116)
   at E3 seed 42's selected α, β = 3, T = 4, with the same distillation-weight ramp, and no
   pixel-wise Logit-KD term; same teacher of record, projection, data, schedule, hardware rule and
   best-VAL checkpoint selection as E3. α is inherited from E3 (selected with Logit-KD present), not
   re-selected; this is disclosed. It completes the seed-42 2×2 grid with E1, E2 and E3. Readings
   (dataset-level all-class mIoU, VAL and TEST): A − E1 = channel-wise terms alone; E3 − A =
   pixel-wise Logit-KD given the channel-wise terms; (E3 − A) − (E2 − E1) = interaction. Reported on
   VAL and TEST clean mIoU (all-class and disease-only). No test; not in the Holm family; not a
   parent of E4–E7; not in the robustness analyses. Launches after the α sweep.

8. Rare-class strata (descriptive; TRAIN only). Before the first KD run, the 115 disease classes are
   ranked by pixel share in the original-resolution TRAIN annotation masks (background 0 excluded)
   and assigned to terciles by rank (38/38/39 classes); classes present in fewer than 20 TRAIN images
   are flagged. The assignment is committed as a file with its sha256. After TEST, per-class IoU
   changes are tabulated by stratum for E1→E2, E2→E3, E1→E3, E1→E4, E1→E5, E1→E6, E3→E6 and E3→E7,
   with the classes whose IoU falls to 0 after INT8 conversion; classes with no TEST ground truth are
   reported as not evaluable. No test.

9. Schedule and TEST freeze (extends AM-16's cut rule; AM-16's own order, its α = 50 fallback and its
   never-cut items 4–6 stand unchanged). TEST manifest freeze 2026-12-18; single TEST evaluation no
   later than 2026-12-21 (Asia/Manila); no run is added to TEST after the freeze. A run not complete
   and hashed at the freeze is cut in this order, each cut recorded in the decision log before TEST:
   the SegNeXt-L arm (item 11); the CWD-only arm; then AM-16's order (longer-schedule E3, ARM latency,
   longer-schedule E1, longer-schedule E2, then the α sweep and E2 seeds 43/44); then E5 and E6 seeds
   43/44; then E3 seeds 43/44. Launch order: the α = 50 candidate is launched first in the α sweep and
   the λ = 1 candidate first in the λ sweep, so the AM-16 fallback (a cut sweep means α = 50) and the
   λ rule are always executable; if fewer than five λ candidates finish by the freeze, λ is selected
   among the finished candidates by the AM-2 rule and the shortfall is disclosed. Never cut: every
   seed-42 run the Holm family and the non-inferiority check need (E1–E7; E6-KD if triggered); E4 and
   E7 for all seeds (calibration passes only); AM-16 items 4–6; the item 3 MDE entry and the item 8
   strata file. E6 seed 42 must have its converted-model VAL score by 2026-12-14 so that E6-KD, if
   triggered (AM-3), finishes before the freeze. If a never-cut run cannot finish by the freeze, the
   TEST date moves and, if it moves past 2026-12-28, the MVA 2027 submission is dropped; TEST is
   evaluated once and is never split or repeated; the analysis does not change. Before the first KD
   run, the full metrics → Holm → BCa pipeline is dress-rehearsed on the E1 seed-42/43/44 VAL outputs.
   The TEST-day manifest (checkpoint hashes, evaluator commit, corrupted-TEST cache checksums,
   calibration index) is drafted by 2026-11-30 and frozen at the freeze date. [Extended by AM-18 item 7(b): every AM-18 arm is cut before the arms listed here.] [Amended by AM-19: the dates of item 1 (Schedule T or R, whichever is in force), with the E6 and manifest-draft dates as planning dates; a late never-cut run moves the freeze day by day (item 1(d)); card and launch order (item 1(e)); the shortfall at the decision dates (item 2); stops and cut records (item 3); "complete and hashed" (Definitions); E4 and E7 with their parent (item 4); the manifest's TEST-derived entries (item 1(c)); rerun E1 at seeds 43/44 at the end of the cut order (item 7(b)).]

10. Record corrections (no rule change).
    (a) Counted splits 5,367 / 846 / 1,561 (TRAIN and VAL counted in the CP-007 fact-check; TEST from
        reports/dataset_report.md:30-31, not re-counted, per EVALUATION_CONTRACT §7.2); Chapter 3
        pp. 126, 133 and 146 approximations superseded.
    (b) 116 output classes (background 0 plus 115 diseases; Chapter 3 p. 103's "115 output channels"
        superseded); student parameters 2,933,688 (backbone and LR-ASPP head with the 116-class
        classifiers, training-only projection excluded; Chapter 3 Table 3.3 p. 111's "5M-param"
        superseded); image padding with the 8-bit ImageNet mean (124, 116, 104), mask padding 255.
    (c) CWD feature term at 32×32 (student C5, 160→320 projection, against MSCAN-B Stage 3, 320
        channels), CWD logit-map and Logit-KD terms at the native 64×64 (stride-8) logit grid, validity
        mask downsampled by nearest neighbour to each grid. [Corrected 2026-09-30 (DL-48): the validity
        mask is downsampled by an all-valid min-pool (a cell is valid only if every pixel it covers is
        valid), the rule the code has implemented since B32 and the contract records; "nearest neighbour"
        was a misdescription. No rule or output changes.]
    (d) Per-image mIoU-C for the E1 vs E6 robustness test (STATISTICAL_ANALYSIS_CONTRACT :106-114;
        src/stats/robustness.py): per-image disease-only mIoU in each of the 15 cells (five
        corruptions × severities 1–3), averaged over severities within each corruption and then with
        equal weight over the five corruptions, which equals the flat 15-cell mean because eligibility
        is a per-image property; images with no disease ground truth are excluded under AM-5 (lane
        L-AM5); n equals the clean-test n.
    (e) Chapter 3 p. 91's summary sentence superseded by p. 139 and AM-14; 42.05% is the single-run
        SegNeXt-B result on the 7,774-image release (Wei et al., 2026); the 2024 preprint's 53.89%
        refers to the older release and is not a comparator. [Source recorded by AM-18 item 9(a): arXiv 2409.04038v1, "Evaluation on PlantSeg" (text: 53.89%; its Table 3: 44.52% for MSCAN-L).]
    (f) Upstream recipe (tqwei05/PlantSeg at 1a3dd4d, 2025-03-25): the repository ships MSCAN-T and
        MSCAN-L PlantSeg configurations only (no MSCAN-B); both use AdamW 6e-5, betas (0.9, 0.999),
        weight decay 0.01, head lr_mult 10, batch 16, LinearLR warm-up 1,500 iterations then PolyLR
        power 1.0 with end = 160,000 inside a 40,000-iteration loop, checkpoints every 10,000 (no
        best-checkpoint selection, per B60 §1; base files not re-fetched), backbone-only initialisation from the ImageNet MSCAN pretrain
        (mscan_l_20230227-cef260d4.pth for L), and the MMSeg pipeline (RandomResize (2048, 512) ×
        [0.5, 2.0], RandomCrop 512 with cat_max_ratio 0.75, RandomFlip, PhotoMetricDistortion); the L
        configuration sets num_classes = 116, the T configuration 115. The MSCAN-B configuration of
        record (configs/teacher/segnext_mscan-b_1xb16-adamw-40k_plantseg116-512x512.py) takes its optimizer and schedule settings from these configurations and its base from the MSCAN-B ADE20K 160k configuration: initialisation ADE20K full-model checkpoint
        segnext_mscan-b_…_20230209_172053-b6f6c70c.pth, scheduler end
        40,000, training pipeline repository. Chapter 3 p. 102's "the
        repository configuration that produced the published 42.05%" is read as "the repository's
        PlantSeg schedule with the MSCAN-B architecture"; the differences above are disclosed in
        Chapter 4 and qualify the descriptive 42.05% comparison (AM-13).
    (g) Chapter 3 Table 3.3 p. 111 is corrected: MSCAN-L's Stage-3 width equals MSCAN-B's (320
        channels; Guo et al., 2022, Table 2; upstream configs); SegNeXt-L differs in depth
        ([3, 5, 27, 3] vs [3, 3, 12, 3]) and decoder width (1,024 vs 512), so the channel-width reason
        for rejecting it applies only to ConvNeXt-L (768 channels, different family).

11. SegNeXt-L descriptive arm (recorded after the teacher of record's R3 score and before any
    SegNeXt-L, KD or TEST result; motivated by the measured 2.26 pp VAL gap; descriptive only).
    (a) Fine-tune: SegNeXt-L (MSCAN-L), configuration identical to the MSCAN-B configuration of record
        (configs/teacher/segnext_mscan-b_1xb16-adamw-40k_plantseg116-512x512.py) in every field —
        initialisation policy (ADE20K full-model checkpoint via load_from, classifier-only
        re-initialisation to 116 classes), M2/M3 transforms, optimizer, warm-up and horizon-corrected
        schedule, seed 42, 40,000 iterations, batch 16, M4 NMF policy, M11 isolation, M12 best-VAL
        checkpoint selection, readiness rules R1–R4 — except the architecture fields inherited from the
        upstream MSCAN-L ADE20K base configuration: depths [3, 5, 27, 3], drop_path_rate 0.3,
        LightHamHead channels = ham_channels = 1,024 (embed_dims [64, 128, 320, 512] are identical to
        B's), and the matching initialisation checkpoint
        segnext_mscan-l_1x16_512x512_adamw_160k_ade20k_20230209_172055-19b14b63.pth (ADE20K full model,
        50.99 mIoU; sha256 recorded on first download, as for B). The configuration diff against the B
        file is measured and recorded before launch; any other difference is recorded before launch.
        Hardware: the fine-tune's peak memory at batch 16 is projected at 49.6 GiB from a measurement
        that reproduces the B fine-tune's measured A40 peak within 0.26%, so it does not fit an A40; it
        runs at batch 16 on an NVIDIA A100 PCIe 80GB (Secure Cloud), and the first-iteration peak is
        recorded as the measurement. The batch size is never reduced. DL-17 (student runs on A40) is
        unaffected; teacher hardware is not an inferential invariant. Launch: only after adviser
        approval of AM-17 and the audited lane plan (DL-32), on its own pod; never on the critical
        path; cut first (item 9).
    (b) Go/no-go for the KD arm (VAL only, descriptive). L's readiness score is computed by the same
        path that produced the teacher of record's R3 value: scripts/teacher_readiness_r3.py with the L
        configuration, the thesis evaluator at the L-lane pin, CPU, batch 1, M4-V stream seeded 42, VAL
        manifest 35f6788e…. Before L's score is read, the teacher of record is re-scored by that path on
        the same host and must lie within 1e-4 of 0.38576993346214294 (the difference is recorded);
        otherwise the evaluator is diagnosed first. E2-L, E3-L and E7-L run only if L's score exceeds
        0.38576993346214294; if L's score lies within 1e-4 of that constant, the comparison against the
        same-host re-score of the teacher of record decides and the case is disclosed. L's in-training
        best VAL (the M12 selection record) is recorded, not used. This rule is recorded in the decision
        log before any L score exists. Otherwise L is reported as a teacher-strength note and no
        L-teacher KD is run.
    (c) Arm: E2-L and E3-L at seed 42, 80,000 iterations, E1's recipe, λ and α inherited from the
        seed-42 sweeps of record (tuned for the B teacher; disclosed, may understate L); the same
        160→320 projection (MSCAN-L Stage 3 is 320 channels), 64×64 logit grid, ramp, hardware rule
        and best-VAL checkpoint selection as E2/E3. E7-L = PTQ of E3-L with the AM-10 calibration
        list (calibration pass only). No E4/E5/E6-L, no seeds 43/44, no robustness scoring. Before
        E2-L launches, a smoke step (L forward in eval mode plus a student KD step at batch 16) must
        fit on the A40; otherwise the KD arm is not run and this is recorded.
    (d) Reporting (descriptive; no test; not in the Holm family; not a parent of any inferential
        run): VAL and TEST clean dataset-level mIoU (all-class, GT-present, disease-only) and
        per-image mean ΔmIoU with BCa 95% CIs for E2-L − E2, E3-L − E3 and E7-L − E7 (teacher-strength
        effect at fixed λ, α, and whether it survives PTQ); L is also scored under the upstream
        protocol at TEST (AM-13 procedure) against the published 44.52%, with the initialisation and
        scheduler differences of item 10(f) disclosed.
    (e) No promotion: whatever the L arm shows on VAL or TEST, the teacher of record (item 1) and
        every E2–E7 of record are unchanged, and E6 and E7 of record are built only from E3. The arm
        is cut first (item 9). A conditional replacement of the teacher of record by SegNeXt-L
        (promotion if L ≥ B + 1.0 pp on VAL) was considered and rejected as post-hoc (DL-30).
    (f) Pre-registered reading of the L arm against a null (descriptive). If H1a or H1b is not rejected
        and, at the same TEST evaluation, E3-L − E3 (or E2-L − E2) is at least 1.0 pp in dataset-level
        all-class mIoU, the discussion attributes the null to teacher strength as one candidate
        explanation, alongside the item 3(f) power caveat; if the L arm shows no such gain, teacher
        strength is reported as not supported. Neither reading changes any test, threshold or run of
        record. [AM-18 item 7 places the L arm in the run and cut orders; items 3 and 3(e) apply the target construction of record and the arm divergence rule to its KD runs; item 11 is otherwise unchanged.]

Code: L-AM17-MDE (item 3, simulation + analytic), L-AM17-STRATA (item 8), L-AM17-CWDONLY (item 7),
L-AM17-DEFAULTS (item 6 TEST inference of the two default candidates; part of the TEST manifest),
L-AM17-GTPRESENT (item 1(b) metric variant; metrics lane), L-AM17-PERCLASS (item 1(f), artifacts
only), L-AM17-L (item 11: teacher config, preflight, E2-L/E3-L/E7-L launchers); item 1(e) rides on
L-AM13.

## AM-17b — Channel-wise decomposition arms and teacher–student gap robustness (extends AM-17 items 7, 9 and 1(f))

Dated 2026-09-28. Status: DRAFT (group-recorded; adviser approval pending). [Reported as approved by the adviser in person: decision log DL-83, recorded 2026-10-07.] State at amendment: as
AM-17 — E1 seed 42 and the SegNeXt-B teacher of record exist; no E1 seed-43/44, E2–E7, KD, SegNeXt-L
or TEST result exists. Both items are descriptive: no test is added to the Holm family and no test,
threshold, family member, teacher of record or run of record changes.

1. Channel-wise decomposition arms F and G (descriptive; seed 42; teacher of record).
   (a) F = feature-map channel-wise term only: E1's recipe plus the feature-map CWD term (student C5
       through the bias-free 1×1 160→320 projection against MSCAN-B Stage 3 at 32×32, T = 4, T²/C
       with C = 320) at E3 seed 42's selected α; no logit-map channel-wise term; no pixel-wise
       Logit-KD. α is inherited (selected with Logit-KD and the logit-map term present); disclosed.
   (b) G = logit-map channel-wise term only: E1's recipe plus the logit-map CWD term (116-channel
       logits at the native 64×64 grid, T = 4, T²/C with C = 116, β = 3); no feature-map term, hence
       no projection module; no pixel-wise Logit-KD. G depends on no sweep.
   (c) Common spec: 80,000 iterations, seed 42, the same data, schedule, distillation-weight ramp,
       validity-mask handling, hardware rule and best-VAL checkpoint selection as E3 and arm A (AM-17
       item 7). A term that is off is not instantiated, not zero-weighted. F and G correspond to the
       feature-only and logits-only rows of Shu et al. (2021) Table 5.
   (d) Grid: with E1 (neither term) and A (both), F and G complete the 2×2 {feature-map term,
       logit-map term} within the no-Logit-KD stratum. The remaining 2³ cells (Logit-KD plus one
       channel-wise term) are not run.
   (e) Readings (dataset-level all-class mIoU on VAL and TEST; disease-only and GT-present alongside;
       per-image mean ΔmIoU with BCa 95% CIs): F − E1 and G − E1 (each term alone), A − E1 (both),
       A − F − G + E1 (interaction), E3 − A (pixel-wise Logit-KD given both terms, as AM-17 item 7).
       Each reading is reported next to the seed-noise scale of AM-16 item 2: s for a single run,
       √2·s for a two-run contrast, 2s for the interaction; a reading inside that scale is reported
       as not distinguishable from seed noise. No test; not in the Holm family; not parents of
       E4–E7; not in the robustness or efficiency analyses.
   (f) Launch: G after the KD code lane lands (no dependency on λ or α); F and A after the α winner
       exists. Cost ≈ 29–33 h per arm (INFERRED from the measured E1 and teacher rates).

2. Teacher–student gap robustness on VAL (descriptive; selects nothing; reported before any KD
   result; existing checkpoints only).
   (a) Image-level bootstrap (B = 10,000, RNG seed 42, BCa; percentile fallback where the
       acceleration is degenerate, as Chapter 3 p. 122) 95% CI of the dataset-level VAL mIoU gap,
       teacher of record minus E1 seed 42, under the union-present rule (all-class, the R3 rule) and
       the GT-present rule (AM-17 item 1(b)); class eligibility is recomputed inside every replicate
       under each rule; the statistic is computed from per-image per-class confusion contributions
       resampled over the 846 VAL images. Point estimates of record: 2.26 pp (union-present) and
       about 1.95 pp (GT-present; INFERRED arithmetic until computed).
   (b) Per-image VAL disease-only mIoU differences (teacher − E1) on the AM-5-eligible images:
       median, IQR, mean, SD, share of images where the teacher is better, share of exact ties, and
       the Hodges–Lehmann shift. The SD is reported next to AM-17 item 3's SD_Δ as a between-model
       spread reference; it is not used in the MDE or in any decision.
   (c) Inputs: both models scored on one device with one metrics implementation. Pairing of record:
       the R3 teacher artifact (CPU, evaluator 3c43f89, manifest 35f6788e…) with the B66-prep Q12 CPU
       re-score of E1 seed 42 (same manifest, metrics blob cbd5fa86…); the Q12 artifact lacks per-image
       contributions (CP-007a finding G3), so both models are re-scored once on CPU in the pinned images (teacher and student)
       after B66 (lane L-AM17B-GAP) and the two artifacts are recorded; the teacher is never re-scored on a
       B66 pod. The pairing used is stated with the result.
   (d) Uses: interpretation of the KD results and of AM-17 item 1(f); the CI does not gate, select
       or replace anything. [AM-18 item 6(b) uses the item 2(c) artifacts for a pre-set gate on duplicate-free VAL. The CI itself still gates nothing.]

3. Placement in AM-17 item 9. Cut order for runs not complete and hashed at the freeze, first to
   last: the SegNeXt-L arm (AM-17 item 11); G; F; A (AM-17 item 7); then AM-16's order; then E5 and
   E6 seeds 43/44; then E3 seeds 43/44. Item 2 of this amendment has no run to cut. Never-cut items
   are unchanged. [Extended by AM-18 item 7(b).] [AM-19 item 1(c): "the freeze" in this cut rule is the original freeze date of the schedule in force. Item 7(b) adds the rerun E1 runs at seeds 43/44 at the end.]

4. Arm freeze. AM-17 and AM-17b close the set of exploratory arms. Any later arm requires its own
   amendment before its launch and is cut before every arm listed here. [AM-18 registers arms under this rule (B-avg, R1, R2, W, conditional K8); they are cut first.]

Code: L-AM17B-FG (per-term instantiation switches in the KD lane; F/G launchers), L-AM17B-GAP
(paired image-level BCa on VAL from per-image confusion contributions; per-image difference summary;
reuses the paired dataset-level statistic of the non-inferiority lane where it exists).

## AM-8a — Repeat rule for failed runs (extends AM-8)

Dated 2026-09-28. A run is repeated with the same seed only after a documented infrastructure fault
(crash, host or pod failure, corrupted artifact, wrong configuration). The fault report is written and
sha256-listed in the run's durable evidence folder before the repeat launches, and committed at the next
write session. The failed run's logs and partial checkpoints are kept. No selection between a failed run
and its repeat is ever made: the repeat replaces the failed run. A run that finishes without a documented
fault is never repeated. The same rule governs a repeat of the DL-17 evaluator pair or its comparator.
Non-finite losses in E2/E3 follow AM-7/DL-04, not this rule.

[K8-1 (R8-1, DL-04): a non-finite total loss or gradient norm at iteration 1 is a step-1 check failure, not AM-7 (a): the run stops for investigation and this rule governs any repeat (AM-7a item 4).]

[Extended by AM-18's execution rules to the item 1 statistic scripts: a repeat also follows a script defect shown by a diff.]

[Amended by AM-19 item 3(a): a run stopped by the operator, the pod or the host is repeated under this rule, and a non-divergence abort is repeated once.]

## AM-4a — QAT recipe pins, converted-model selection and the U4 clipping pilot (extends AM-4 and AM-1)

Dated 2026-09-28. Status: DRAFT (group-recorded; adviser approval pending). [Reported as approved by the adviser in person: decision log DL-83, recorded 2026-10-07.] [In force for every QAT run, whatever its approval status: AM-21 item 4.] State at amendment: no E4–E7 run or result exists. Source: the 28 Sep 2026 lane-spec audit (docs/lane_specs/part2.md, lane 6). No test is added to the Holm family.

1. Recipe pins (the values of record; AM-4 already states the epochs, both freeze points and batch 16, and this item adds the rest): SGD with momentum 0.9, learning rate 3e-4, cosine schedule with T_max = 15 × steps per epoch, weight decay 1e-4, batch 16, no EMA; 15 fixed epochs with no early stopping; observers on from the first step (moving average); BN statistics frozen from the first step of epoch 11 and observers from the first step of epoch 13 (epoch boundaries replace step fractions); the quantization configuration of record in configs/quant.py, with its weight and activation observers recorded in run_meta.
2. Checkpoint selection: each epoch's checkpoint is converted (QNNPACK) and scored on VAL on CPU with scripts/evaluate_model.py (canvas protocol); the highest dataset-level VAL all-class mIoU wins, and ties go to the earlier epoch. Fake-quant VAL is recorded and never selects. [Amended 2026-10-07 — AM-21 item 2: an epoch whose checkpoint state is not finite is excluded.]
3. U4 clipping pilot (a VAL selection, disclosed): E5 seed 42 is run twice in full, with global-norm clipping at 1.0 and at 5.0. The winner under item 2's score is E5 seed 42 of record; a tie within 0.1 pp goes to 5.0. The losing run is retained and reported. The winning value is used for E5 seeds 43/44, E6 (all seeds) and E6-KD. Chapter 4 discloses that QAT receives 2 × 15 VAL evaluations (clip value, epoch) while PTQ receives one calibration configuration (Chapter 3 p. 127), the E4-vs-E5 analogue of AM-17 item 6. [Amended 2026-10-07 — AM-21 item 3: a pilot run that becomes non-finite (state, logged loss or pre-clip gradient norm) is rejected.]
4. Seeding (AM-1): the QAT data loader is built with the run seed; torch, numpy and Python are seeded from --seed; determinism settings as in train_e1.
5. Sources: E5 starts from E1's best.json checkpoint of the same seed; E6 from E3's, which carries no projection keys (asserted on load).

Code: L-AM4, L-AM1q.

## AM-7a — Divergence handling for sweep candidates and the pre-committed clipping value (extends AM-7; applies to AM-2, AM-16 items 2 and 3, AM-17 item 9 and AM-8a)

Dated 2026-09-30. Status: DRAFT (group-recorded; adviser approval requested). [Reported as approved by the adviser in person: decision log DL-83, recorded 2026-10-07.] In force for every
abort that occurs after this amendment is committed; the adviser's later approval or rejection does
not reclassify an abort that has already occurred (a rejection restores AM-7's full consequence for
later aborts only). State at amendment: E1 seeds 42, 43 and 44 (VAL only) and the SegNeXt-B teacher
of record exist. No E2, E3, A, F, G or other KD run has started, no KD result exists, and TEST has
not been evaluated. No test is added to the Holm family; no test, threshold, family member, grid,
tie rule, seed or teacher changes.

1. Definitions. A divergence is AM-7 (a) or (b) under the reading of record (DL-04), determined
   solely by the trainer's own abort, which writes a `run_abort` record naming the rule, the
   iteration and its diagnostics (input finiteness, teacher-output finiteness, parameter finiteness,
   the offending values). A run that finished (has a `run_end` record) is never reclassified as
   diverged, and a `run_abort` record is never reinterpreted after the fact. An abort whose
   diagnostics show non-finite input tensors or non-finite teacher outputs is a fault, not a
   divergence: the run stops, is investigated, and any repeat follows AM-8a. A run stopped by any
   other means (operator, pod, host) has no divergence status: it is an unfinished run under AM-17
   item 9, and the reason for the stop is recorded. Default candidates: λ = 1 (AM-17 items 6 and 9)
   and α = 50 (Chapter 3 p. 98; Shu et al., 2021). Non-default candidates: λ ∈ {0.25, 0.5, 2, 4}
   (AM-2) and α ∈ {25, 100} (AM-16 item 2). [AM-19 items 2(c) and 3(a): a run stopped by any other means is repeated under AM-8a; a non-default candidate with no finished run at the end of its decision date is cut there.]

2. Non-default candidate. A divergence in a non-default candidate stops that run only. The run is
   recorded as diverged; its `run_abort` record, telemetry and partial checkpoints are kept and
   hashed as durable evidence. It is excluded from its selection; the other candidates continue; no
   clipping rule is adopted and nothing is rerun. The diverged value is never relaunched — not with
   clipping, not with the same seed, not at another seed (AM-8a: a divergence is not an
   infrastructure fault) — and the grid is not extended. The selection runs as soon as every
   non-diverged candidate has finished, among the finished candidates, under the unchanged AM-2 or
   AM-16 item 2 rule (value, band, tie-break). The diverged run's directory is a required input of
   the selection: the selection refuses to run without it, verifies the abort record, and writes the
   exclusion into the selection file. Boundary: a winner at a registered grid end is flagged as
   before; a winner that is the smallest or largest finished value with a diverged neighbour is
   flagged "edge of the finished set (AM-7a)". The candidate table (AM-17 item 6) lists the
   diverged value as "diverged (AM-7a)" with the rule, the iteration, its partial VAL scores up to
   the abort and its GPU-hours; partial scores never enter a selection. [AM-19 item 2: with a cut candidate, the selection runs after the end of the decision date.]

3. Default candidates and other runs. AM-7's full consequence — the stage stops, one clipping rule
   is adopted for E1, E2 and E3, the FP32 stages are rerun — applies unchanged to a divergence in a
   default candidate (λ = 1; α = 50 at the selected λ) and in E2 or E3 at seeds 43 and 44 (the
   recipe of record at another seed). When it fires, the fate of the other candidates is
   immaterial: every E2/E3 run is rerun under the adopted rule. Arms A, F and G and the
   160,000-iteration controls (AM-16 item 3) follow DL-04's arm rule: the run stops, is recorded as
   diverged, is not rerun and triggers no clipping rule; the 160,000-iteration schedule is a
   descriptive control whose divergence is evidence about the longer schedule, not about the
   80,000-iteration recipe of record. [AM-18 item 3(e): the AM-18 KD arms and the SegNeXt-L arm's KD runs follow this arm rule.] [Amended by AM-19 item 5: E2 and E3 at seeds 43 and 44 follow the arm rule. Item 7 fixes what the full consequence reruns under a schedule; "not rerun" applies within one recipe.]

4. Edge cases. If only λ = 1 finished, λ = 1 is selected as the sole finished candidate
   (n_finished = 1) and the whole sweep is reported; if only α = 50 finished, α = 50 is selected the
   same way. Each is a completed sweep, not AM-16 item 2's cut (a cut means the runs did not happen
   and no selection file exists). A diverged default candidate follows item 3. A run that stops for
   any other reason — an iteration-1 check failure, a non-finite VAL score, a fault — is refused by
   the selection as a STOP for investigation: it is never excluded and never a shortfall, and AM-8a
   governs any repeat. [Amended by AM-19 items 2(b)–(c) and 3(a): after the end of a decision date, a non-default candidate that is neither finished nor diverged is cut, whatever stopped it; a non-divergence abort is repeated once. The default candidate keeps this STOP.]

5. Pre-committed clipping value. If AM-7's full consequence fires, no clipping value is chosen at
   that time. max_norm = the smallest value in the 1-2-5 series that is ≥ 1.5 × the maximum
   pre-clipping gradient norm logged over all iterations of E1 seeds 43 and 44 (DL-03 telemetry;
   seed 42 logged none, so AM-7's "otherwise" branch stands), computed by scripts/am7_clip_value.py
   from the archived telemetry and recorded here before the first non-default candidate launches:
   maximum logged norm 37.523643493652344 (seed 44, iteration 28110); 1.5× = 56.2854652404785160;
   max_norm = 100 (reports/derived/am7_clip_value.json, sha256
   38267e82f562c6ed640b76e5bf7c770403923fde35e32947477661af7bb4e7ed). Applied identically to the full
   trainable set of every rerun FP32 stage, the arms and the controls. [AM-19 item 7(e): the rerun selections use this value as the recipe's clipping value.]

6. Relation to AM-17 item 9. Item 9's shortfall selection (fewer than five λ candidates finished at
   the TEST freeze) is unchanged and distinct: it concerns runs not finished at the freeze and is
   executed at the freeze; this item concerns diverged runs and is executed when the non-diverged
   candidates finish. Both can apply to one sweep; each excluded candidate is disclosed under the
   item that excluded it. [Amended by AM-19 item 2(g): "is unchanged" reads "is replaced by AM-19 item 2, for λ and α", and the references to the freeze read as the sweep's decision date.]

7. Rationale. A divergence at a non-default weight under the shared unclipped recipe is evidence
   against that weight; the default candidates, launched first (AM-17 item 9), remain the alarm for
   the recipe itself. Without this item one diverged non-default candidate would force E1 (three
   seeds), E2 and E3 to be retrained with clipping, and the clipping value would be chosen after
   the divergence.

8. Disclosure. Chapter 4 lists every diverged run (value, rule, iteration, diagnostics), states
   that each affected selection ran among the finished candidates, and states the pre-committed
   clipping value and whether it was applied.

Code: lane L-KD-HARDEN — Phase A: `run_abort` diagnostics (`cause`, `input_finite`,
`teacher_finite`, `params_finite`); Phase B: src/training/sweep_select.py, scripts/select_lambda.py,
scripts/select_alpha.py, configs/sweep_rules.json, configs/distill.py, scripts/smoke_select_sweeps.py.
Local: scripts/am7_clip_value.py (reads the E1 seed-43/44 telemetry; no pod).

## AM-18 — Teacher diagnostics, descriptive teacher arms, pre-set defect rules and dataset duplicates (extends AM-1, AM-7a item 3, AM-8a, AM-13, AM-17 items 1, 9 and 11, and AM-17b items 2–4; for KD targets only, conditionally supersedes contract M4's non-adoption of multi-draw averaging)

Dated 2026-10-01. Status: DRAFT (group-decided 2026-10-01, ballot 1C 2A 3B 4A 5A 6A; adviser
approval requested).
[Erratum E-52, 2026-10-07: the approval request was not sent (AM-20, DL-82). The adviser's in-person approval of 2026-10-05 is recorded as information only (DL-83).]
- Fixed text. From its commit the text is changed only by a new amendment, which lists the item 1
  outputs known when it is written. A reading this text leaves open is settled the same way (for
  a statistic, by the first output of record). A dated bracket note only points to a later record
  or records an outcome, such as the adviser's reply.
- In force from the commit: the execution rules and items 1, 5, 6, 7, 8 and 9, which launch no
  training run. No arm of items 2 and 3 launches before the adviser approves this amendment. [AM-20 items 3 and 4, 2026-10-07: only a written reply as this header defines it opens an arm; the in-person approval of 2026-10-05 (DL-83) opens none.]
- Approval means an explicit written reply from the adviser that approves this amendment, either
  naming AM-18 or answering the request email, whose subject names AM-18; it is recorded verbatim
  with its date in the decision log before the action it gates. An acknowledgement ("noted") is not
  approval. The request is sent when this amendment is committed, names item 6(a)'s correction
  separately, and is entered in the decision log with its date; each reply is entered on the day
  it is received. A reply that approves AM-18 without excepting an item approves every item; one
  that excepts an item approves the rest. A requested change, or an exception to an item already
  in force other than declining item 6(a)'s correction, needs a new amendment. [Note 2026-10-07 — AM-20 item 1: the request was not sent (DL-82, erratum E-52).]
- A rejection cancels the arms not yet launched (R1, R2, E3-avg, W, K8), item 4's additions and,
  if it is in the decision log before item 6(a)'s state is entered, the correction (the
  registered single-draw targets then stand). After that entry the state is final. The SegNeXt-L
  arm stays as AM-17 item 11 registers it. The execution rules and items 1, 6(b), 7(a), 8 and 9
  stay in force; no statistic of item 1 is withdrawn and no existing run is reclassified.
- Naming. Arm teachers are B-avg, R1 and R2; SegNeXt-L is "L" and is always named separately.
  "R3" means the contract's readiness rule 3 (AM-13); the readiness rules are written "readiness
  rule 1" to "4". The R3 evaluation procedure is that of AM-17 item 1(b): the repository evaluator
  on CPU in the pinned teacher image, batch 1, canvas protocol, the VAL manifest of record, NMF
  stream M4-V seeded 42. A session is one sequence of processes on one host at one commit.

State at amendment (as of the commit):
- AM-7a, the 2026-09-30 correction of AM-17 item 10(c), the 2026-09-28 replacement of AM-17
  items 11(a) and 11(b) and the decision-log row with the adviser's approval of AM-17 are committed
  before or with this amendment.
- E1 seeds 42, 43 and 44 (VAL only) and the SegNeXt-B teacher of record (AM-17 item 1(a)) exist.
- Of the record run's interval checkpoints, only iteration 24,000 was retained (local copies and
  SHA256SUMS of run teacher_official_20260925T122252Z; the pod was terminated on 2026-09-26).
  Item 1(e) is therefore not executable and is reported as such; B-avg, E3-avg and E7-avg do not
  exist.
- On 1–2 October 2026, during a read-only file inventory, automated agents read the saved issue #11
  list (plantseg_exact_duplicates.csv, sha256 1354add9…) and printed its header, one row naming a
  TEST image, three TRAIN/VAL rows and line counts. They also listed the member names of the dataset
  archive in memory, filtering TEST names before printing, and scanned its raw bytes. No TEST image
  or mask was decoded, no model was evaluated, and nothing in this amendment or in any run was chosen
  from these reads (decision-log deviation row DL-58).
- No E2, E3, A, F, G, SegNeXt-L, extra-teacher or other KD run has started. No KD result exists.
- No statistic of item 1 has been computed. The per-class VAL table of AM-17 item 1(f) and the
  AM-17b item 2 re-scores are registered separately and may already exist. TEST has not been
  evaluated.
- Already known, so nothing below is blind to it:
  - the teacher of record's ten interval VAL scores (item 9(d)), its per-class VAL IoU (the R3
    summary) and its full-VAL margin over E1 seed 42 (2.26 pp; about 1.95 pp GT-present);
  - E1's three VAL scores and their seed SD (s = 1.10 pp);
  - B61's measurements on the ADE20K checkpoint: between NMF draws the predicted class changed on
    26.0% of valid pixels on one VAL image (30.1% on the 64×64 grid; 23.9% over all 190 draw
    pairs), and on 26.9%, 0.003%, 7.8% and 3.2% on four rule-selected VAL images; an 8-draw
    average still differed from a 64-draw reference on 6.1% of pixels (14.1% for one draw);
  - issue #11's counts (item 8(a));
  - the outputs of the local data session, each with its decision-log entry: the upstream-protocol
    VAL scores of the teacher of record (AM-17 item 1(e); 0.36319661140441895) and of E1 seed 42
    (AM-16 item 4; 0.35182613134384155) (DL-08, DL-27);
    the AM-17 item 8 strata files reports/strata/train_strata_v1.json and .csv (sha256 ab0df4e3… and
    c793c11f…; DL-63); the AM-17b item 2(c) CPU re-scores (teacher of record
    0.38576993346214294; E1 seed 42 0.36307525634765625), with the item 2(a) gap estimates
    (union-present 0.022694691891384178; GT-present 0.0195375159424252) and their BCa 95% CIs and
    the item 2(b) per-image summary, in reports/derived/gap_val_20261003T014324Z.json (sha256
    3597a82f…; DL-64); and the AM-17 item 1(f) per-class table,
    reports/derived/perclass_gap_val_20261003T014403Z.json and .csv (sha256 4a8fa2b4… and
    0ba3aa7d…; DL-64); and the AM-10 list of record and the AM-16 item 5 lists,
    configs/calibration/ptq_calibration_seed{42,43,44,45}.json (DL-10).
  Every arm and the item 1(e) window were chosen with the teacher's VAL curve known, so every arm
  is descriptive.
- The only rules that can change a run of record are item 6's two pre-set rules. Item 6(a) fixes
  its statistic, thresholds and consequence here. Item 6(b) fixes its statistic, threshold and a
  halt; what follows the halt is not pre-registered.
No test is added to the Holm family. No test, threshold, family member, grid, seed or teacher of
record changes.

Execution rules for every statistic and gate below:
- Development. The scripts are developed on synthetic inputs, or on real TRAIN and VAL images
  with the stub teacher only. A script's execution of record, for each teacher or input set, is
  its first execution that loads those real teacher weights or, for a script that loads no model,
  the real split files or score artifacts. The script's commit is entered in the decision log
  before its first execution of record and is recorded in every output; later executions of
  record use the same commit, or the repeat's commit after case (ii) below. Executions use the
  pinned teacher image on CPU.
- One output. The first complete output of an execution of record is the output of record. No
  statistic is recomputed with another sample, seed, K or definition. A control re-score (item 5;
  the seed-42 stream of item 1(a)'s VAL part) is a reproduction check, not a second output.
- Repeats (this extends AM-8a to these scripts). An execution is repeated only:
  (i) after a documented infrastructure fault (AM-8a), or after any other documented stop that
      left no complete output, with identical inputs and the same script commit; or
  (ii) after a script defect: a departure of the script from a definition written in this
      amendment, shown by a diff. A wording with two readings is not a defect. The defect report
      lists every execution made with the defective script, and all of them are repeated. The
      report, the diff and the new commit are entered in the decision log before the repeats.
      Each repeat is then the output of record, and both outputs are reported.
  Where an output and its case (ii) repeat select different outcomes, the outcome is fixed here
  and not chosen: item 6(a) takes the branch of the larger F, item 6(b) takes the halt, and item 5
  takes the no-go. A repeat changes an outcome only before it is acted on: once the first KD run
  has launched, the entered item 6 branches stand, and once E3-X has launched, its item 5 outcome
  stands; the repeat is still made and both outputs are reported. A STOP below is handled as case
  (i), or as case (ii) if a script defect caused it; if it recurs, the statistic is reported as
  not produced.
- Gate. Outputs are hashed and entered in the decision log. The item 1(a) output that holds F and
  the item 1(d) output, with the item 6 branches they select, are entered before the first KD run
  (the first real-mode training run of any distillation stage; smokes and the invariance harness
  are not runs). The first KD run does not launch before those entries exist. If F or
  margin_dedup cannot be produced, no KD run launches and the adviser is informed. [AM-19 item 2(h): the first KD run also waits for the sweep selection code of K2.]
- Comparison. F is compared in integers: with N the pooled flip count and D = 28 · Σ_i |V_i|
  (item 1(a)), F < 0.03 means 100·N < 3·D, and F ≥ 0.10 means 10·N ≥ D. Every other threshold is
  compared on the float64 values written to the outputs, without rounding. margin_dedup is also
  computed as an exact rational and in the evaluator's float32 arithmetic; if any of the three
  values is ≤ 0, item 6(b)'s halt applies.

1. Teacher diagnostics R0. Descriptive and training-free. F and margin_dedup enter item 6; the ECE
   method of item 1(b) and B-avg (item 1(e)) enter item 5; nothing else enters a rule.
   (a) D1 — NMF-draw sensitivity of the distillation targets. Item 6(a) fixes when it may run.
       - Sample: random.Random(1801).sample(sorted TRAIN ids, 256), with the TRAIN ids derived as
         for the AM-10 lists (split-list sha256 equal to that of the AM-17 item 8 strata file,
         which exists first).
       - Crop i (i = 0 to 255, in sample order): one pass through the KD training pipeline (M2/M3)
         with np.random.RandomState(1801 + i), then the trainer's normalisation.
       - Forwards: the teacher of record through the KD teacher adapter, batch 1. The backbone
         runs once per crop and the decode head K = 8 times on that backbone output. One private
         NMF stream seeded 42 (the M4-KD construction) advances once per head forward, crops in
         sample order (2,048 draws).
       - Statistics, on the 64×64 logit grid over the cells of the trainer's all-valid min-pooled
         mask (contract B3; losses.downsample_validity; the rule AM-17 item 10(c) records after
         its 2026-09-30 correction). V_i is that set for crop i; a crop with no valid cell adds
         nothing.
         - F (the only statistic item 6(a) uses): the pairwise argmax flip rate over the 28 draw
           pairs, pooled over cells and crops. F = N / D, with
           N = Σ_i Σ_{a<b} |{p ∈ V_i : argmax z_a(p) ≠ argmax z_b(p)}| and D = 28 · Σ_i |V_i|.
           An image-level percentile bootstrap 95% CI (B = 10,000; numpy default_rng(1801)) is
           reported with it; the point estimate alone selects the branch.
         - F_lesion (secondary): F restricted to the cells whose mean probability (T = 1, eight
           draws) peaks at a disease class; reported as undefined if there is no such cell.
         - F_halves (secondary): the argmax flip rate between the mean-probability predictions
           (T = 1) of draws 1–4 and of draws 5–8, which shows how far averaging removes the flips.
         - KL_logit: the mean over draws and valid cells, pooled over crops, of KL(p_k ‖ p̄) in
           nats, with no T² factor, where p_k = softmax(z_k/4) and p̄ is the mean of the eight p_k
           (the K8 target, not the softmax of the mean logits).
         - KL_cwd: the same for the channel-wise spatial distributions of the logit map (per
           channel, softmax over the valid cells at T = 4, as the CWD logit-map term computes
           them), averaged over draws and channels.
       - Output: reports/derived/teacher_d1_<UTC>.json, with the sample list's sha256, the
         checkpoint and configuration sha256, the script commit and every statistic.
       - VAL part (descriptive; a separate output that gates nothing): VAL in the R3 manifest
         order, batch 1, the backbone once per image and the head once on each of eight streams
         seeded 42 to 49 (each stream advances one draw per image, as M4-V). Reported per stream:
         the dataset-level all-class mIoU and the item 1(b) ECE, with their mean, sample SD and
         range; and the mIoU of the mean-probability prediction (softmax at T = 1 on the canvas,
         averaged over the eight draws). The seed-42 mIoU must reproduce the R3 value of record
         within 1e-5 (the L-AM17B-GAP tolerance); otherwise the VAL part stops and is reported as
         not reproduced, which blocks no other item. Whatever the spread shows, the seed-42
         single-draw scores remain the scores of record for every rule.
   (b) D2 — confidence and calibration of the teacher of record.
       - On the 256 D1 crops (first draw; 64×64 grid; valid cells): mean max-probability and mean
         entropy (nats) at T = 1 and T = 4, and the share of valid cells with max-probability
         > 0.99 at T = 1.
       - On VAL (846 images; the R3 evaluation procedure): the same three quantities over valid
         canvas pixels, and the ECE. This pass must reproduce the R3 value of record within 1e-5;
         otherwise it stops and is run on another host.
       - VAL ECE: pixel-level, top-1, T = 1, on the 512×512 canvas. A pixel's confidence is the
         largest softmax probability of the bilinearly resized logits whose argmax is the scored
         prediction. All n valid (non-255) VAL pixels are pooled into M = 15 equal-width bins
         ((m−1)/15, m/15] (Guo et al., 2017); ECE = Σ_m (n_m / n)·|acc_m − conf_m|. The ECE over
         pixels with disease ground truth is reported alongside; item 5 uses the all-pixel ECE.
       - Teacher TRAIN mIoU: all 5,367 TRAIN images under the R3 evaluation procedure, with the
         sorted TRAIN list in place of the VAL manifest, through a diagnostic entry point
         (all-class, union-present; per class for item 1(c)). The evaluator's split gate is
         unchanged.
   (c) D3 — per-class TRAIN and VAL IoU of the teacher of record by the AM-17 item 8 strata (the VAL
       part is AM-17 item 1(f)).
   (d) D4 — duplicate-free VAL.
       - SHA-256 (and SHA-1, the issue's hash) of the file bytes of all 5,367 TRAIN and 846 VAL
         images. The script refuses any path containing "test". Both hash lists are kept in the
         run's evidence folder and their sha256 is recorded.
       - A VAL image is a duplicate when its SHA-256 equals that of any TRAIN image. Recorded: the
         duplicate VAL images and groups, and for each group whether the decoded annotation masks
         are identical. Issue #11 reports 32 "train ↔ val" groups and 15 groups it labels "3-way
         and more"; a different count is reported, not a STOP. Only byte-identical files are
         detected; re-encoded or resized copies are not, which is disclosed.
       - From the per-image per-class confusion contributions of the AM-17b item 2(c) CPU
         re-scores (both models on CPU; on the full VAL this pairing gives about 2.27 pp):
         dataset-level VAL all-class mIoU (union-present, the R3 rule) and GT-present mIoU of the
         teacher of record and of E1 seed 42 on VAL without the duplicate images, with class
         eligibility recomputed on that subset.
       - margin_dedup = teacher − E1 seed 42 (union-present, all-class) on that subset.
       - Recorded with the duplicate list's sha256.
   (e) D5 — B-avg, a post-hoc averaged teacher from existing checkpoints.
       - Weights: every floating-point entry of state_dict is the uniform average, computed in
         float64, of that entry in the checkpoints at iterations 16,000, 20,000, 24,000, 28,000,
         32,000, 36,000 and 40,000 of run teacher_official_20260925T122252Z; other entries come
         from the 24,000 checkpoint. Each checkpoint is verified against the run's SHA256SUMS
         first.
       - BatchNorm: the backbone's running statistics are reset and re-estimated as
         torch.optim.swa_utils.update_bn does (cumulative average; training mode, so stochastic
         depth is active as in training), running only the backbone, over one pass of all 5,367
         TRAIN images in sorted order: batch 16 (336 batches), image i through the training
         pipeline (M2/M3) with np.random.RandomState(1801 + i) and the teacher's input
         normalisation, torch seed 1801, no labels, no gradients, CPU.
       - The result is saved as a checkpoint with its sha256 and scored on VAL by the R3
         evaluation procedure, with the item 1(b) VAL ECE, in a session that follows item 5.
       - If any of the seven checkpoints is missing or fails its hash, D5 is not run and is
         reported as not executable.
       - The window is fixed here and never changes. It was chosen with the ten interval scores
         known.

2. Fine-tuned arm teachers R1 and R2. Descriptive. One fine-tune each, on one A40 at batch 16
   (never reduced); launched only after the adviser approves this amendment and the arm's code is
   merged and pinned; never on the critical path.
   - Each arm has a new configuration file. Its sha256 and its differences from the configuration
     of record are entered in the decision log before launch.
   - Each arm launches through an arm launcher that applies the frozen launcher's gates to that
     registered difference (the frozen launcher refuses a fourth hook and any other train pipeline).
     None of the nine frozen teacher-runtime files changes.
   - Readiness rules 1 (integrity, no resume), 2 (TRAIN/VAL only) and 4 apply as for the teacher of
     record. Item 5 takes the place of readiness rule 3.
   - A fine-tune whose logged training loss or VAL score becomes non-finite is recorded as
     diverged, reported and not rerun. An infrastructure fault follows AM-8a.
   (a) R1 — "B-EMA". The configuration of record (contract B1; M2, M3, M4, M5 40,000 iterations,
       M11, M12, M13; ADE20K initialisation sha256 647a0cda…; seed 42; deterministic) with exactly
       two changes:
       - MSCAN-B drop_path_rate 0.2: the SegNeXt author's recommendation for B (MMSeg PR #2247);
         the record inherits 0.1.
       - mmengine 0.10.7 EMAHook: ExponentialMovingAverage, momentum 0.0002 (average ← 0.9998 ×
         average + 0.0002 × current weights; a 5,000-iteration window), update_buffers True,
         interval 1, begin_iter 0, strict_load False.
       The first update copies the model and there is no bias correction: at iteration t the
       average still holds 0.9998^(t−1) of the first-iteration weights (0.449 at 4,000; 0.041 at
       16,000; 0.008 at 24,000). Every interval VAL scores the EMA weights and BatchNorm statistics,
       and M12 selects among those ten scores. Each saved checkpoint's state_dict holds the EMA
       weights; KD and every evaluation load state_dict. The raw weights saved under ema_state_dict
       are never used.
   (b) R2 — "B-EMA + rare classes". R1 plus two changes to the teacher's TRAIN data, fixed here. A
       rare class has n_c < 20, where n_c is the strata file's TRAIN image count of disease class c
       (AM-17 item 8). Every PlantSeg image holds one disease class (EVALUATION_CONTRACT §0).
       (i) Repeat-factor sampling (Gupta et al., 2019) with t = 20/5,367. An image of class c
           appears m_c times per pass: m_c = ⌈√(20 / n_c)⌉ for a rare class and 1 otherwise, that
           is 5, 4, 3, 3 for n_c = 1, 2, 3, 4 and 2 for n_c = 5 to 19. Background is not a class
           here, and an image whose mask holds no disease pixel appears once. This is mmengine
           ClassBalancedDataset with oversample_thr = t; the launcher asserts that its repeat
           counts equal this table. Each pass is a random permutation of the repeated list. The
           40,000-iteration budget is unchanged.
       (ii) Rare-class copy-paste between images of the same class, applied to the EXIF-corrected
           raw image and mask before M2/M3. It keeps one disease class per image.
           - When the target T's disease class c is rare: with probability 0.5, one source S other
             than T is drawn uniformly from the TRAIN images of class c. If class c has no other
             TRAIN image, nothing is pasted.
           - Patch: every pixel of S labelled c, with its image content. It is resized by the ratio
             of T's to S's long side times u ~ U[0.75, 1.25] (bilinear image, nearest mask; sizes
             rounded to the nearest pixel, at least 1). If its bounding box then exceeds T in
             either dimension, it is scaled down, aspect ratio kept, by the largest factor at
             which it fits.
           - Placement: the bounding box is placed uniformly at random inside T and accepted when
             at most 5% of the patch's pixels fall on disease pixels of T. Up to 10 placements are
             tried; otherwise nothing is pasted.
           - Pasted pixels overwrite image and label; there is no blending. All draws come from the
             sample's own RandomState, before the M2/M3 draws, in this order: the paste decision,
             the source, u, the placements.
           The table of n_c and m_c and the per-class source lists are written by the arm's
           builder from the strata file and the TRAIN masks, and their sha256 is entered in the
           decision log before R2 launches. A count that disagrees with the strata file is a STOP;
           R2 does not launch while it stands.
       The student's pipeline, every KD-time input, VAL and TEST are unchanged. If R1's fine-tune
       is recorded as diverged, R2, which shares its recipe, is not launched.
   (c) Scoring. Each arm teacher (B-avg, R1, R2) is scored on VAL by the R3 evaluation procedure,
       R1 and R2 at their M12-selected checkpoint: VAL_X, with the item 1(b) VAL ECE (ECE_X), the
       item 1(b) TRAIN-crop profile and the item 1(a) TRAIN statistics (descriptive; item 6(a)
       uses the teacher of record's F only). An arm teacher that is complete and hashed at the
       freeze is scored once at the TEST evaluation: clean, canvas protocol, descriptive. [AM-19 item 1(c): the freeze is that of the schedule in force; "complete and hashed" reads as AM-19's "Complete" (Definitions).]

3. KD arms. Descriptive; seed 42; launched after E3 seed 42's λ and α are selected. λ and α are
   inherited and disclosed, as in AM-17 item 11(c). Every KD arm of this item and of AM-17 item 11
   builds its targets as the runs of record do (one NMF draw per step, or the K = 8 average under
   item 6(a)'s correction), so an arm differs from E3 only in what its definition names. Each KD
   run's run_meta records its target construction (K and the number of views).
   (a) For each arm teacher X ∈ {B-avg, R1, R2} that passes the item 5 go rule:
       - E3-X = E3's recipe of record (Logit-KD + both channel-wise terms, 80,000 iterations,
         seed 42; the same projection against Stage 3 at 320 channels; the same grids, ramp,
         validity handling, loader policy, hardware rule and best-VAL selection) with X in place of
         the teacher of record. X is the checkpoint item 2(c) scored.
       - E7-X = PTQ of E3-X with the AM-10 calibration list of record (calibration pass only).
       - No E2-X, no E4/E5/E6-X, no seeds 43/44, no robustness or efficiency scoring. The runs are
         written E3-avg, E3-R1 and E3-R2 (E7-avg, E7-R1, E7-R2).
   (b) W — flip-averaged targets on the teacher of record. E3-flip = E3's recipe of record in which,
       at every step:
       - the teacher runs on the crop and then on its horizontal flip, and the second set of logits
         is flipped back (for this arm only, a departure from contract B2's single teacher input);
       - the Logit-KD and CWD logit-map targets are the mean of the two views' distributions:
         probabilities are averaged, each term in its own softmax at T = 4, never logits;
       - the CWD feature-map term uses the unflipped view's Stage 3;
       - the M4-KD stream advances once per head forward;
       - the student sees only the original crop.
       E7-flip = PTQ of E3-flip, as in (a). The flipped view carries a second NMF draw, so
       E3-flip − E3 reads as flip plus a second draw; where K8 runs, it is also read against E3-K8.
       Under item 6(a)'s correction each view's distribution is its own K = 8 average, the
       unflipped view's eight draws first.
   (c) K8 — K-draw averaged targets on the teacher of record. It is an arm under item 6(a)'s middle
       branch, and under its upper branch when the correction is unavailable. E3-K8 = E3's recipe
       of record with the decode head run K = 8 times per step on the one backbone output (M4-KD
       stream advancing once per head forward). The Logit-KD and CWD logit-map targets are the mean
       of the eight distributions (probabilities, as in (b)); the feature-map term is unchanged.
       E7-K8 as in (a).
   (d) Reporting, as in AM-17 item 11(d) and AM-17b item 1(e), for X ∈ {avg, R1, R2, flip, K8}:
       - VAL and TEST clean dataset-level mIoU (all-class, GT-present, disease-only);
       - the dataset-level all-class differences E3-X − E3 and E7-X − E7, each read next to the
         AM-16 item 2 seed-noise scale (√2·s for a two-run contrast); a difference inside that
         scale is reported as not distinguishable from seed noise;
       - per-image mean ΔmIoU with BCa 95% CIs for the same contrasts;
       - each arm teacher's VAL_X and ECE_X alongside.
       No test; not in the Holm family; never a parent of a run of record. E6 and E7 of record are
       built only from E3 (AM-15; AM-17 item 11(e)).
   (e) Divergence: the KD runs of this item and of AM-17 item 11 follow AM-7a item 3's arm rule
       (DL-04: stop, record, no rerun, no clipping rule). [AM-19 item 2(g): where the α sweep is cut, its committed decision record stands in for the α selection. Item 7(d): "no rerun" in item 3(e) applies within one recipe; an arm run of a superseded recipe is reported as superseded, and its rerun is a cuttable run in its place in the cut order.]

4. SegNeXt-L (AM-17 item 11) keeps its configuration, go rule 11(b), arm 11(c), reporting and the
   DL-32 gate exactly as item 11 stands when this amendment is committed. Any later change to
   item 11 is a new amendment that lists the item 1 outputs then known. This amendment places L in
   the run and cut orders (item 7) and applies items 3 (target construction) and 3(e)
   (divergence) to its KD arm.

5. Go rule for the arm teachers (B-avg, R1, R2; L keeps 11(b)). E3-X and E7-X run if either:
   - VAL_X > 0.38576993346214294; or
   - VAL_X ≥ 0.37576993346214294 and ECE_X < ECE_B.
   Otherwise X is reported as a teacher-only result and no KD runs with it.
   - The session that scores X runs on the host that produced item 1(b)'s VAL output (another host
     only after a documented fault of that host). The teacher of record is re-scored first, at the
     same commit. It must reproduce 0.38576993346214294 within 1e-5; otherwise the session is void
     (a STOP under the execution rules), and if that recurs X is reported as not evaluable and no
     KD runs with it. ECE_B is the teacher of record's VAL ECE in that session; item 1(b)'s value
     is reported beside it.
   - Each outcome is entered in the decision log, with the values and the artifacts' sha256, before
     E3-X launches.
   - The second condition admits a teacher that is a better source without being a better model
     (Kim et al., 2025; Wang et al., 2022), which a strict accuracy gate would never admit. The
     1 pp allowance is a convention at the scale of E1's measured seed SD (s = 1.10 pp, n = 3); no
     teacher seed SD exists (AM-1).

6. Pre-set defect rules: one correction and one halt. Fixed before the statistics exist. Under
   item 6(a), DL-30 stands and the teacher of record's weights never change.
   (a) D1 rule, on F only (item 1(a)):
       - F < 0.03: no change, and no K8 arm.
       - 0.03 ≤ F < 0.10: no run of record changes; K8 runs as a descriptive arm (item 3(c)).
       - F ≥ 0.10: recorded as a defect of the single-draw targets. If the correction is available
         (next point), then in every KD run — the λ and α sweep candidates, E2 and E3 at every
         seed, the 160,000-iteration E2 and E3 controls, arms A, F and G, E6-KD if triggered, the
         SegNeXt-L arm and the item 3 arms — the Logit-KD and CWD logit-map targets are the K = 8
         draw average of item 3(c), computed on that run's own teacher. The feature-map term is
         unchanged. The head runs eight times per step and per view in every stage (F included),
         so the NMF stream advances identically across stages. E5 and E6 have no KD targets; E6
         and E7 inherit the correction only through E3. In the corrected state K8 is not a
         separate arm.
       - Availability is settled before F exists. The correction is available if and only if a
         reply that approves it, dated no later than the seventh day after the request was sent
         (Asia/Manila), is in the decision log when the state is entered; a reply that approves
         AM-18 without excepting item 6(a) approves it. Until a reply that approves or declines
         the correction is in the decision log, or that seventh day has ended, nothing is
         executed that draws more than one NMF sample per input on real teacher weights: no part
         of item 1(a) on any teacher, and no smoke of the K8 or flip targets. The state
         (available, declined or no approval) is entered in the decision log before any such
         execution and is final. A later reply can still approve the arms. [Amended 2026-10-07 — AM-20 item 2: no request was sent, so no window exists; the state is "no approval", entered by AM-20's commit (DL-84); the correction is unavailable for every run.]
       - If the correction is unavailable and F ≥ 0.10, the registered single-draw targets stand
         for every run and F is disclosed as a limitation. K8 is then an arm as in the middle
         branch; like every arm, it launches only if this amendment is approved.
       - If the correction is available and F ≥ 0.10, it applies from the first KD run and is not
         withdrawn, for cost or for any other reason. Before the first KD run it needs the
         target-averaging code merged, pinned and smoke-tested, with its measured slowdown
         recorded, and the decision-log entry with the contract notes (B1 M4, B2, B3); the first
         KD run waits for both. An overrun is handled by item 7(b) and AM-17 item 9.
       - This is the multi-draw averaging that contract M4 and B61 §5 did not adopt for KD targets.
         It is adopted here, for KD targets only, in the W and K8 arms and under this correction,
         because M4 was locked on measurements of the ADE20K checkpoint, before the fine-tuned
         teacher existed. M4-T, M4-V and every evaluation score are unchanged.
       - F is measured on the teacher of record only; B-avg, R1, R2 and L inherit the branch. [AM-19 item 2(a): the decision dates do not move for the window or the correction; item 2 handles the shortfall. Item 7(c): if AM-7's full consequence fires, the item 1 and item 6 entries stand, labelled as computed on the superseded recipe, and are not recomputed.]
   (b) D4 rule on margin_dedup (item 1(d)):
       - margin_dedup > 0: recorded, no change.
       - margin_dedup ≤ 0: the R3 floor is not met on duplicate-free VAL. No KD run launches and
         the adviser is informed, as contract B1's R3-failure rule requires (STOP and escalate; no
         retraining, search, band relaxation or TEST). R3 (AM-13; AM-17 item 1(a)) is then restated
         on duplicate-free VAL by its own amendment, approved by the adviser before any KD run. [Reading settled 2026-10-07 — AM-20 item 4: that approval is a written reply that names the amendment.]
         Only this halt is pre-registered: what that amendment decides is not fixed here. It would
         be written with margin_dedup known, it says so, and it uses no KD or TEST result.
   (c) Neither rule is evaluated on any KD result. Item 6(a) never replaces the teacher of record
       (DL-30). No other statistic of item 1 triggers or vetoes a branch.

7. Order, launch and cut order.
   (a) Run order:
       - item 1 first (F and margin_dedup before the first KD run);
       - R1 and L in parallel on separate cards, once their gates are met;
       - R2 once R1's fine-tune has completed its 40,000 iterations without divergence, whatever
         R1's scores;
       - the item 3 KD runs after E3 seed 42's selections and, when cards are scarce, in the
         reverse of the cut order of (b).
       R1 launches only when R2's code, configuration and table are pinned too. The code of all
       item 3 arms is pinned in one commit before E3 seed 42's α selection exists; if it is not,
       all of them are recorded as cut at that point, with the reason and the results known.
       An arm whose gates are met launches when a card is free that no run of record is waiting
       for; it is not stopped for one later. A launched arm run ends only by completion, divergence
       (item 2 or item 3(e)), a documented fault (AM-8a) or the freeze. An arm that is not launched
       is recorded as cut, with the reason and the arm results known at that time. [AM-19 item 1(e) extends this card rule to every cuttable run and sets the order in which waiting runs, R1, R2 and L included, take a free card; item 3(a) governs a stop that no rule names and a trainer abort that is not a divergence; item 3(b)'s arithmetic cut is an arm's "not launched" record.]
   (b) Cut order for runs not complete and hashed at the freeze (2026-12-18), first to last:
       1. R2 (teacher, E3-R2, E7-R2);
       2. W;
       3. K8;
       4. R1 (teacher, E3-R1, E7-R1);
       5. E3-avg and E7-avg;
       6. then AM-17b item 3's order (SegNeXt-L arm, G, F, A, AM-16's order, E5/E6 seeds 43/44,
          E3 seeds 43/44).
       An arm is cut from its first incomplete run onward; a finished arm teacher is still reported
       as a teacher-only result. Item 1 is never cut. Per AM-17b item 4, every arm of this
       amendment is cut before every arm listed there. Each cut is recorded in the decision log
       before TEST (AM-17 item 9). [AM-19 item 1(c): "the freeze (2026-12-18)" means the original freeze date of the schedule in force, and "complete and hashed" reads as AM-19's "Complete" (Definitions). Item 2(g): a non-default α candidate cut at its decision date is the one exception to this order. Item 3(c): each cut is entered in the decision log on the day it is made. Item 7(b): rerun E1 runs at seeds 43/44, if any, follow E3 seeds 43/44.]
   (c) Cost (INFERRED; each run's measured GPU-hours are reported):
       - item 1 runs locally on CPU, roughly 12 to 18 hours in all, from the lane specification's
         estimate of about one hour for a teacher VAL pass;
       - two 40,000-iteration teacher fine-tunes, each at the record run's cost;
       - up to four 80,000-iteration KD arms (E3-R1, E3-R2, E3-flip, E3-K8; E3-avg does not exist)
         at 29–33 h each (AM-17b item 1(f)), before the extra teacher forwards of W and K8, which
         are measured at their smoke.

8. Dataset duplicates: record and disclosure.
   (a) Record: issue tqwei05/PlantSeg #11 reports, by SHA-1 over the image files of the Zenodo
       10.5281/zenodo.17719108 release used here (5,367/846/1,561), "265 duplicate groups (277
       redundant files)", about 3.6% of 7,774, in these rows (the labels are the issue's):
       - train ↔ train 124;
       - test ↔ train 70;
       - train ↔ val 32;
       - test ↔ test 13;
       - test ↔ val 11;
       - 3-way and more 15.
       Its attached list (plantseg_exact_duplicates.csv) is saved with its retrieval date and
       sha256 and is not opened again before the TEST evaluation session (State at amendment);
       nothing on TRAIN or VAL is chosen from it. The repository's dataset report checks file-stem
       duplicates only (none found). R0 reads no TEST file: until the TEST evaluation the TEST side
       is known only from the issue's counts and the reads recorded under State at amendment.
   (b) VAL: items 1(d) and 6(b). Wherever a VAL score is reported from an evaluator artifact with
       per-image contributions, its duplicate-free VAL value is reported next to it. Apart from
       item 6(b), no selection, trigger or go rule is evaluated on duplicate-free VAL: every
       registered selection rule is written for the full 846 images, and E1's three seeds were
       already selected on them.
   (c) TEST:
       - The official TEST evaluation, every test of the Holm family and the non-inferiority check
         stay on the full 1,561-image split.
       - No step of this amendment reads TEST before the single TEST evaluation session. In that
         session, before any model is scored, the TEST image files are hashed (SHA-256 of the file
         bytes; no annotation is read) by the script frozen in the TEST manifest.
       - Duplicate-free TEST = TEST without every image whose SHA-256 equals a TRAIN or VAL
         image's, keeping only the first image (by sorted id) of any group of identical TEST
         images. The list follows from file bytes alone and from no model output.
       - Reported next to the official results, from the per-image outputs of the single TEST
         evaluation (no model is run on TEST twice), descriptively: the dataset-level mIoU
         (all-class, GT-present, disease-only; class eligibility recomputed on the subset) of every
         model of record and every arm; and, as a sensitivity analysis, the eight family contrasts
         and the E3-vs-E6 check recomputed on the subset (same procedures, unadjusted). They
         replace no official result and decide nothing: if one disagrees with an official result,
         the official result stands and Chapter 4 reports both.
       - The numbers of images removed for each reason are reported next to the issue's counts.
   (d) Chapter 4 states the duplicates, this procedure and its results, and Chapter 5 lists them as
       a dataset limitation. Chapters 1–3 are not rewritten (DL-20).

9. Record corrections. No rule changes; recorded in the docs session that commits this amendment.
   (a) AM-17 item 10(e) stands, and its source is recorded: arXiv 2409.04038v1, "Evaluation on
       PlantSeg", gives SegNeXt "the MIoU of 53.89% and the mAcc of 65.91%" on the 11,400-image
       release. The same preprint's Table 3 lists SegNeXt MSCAN-L at 44.52% mIoU, as do the pinned
       upstream README and Sci. Data Table 3. 53.89% is not a comparator; 44.52% stays the
       descriptive reference of AM-17 item 11(d).
   (b) The teacher runbook's §3 drop_path_rate 0.1 is an inherited default that was never examined.
       The SegNeXt author recommends 0.2 for B (MMSeg PR #2247). The teacher of record keeps 0.1;
       R1 tests 0.2.
   (c) SegNeXt-L memory: the 43.3 GB in AM-17 item 11(a) as first registered is the MMSeg figure for training SegNeXt-L on
       ADE20K (43.32 GB; 160,000 iterations on one A100). The measured peak of this pipeline is
       entered in the decision log when it is first measured (item 11(a)'s preflight, or the launch
       if item 11(a) has none), before any L score is read. No other figure is of record.
   (d) The teacher of record's ten interval VAL scores (4,000 to 40,000) are entered in the
       decision log at full precision from the run's teacher_selection_records.jsonl, with that
       file's sha256.

10. Rationale. The adviser asked for all possible teacher configurations to be checked. A 200-query
    audit (2026-10-01) assessed 49 candidates, and the group adopted the evidence-led subset:
    - weight averaging and stochastic depth (the best-supported teacher change and the architecture
      author's advice);
    - a rare-class data arm (the long tail is the dataset's main difficulty);
    - the registered size arm (L);
    - a target-level wrapper that needs no new teacher.
    The other candidates were dropped or deferred by the group; the lists are in this amendment's
    decision-log row. The vote's condition for a second wave (only if this wave shows that the
    student responds to teacher changes) is not registered as a rule: a later wave needs its own
    amendment before any of its runs (AM-17b item 4), and the choice to write one would be made
    with this amendment's results known, which is disclosed.
    AM-17 item 1(c) fixes the teacher of record. Choosing it by a student result would select on
    the quantity the Holm family tests, and choosing it by a teacher score is the switch DL-30
    rejected, so every teacher here stays an arm.
    Two diagnostics can expose a defect rather than a weak score: NMF-draw noise in the targets, and
    duplicates inflating the VAL margin. Their triggers are fixed now, with item 6(a)'s consequence
    and item 6(b)'s halt, so applying them is pre-registered and not a post-hoc switch. The 3% and
    10% thresholds and K = 8 were set by the group before any measurement on the teacher of record;
    no external source prescribes them. F is computed on the 64×64 grid over all valid cells
    because that is where the KD targets live; F_lesion shows what the background share hides.
    Limits of the arms, stated in advance:
    - R1 changes two things at once, so their effects are not separated.
    - R2 repeats TRAIN images that may have byte-identical VAL copies; its duplicate-free VAL score
      is shown beside its go-rule score (item 8(b)).
    - The paste stays inside a class because every PlantSeg image holds one disease class and the
      classes are host-specific. No paste rate is published for PlantSeg. On a three-class wheat
      set, Wei et al. (2025) report one pasted patch per image as best, a loss below baseline from
      three patches on, and little gain from plain copy-paste without their random-projection
      filter.

11. Disclosure.
    - Chapter 4 lists every arm with its teacher's VAL score (and ECE for the arm teachers), its
      go/no-go outcome, its KD results next to the seed-noise scale, and every cut; it also gives
      R0's statistics, which item 6 branch applied (a correction that applied is listed in the
      deviation table) and the item 8 results.
    - Chapter 5 states the teacher-recipe findings as recommendations for future work.

Code:
- L-TEACHER-DIAG (item 1: the D1–D5 scripts, the ECE reducer, a TRAIN scoring entry point,
  TRAIN/VAL hashing, the duplicate-free reducer and the B-avg builder; the arm role of item 2(c)
  and the control re-score mode of item 5; local CPU executions);
- L-TEACHER-ARMS (item 2: the R1 and R2 configurations, the arm launcher, R2's dataset wrapper,
  paste transform and table builder; the provenance record of teacher-stage evaluation artifacts
  for a teacher built from another configuration, which L-AM17-L carries instead if it is
  implemented first);
- L-KD-WRAP (items 3(b) and 3(c) and item 6(a)'s correction: per-switch target averaging in the KD
  trainer, default off, and under the correction also in the E6-KD step (L-AM3) and the SegNeXt-L
  arm's KD runs; arm stage registration and launch profiles); [Note 2026-10-12 — split as DL-104 records (erratum E-61): the generic target seam, the arm stage registration and the launch profiles are carried by L-TEACHER-ARMS; L-KD-WRAP carries W's flip-averaged targets and the E3-flip/E7-flip registration file; item 3(c) and item 6(a)'s correction are not built (DL-96, DL-84).]
- the TEST-manifest lane (item 8(c); arm scoring and reporting at TEST);
- L-AM17-L for SegNeXt-L.

## AM-19 — Schedule, sweep decision dates, stops and cut records, runs with a cut or diverged parent, divergence at seeds 43/44, seed stability with a missing run, and AM-7's full consequence under a schedule (amends AM-7, AM-7a items 1–4 and 6, AM-8a and AM-17 item 9; extends AM-1, AM-2, AM-7a item 5, AM-8, AM-16 items 1–3 and its cut rule, AM-17 items 4 and 6, AM-17b item 3 and AM-18 items 1, 2(c), 3, 6 and 7)

Dated 2026-10-02. Status: DRAFT (group-recorded; adviser approval requested). [Erratum E-52, 2026-10-07: no approval request was sent (AM-20, DL-82). The adviser's in-person approval of 2026-10-05 is recorded as information only (DL-83).]
- Fixed text. From its commit this text is changed only by a new amendment, which lists the results
  known when it is written. A reading this text leaves open is settled the same way. A dated
  bracket note only points to a later record or records an outcome, such as an adviser's reply.
- In force from the commit, for every event after it. Approval gates nothing here: no item waits
  for it.
- Approval means an explicit written reply from the adviser that approves this amendment, either
  naming AM-19 or answering a request whose subject names AM-19 and which was sent after this
  amendment's commit, recorded verbatim with its date in the decision log.
  An acknowledgement ("noted") is not approval. A reply that approves without excepting an item
  approves every item. An item that a reply excepts stays in force unless the reply says in words
  that it rejects that item. A requested change needs a new amendment.
- A rejection changes a rule only if it is recorded verbatim before the first KD run launches. The
  fallbacks are then:
  - item 1: Schedule R, with its two decision dates;
  - item 2: AM-17 item 9's shortfall rule and AM-7a as written; their conflict with the never-cut
    E3, E6 and E7 at seed 42 (item 2(a)) is settled by a new amendment before the first
    non-default candidate launches;
  - item 3: AM-16's place of record and AM-8a as written;
  - item 4: AM-17 item 9's never-cut wording; its conflict with the cut order is settled by a new
    amendment before the freeze;
  - item 5: AM-7a item 3 for seeds 43 and 44 (AM-7's full consequence);
  - item 6: AM-8 as written: "stable" only if all three conditions hold;
  - item 7: nothing is pre-set, and a new amendment is written before any rerun launches.
  A rejection recorded later is entered verbatim and reported. It changes a rule only through a new
  amendment, which lists the results known when it is written, and it never reopens what was
  already decided: a selection made, a run stopped or cut, a divergence recorded, a verdict
  reported.
- Naming. "Schedule T" and "Schedule R" are the two schedules of item 1. They are unrelated to the
  arm teachers R1 and R2 and to readiness rule R3 (AM-18's naming).

State at amendment:
- Committed before this amendment: AM-7a with its records (the DL-04 scope line and the DL-53
  entry among them), the 2026-09-30 correction of AM-17 item 10(c), the 2026-09-28 replacement of
  AM-17 items 11(a) and 11(b), and AM-18.
- This amendment is committed before the first KD run. As AM-18 defines it, the first KD run is the
  first real-mode training run of any distillation stage; smokes and the invariance harness are
  not runs.
- E1 seeds 42, 43 and 44 (VAL only) and the SegNeXt-B teacher of record exist.
- No E2, E3, A, F, G, SegNeXt-L, arm-teacher or other KD run has started. No E6, E7, KD or TEST
  result exists, and TEST has not been evaluated.
- Already known: everything AM-18's State block lists (the teacher's VAL curve and per-class IoU,
  its margin over E1 seed 42, E1's three VAL scores and their seed SD of 1.10 pp, B61's
  measurements, issue #11's counts). Also known when this amendment is committed: E4 or E5 VAL
  results: none; AM-18 item 1 outputs: none; the local data session's outputs outside AM-7a's
  record, each with its decision-log entry: the upstream-protocol VAL scores of the teacher of
  record (0.36319661140441895) and of E1 seed 42 (0.35182613134384155)
  (DL-08, DL-27); the strata file
  reports/strata/train_strata_v1.json (DL-63); the AM-17b item 2 re-scores and gap
  records, reports/derived/gap_val_20261003T014324Z.json (DL-64); and the AM-17 item
  1(f) table, reports/derived/perclass_gap_val_20261003T014403Z.json and .csv
  (DL-64). No
  item uses any of them.
- On 2026-10-02 the adviser was asked whether the manuscript due 2026-11-17 must contain final TEST
  results. Item 1(b) fixes how her answer selects the schedule. Her answer at the commit: none yet.
- The dates of item 1 were set from run-time estimates on record and from AM-18 item 6(a)'s window,
  not from any score: about 29–33 h for 80,000 KD iterations (AM-17b item 1(f)), and about 5,040
  steps plus 15 converted-model VAL passes for a QAT run (docs/lane_specs/part2.md, lane 6 and the
  order table).
No test is added to the Holm family. No test, threshold, family member, grid, tie rule, seed, recipe
or teacher of record changes. Items 1–4 and 6 fix how registered rules are carried out and reported.
Items 5 and 7 each change a consequence of AM-7. Item 8 names the five gates or conditions that this
amendment narrows.

Definitions used below:
- Dates. A date ends at 24:00 Asia/Manila of that day (16:00:00 UTC). A timestamp meets a date when
  it is earlier than that instant. A run's timestamps are those its trainer writes, in Unix time
  (wall_clock in the run_meta, train, VAL and run_abort rows; wall_clock_end in the run_end
  record). A record's timestamp is the time its commit reaches the remote. [Readings settled 2026-10-07 — AM-19a readings 4, 10 and 21.]
- Launched. A run is launched when its run_meta row with mode "real" exists; that row's wall_clock
  is its launch time. A launch log (a committed file) receives one entry per launch of a sweep
  candidate, with the stage, value, seed and run directory, pushed before the launch. [Reading settled 2026-10-07 — AM-19a reading 6.]
- Complete. A run is complete at a date when its trainer's end-of-run record meets that date: the
  run_end record with its checks passed for a distillation run; for an E1 run, whose trainer
  writes no run_end record, the VAL row of its final iteration, with its log's RESULT line reading
  PASS; the last epoch's record for a QAT run; the selection record (M12) for a teacher fine-tune;
  the output with its agreement check for the ARM latency measurement. Listing a run's sha256
  values in its durable evidence folder is a duty, done within 24 hours of its end. A late or
  missing listing is a deviation and never changes whether a run is complete, cut or in TEST.
  Where AM-17 item 9, AM-17b item 3 or AM-18 say "complete and hashed", this definition applies. [Extended 2026-10-07 — AM-21 item 1: an E5 or E6 run that reaches a non-finite state still writes its last epoch's record.]
- Derived artifacts. The PTQ of a complete parent, and the conversions and the AM-4a item 2
  selection of a complete QAT run, are not runs. They are made from inputs the manifest lists,
  before the TEST unlock (item 4(c)). Those of E6 seed 42 are made before the freeze, because the
  AM-3 trigger needs them.
- Ready. A run is ready when every gate that an amendment, a decision-log entry or a lane
  specification in force places before its launch is met, its code is merged and pinned, and its
  inputs are on the pod. A run that has been cut is not ready and is never launched.
- Card. One GPU that meets the run's registered hardware rule.
- Default and non-default candidates: as AM-7a items 1 and 3 (λ = 1; α = 50 at the selected λ).
- K2: the K-lane that holds the sweep selection code and the launch profiles.

1. Schedule (amends AM-17 item 9: its dates, the force of its E6 and manifest-draft dates, its rule
   for a late never-cut run and its manifest clause).
   (a) Two schedules are fixed here.
       Schedule T:
       - λ decision date (item 2): 2026-10-19;
       - α decision date (item 2): 2026-10-22, or later under item 2(a);
       - E6 seed 42 converted-model VAL score (AM-3): 2026-10-26;
       - TEST-day manifest drafted: 2026-10-30;
       - TEST manifest freeze: 2026-11-03;
       - single TEST evaluation, no later than: 2026-11-08.
       Schedule R:
       - TEST-day manifest drafted: 2026-11-30;
       - λ decision date: 2026-12-07;
       - α decision date: 2026-12-10, or later under item 2(a);
       - E6 seed 42 converted-model VAL score: 2026-12-14;
       - TEST manifest freeze: 2026-12-18;
       - single TEST evaluation, no later than: 2026-12-21.
       Schedule R keeps AM-17 item 9's dates and adds the two decision dates. Schedule T moves the
       dates so that the manuscript due 2026-11-17 can contain final TEST results. The E6 date and
       the manifest-draft date are planning dates: missing one changes nothing by itself.
   (b) Schedule T is in force from this amendment's commit. Schedule R replaces it only if, before
       the first KD run launches, one of two entries is committed to the decision log:
       - a written reply from the adviser, dated 2026-10-02 or later and recorded verbatim, that
         says in words that the manuscript due 2026-11-17 does not need final TEST results; a
         reply that accepts a complete draft with VAL results in their place is such a reply; or
       - a rejection of item 1 (header).
       Schedule R is then in force from the day of that entry. An acknowledgement, or a reply that
       is conditional or does not answer the question, changes nothing. A reply received before the
       first KD run launches is entered before that launch, and the launch checklist records that
       none is waiting. Schedule R is never replaced by Schedule T. Once the first KD run has
       launched, the schedule in force changes only by a new amendment, which lists the results
       known when it is written; no such amendment changes the decision date of a sweep whose first
       candidate has launched.
   (c) The dated deadlines in AM-17 item 9 (2026-11-30, 2026-12-14, 2026-12-18, 2026-12-21), in
       AM-17b item 3 and in AM-18 items 2(c) and 7 mean the dates of the schedule in force. In
       every cut rule "the freeze" is the original freeze date. In "no run is added to TEST after
       the freeze" and "frozen at the freeze date" it is the freeze as moved under (d). The
       following are unchanged under both schedules:
       - the cut order (item 2(g) states its one exception);
       - the never-cut list, as item 4 reads it;
       - the launch order (λ = 1 and α = 50 first);
       - the dress rehearsal before the first KD run;
       - no run is added to TEST after the freeze;
       - a single TEST evaluation, never split or repeated;
       - the MVA 2027 clause and its date (2026-12-28).
       Amended, to apply M11 to the manifest: TEST is not enumerated, counted or inspected before
       the TEST unlock, so a manifest entry that can only be computed from TEST files (the
       corrupted-TEST cache checksums, unless they are already on record) is drafted and frozen as
       its generator's pin (script, commit, library versions, parameters). Its values are computed
       in the TEST session, before any model is scored, and are recorded then.
   (d) A never-cut run that is not complete at the freeze date moves the freeze: the freeze is then
       the first later date at whose end every never-cut run is complete, and the TEST date moves by
       the same number of days. Nobody estimates the move. The delay and the runs that cause it are
       entered in the decision log on the original freeze date, the adviser is informed the same
       day, and the new freeze is entered on the day it occurs. The cut list is fixed at the
       original freeze date: a cuttable run that is not complete on that date is cut, whether or
       not the freeze moves. The analysis does not change. Under Schedule T, if the TEST date moves
       past 2026-11-17, the manuscript is submitted without final TEST results and says so.
   (e) Cards and launch order.
       - Waiting runs take a free card in this order: (1) a sweep's default candidate, or its
         repeat; (2) the other candidates of that sweep in the launch order below, a repeat taking
         its value's place; (3) the other never-cut runs, seed 42 first, in stage order; (4)
         cuttable runs in the reverse of the cut order, subject to their dependencies, and within
         one place of that order seed 43 before seed 44.
       - Launch order within a sweep: λ = 1, 0.5, 2, 0.25, 4, and α = 50, 25, 100 (the default
         first, as AM-17 item 9 requires; then the nearest values, the smaller one first). A
         non-default candidate has no gate beyond its sweep's own (for λ, the AM-7a item 5 value on
         record; for α, the AM-16 item 2 band entry): once its sweep's default has launched, it is
         ready.
       - The candidates of a sweep launch together: each non-default candidate launches on its own
         card within 6 hours of its sweep's default. One that does not is entered in the decision
         log that day, with the provider's dated evidence that no card was available and the VAL
         rows of the sweep written by then. A card held by a cuttable run is not a reason: that
         case is reported as a deviation.
       - A ready run is launched on the first card these rules give it. A launched run is never
         stopped to give its card to another run.
       This extends AM-18 item 7(a)'s card rule to every cuttable run.

2. Sweep decision dates (amends AM-17 item 9's shortfall rule and AM-7a items 1, 2, 4 and 6;
   extends AM-2 and AM-16 item 2).
   (a) Reason and dates. E3 seed 42 is trained at the selected λ, and E6 and E7 seed 42 are built
       from it. All three are never cut, and all must be complete at the freeze. AM-17 item 9's
       shortfall rule selects λ at the freeze, which leaves no time to train them and contradicts
       the same item's date for E6 seed 42's VAL score. The same holds for α: AM-16's α = 50
       fallback, applied at the freeze, leaves no time for E6 and E7, and AM-16 item 2 has no rule
       for a sweep that is only partly finished. Each sweep therefore has a decision date (item
       1(a)). The λ decision date is a calendar date. The α decision date is the later of its
       calendar date and the third day after the day the λ selection file is committed, so a late
       λ selection does not by itself cut the α sweep. Neither date moves for any other reason: not
       when a sweep starts late, not when AM-18 item 6(a)'s window or correction delays or slows
       the runs, and not when a default candidate is waited for. [Note 2026-10-07 — AM-20: no request was sent, so AM-18 item 6(a) has no window and its correction is unavailable; the dates stand.] [Reading settled 2026-10-07 — AM-19a reading 10.]
   (b) Status at the decision date. Each candidate's status is read from its own telemetry, from
       the rows whose timestamps meet the decision date. Later rows are kept, and for a non-default
       candidate they change nothing. A non-default candidate is:
       - finished, if its run_end record with its checks passed meets the date and the run passes
         every format, recipe and consistency check of the selection code. A finished status is
         final: no later fault report, repeat or missing file changes it, its score of record is
         the best VAL score in its run_end record, and it is never repeated to change a selection.
         If the selected run's checkpoint is lost, an AM-8a repeat restores the checkpoint and the
         selection is not rerun;
       - diverged, if a valid AM-7a run_abort record for a student divergence meets the date;
       - otherwise cut at the decision date, with its reason: still running; never launched;
         stopped with no finished repeat; another abort (a step-1 failure, a non-finite VAL score, a
         non-finite input or teacher output); a failed check, or a refusal by the selection's
         checks (the refusal code is the reason); or finished or aborted after the end of the
         date. A valid divergence record written after the end of the date does not change the
         status and is still listed under AM-7a item 8.
       One exception keeps a stop from removing a candidate. A non-default candidate is "on course"
       if its last row's timestamp, plus its remaining iterations times its median iter_seconds,
       plus its remaining validations times its largest val_seconds, meets the date. If a stop that
       is not the trainer's own record ends a candidate that was on course, it is not cut: its
       repeat (item 3(a)) is waited for as a default candidate is, once. If that repeat is stopped
       too, the candidate is cut. The repeat's VAL rows are reported beside the stopped run's.
       A candidate still running at the end of the date is stopped. Because the status comes from
       the timestamps, stopping it late, or letting it finish, changes nothing. [Readings settled 2026-10-07 — AM-19a readings 2, 3, 4, 5, 7, 13, 14, 17 and 20.]
   (c) Before the decision date, a candidate ends only by finishing, by its own abort (AM-7a item
       1), or by a stop that item 3(a) governs. For a grid value with no finished directory, the
       status of record is that of its latest repeat, and every earlier directory is kept and
       listed. For a non-default candidate, the cut of (b) replaces AM-7a item 4's STOP once the
       decision date has ended; the stop is still investigated and reported. In AM-7a item 1, a run
       "stopped by any other means" is handled by this item and item 3(a), not by AM-17 item 9. In
       AM-7a item 2, the selection runs "as soon as every non-diverged candidate has finished" or,
       with a cut candidate, after the end of the decision date. [Readings settled 2026-10-07 — AM-19a readings 16 and 18.]
   (d) The default candidate is never stopped, and no time limit applies to it. If it has not
       finished at the decision date, the selection waits for it, the statuses of (b) stay as they
       were at the decision date, and item 1(d) governs any delay. Its divergence follows AM-7a
       item 3 and item 7 below. Its other stops follow item 3(a) and keep AM-7a item 4's STOP. [Readings settled 2026-10-07 — AM-19a readings 11 and 16.]
   (e) The selection then runs among the finished candidates:
       - by the unchanged AM-2 rule for λ, or the AM-16 item 2 rule for α, with AM-7a's exclusions;
       - if only the default finished, it is selected as the sole finished candidate (AM-7a item 4);
       - a winner that is the smallest finished value while a cut or diverged value is smaller, or
         the largest finished value while a cut or diverged value is larger, is flagged "edge of
         the finished set", naming for each such value the rule (AM-7a or AM-19) that removed it;
       - the candidate table (AM-17 item 6) lists each cut candidate as "cut at the decision date
         (AM-19)", with its reason, its last iteration, its VAL score at every validation completed
         before the end of the date, its GPU-hours, and the selected candidate's VAL scores at the
         same validations;
       - partial scores never enter a selection (AM-7a item 2);
       - the shortfall is disclosed with the selection.
       A selection with a cut candidate never runs before the end of the decision date. [Readings settled 2026-10-07 — AM-19a readings 8, 11 and 21.]
   (f) A sweep whose candidates have all finished or diverged before its decision date is selected
       as before (AM-7a item 2), at any time; the decision date does not affect it.
   (g) Relation to the registered rules.
       - This item replaces AM-17 item 9's shortfall selection at the freeze for λ, and gives α the
         same rule. In AM-7a item 6, "is unchanged" reads "is replaced by AM-19 item 2, for λ and
         α", and the references to the freeze ("at the TEST freeze", "not finished at the freeze",
         "executed at the freeze") read as the sweep's decision date.
       - The cut order ranks runs at the freeze. A decision-date cut is outside it, and it is the
         one exception to that order: a non-default α candidate can be cut at its decision date
         while runs that the order cuts earlier are still running. In AM-16's order, "the α sweep"
         is therefore settled at its decision date and not at the freeze. This is disclosed.
       - AM-16's α = 50 fallback keeps its meaning (AM-7a item 4): if no non-default α candidate
         was launched before the end of the α decision date, the sweep is cut, E3 seed 42 is the
         α = 50 run, and no selection file is written. The decision record of (h) states the cut. [Readings settled 2026-10-07 — AM-19a readings 16 and 19.]
         Where AM-17 item 7, AM-17b item 1(f), AM-18 items 3 and 7(a) or a launcher refer to the α
         selection or the α winner, that committed record stands in for it, and run_meta records
         its sha256. If at least one non-default α candidate was launched, (e) applies and a
         selection file is written.
   (h) Decision record. A selection with a cut candidate, and an α sweep cut under (g), needs a
       decision record. It is committed and pushed within 24 hours of the later of the end of the
       decision date and the default's run_end, and its sha256 is entered in the decision log. [Readings settled 2026-10-07 — AM-19a readings 1, 7, 15, 18, 19, 20 and 21.] The
       record gives:
       - the sweep, the schedule in force with its decision-log entry, and the decision date;
       - for each grid value, its status (finished, diverged, cut) and, for a cut, the reason; the
         default's entry may read "running (item 2(d))";
       - for each grid value, every run directory in launch order, with its launch time, its last
         iteration before the end of the date, the sha256 of its run_meta and telemetry, for a
         finished run also of its best.json and best checkpoint, and the sha256 of the AM-8a report
         that precedes each repeat;
       - "never launched" for a value with no run directory.
       The selection does not trust the record. It derives every status again from the run
       directories under (b), the default's when it runs, and it refuses:
       - if a derived status differs from the record's, or a hash differs;
       - if the record is not committed, its sha256 is not in the decision log, or the decision
         date has not ended;
       - if a launch-log entry has no directory in the record, or a directory has no launch-log
         entry;
       - if a directory that is not the first of its value has no preceding report, or an earlier
         directory of a value ended in a run_end record or a valid divergence record.
       Without a record it refuses a shortfall as now (exit 3). It writes the cut candidates and
       the record's sha256 into the selection file. A cut non-default candidate whose last row is
       more than 20 minutes before the end of the date (or twice its largest val_seconds, if that
       is longer), with no report and no repeat, is marked "stopped early, unexplained", and
       Chapter 4 reports it as a deviation. These checks make the record reproducible from the run
       directories; they do not detect a fabricated telemetry file or pod clock, so the launch
       checklist records each pod's clock offset. This replaces DL-53's rule that the AM-17 item 9
       shortfall selection is implemented only in the TEST-manifest lane against a committed
       freeze record. The code is merged and pinned before the first KD run, which does not launch
       without it.

3. Stops, repeats, cut records and the TEST unlock (amends AM-8a; extends AM-16's cut rule, AM-17
   item 9 and AM-18 item 7).
   (a) Stops and repeats.
       - The operator stops a launched run only under a written rule: a sweep candidate at the end
         of its decision date (item 2(b)), a run cut at the freeze, AM-7's stage stop (AM-7a item
         3; item 7), or a rule of AM-18 item 7(a).
       - A run that stops in any other way (operator, pod, host) is repeated under AM-8a from the
         first iteration, in a new run directory, on the first card item 1(e) gives it. The report
         that AM-8a requires before the repeat states who or what stopped the run, and the VAL rows
         written by then by the run and by the other runs of its sweep, or by its comparator. A
         stop made by the operator outside those rules is reported as a deviation.
       - A run that ends in a trainer abort that is not a student divergence (a step-1 failure, a
         non-finite VAL score, a non-finite input or teacher output), or with a failed check, is
         repeated once in the same way, whatever the investigation finds. If the repeat ends the
         same way, the run is recorded as "aborted (rule, cause)" and is not repeated again: a
         non-default candidate is cut, a default candidate is a STOP that a new amendment settles,
         and a seed-43/44 run's table cell reads "aborted (rule, cause)".
       - A run whose trainer has no divergence rule (a QAT run, an E1 run, the SegNeXt-L fine-tune)
         and whose logged loss or score becomes non-finite is recorded and reported, and is
         repeated only after a documented infrastructure fault (AM-8a). AM-18 item 2 keeps its own
         rule for R1 and R2. [Extended 2026-10-07 — AM-21 item 1: an E5 or E6 run that reaches a non-finite state completes its 15 epochs.]
       This amends AM-8a in two ways: its faults include every stop of the second point, and one
       repeat follows the aborts of the third point without a documented infrastructure fault. [Readings settled 2026-10-07 — AM-19a readings 1, 9, 12, 13, 16 and 17.]
   (b) Cuts. A run is cut only:
       - at the original freeze date, if it is cuttable and not complete (AM-17 item 9; item 1(d)).
         A cuttable run that was never launched is cut there, and its record states why it was not
         launched (a gate not met, code not merged, no card) and since when;
       - at a decision date (item 2);
       - by a rule of AM-17 item 11, AM-17b or AM-18 that names its own cut, no-go or cancellation,
         whose wording stands; or
       - before its launch, by arithmetic. When a card first becomes available to a cuttable run,
         its iterations times the median seconds per iteration of the most recently finished run
         of its stage (the first KD pod's smoke if there is none) are compared with the time left
         to the original freeze date. If they exceed it, the run is cut then and is not launched;
         the operator has no choice, and the entry gives the arithmetic. A stage with no
         measurement is not cut before its launch. For an AM-18 arm this entry is its "not
         launched" record under AM-18 item 7(a).
       No other cut exists. AM-16's "if the schedule slips" is carried out by these rules only. [Reading settled 2026-10-07 — AM-19a reading 17.]
   (c) Records. Each cut is entered in the decision log on the day it is made, and always before
       TEST, with the runs, the rule, the date, the reason and the results of record known at that
       time. A cut run that had written VAL rows is reported, where its registered reading would
       appear, with its VAL curve and its comparator's VAL scores at the same iterations. In AM-16,
       "recorded here before the affected run" reads "recorded in the decision log on the day the
       cut is made, and before TEST".
   (d) TEST unlock and manifest. The unlock gate is unchanged for every lane that serves a run or a
       quantity in TEST. A lane that serves only cut runs and cut quantities is entered in the
       decision log as not required, with the cut entries it relies on, before the unlock. Every
       run that is complete at the original freeze date is in the TEST manifest, and the manifest
       validator refuses a manifest that omits one.

4. Runs whose parent is cut or diverged (extends AM-1 and AM-17 item 9).
   (a) At each seed, E4 and E5 are built from E1, and E6 and E7 from E3 (AM-1; AM-4a item 5; AM-15;
       IMPLEMENTATION_CONTRACT (b) and the two "Source ckpt" rows of B4). When a parent is cut or
       diverged, its descendants at that seed are not run. They are recorded as "not run: parent
       cut" or "not run: parent diverged", and that entry is their record under item 3(c). This is
       not a breach of the never-cut list.
   (b) AM-17 item 9's never-cut "E4 and E7 for all seeds (calibration passes only)" reads "E4 at
       every seed whose E1 run of record is complete, and E7 at every seed whose E3 run is
       complete".
   (c) E7 at seed 43 or 44 is made as soon as its E3 parent is complete. An E3 run at seed 43 or 44
       is never cut because its E7 is missing. When that E3 run is complete at the freeze, E7 at
       that seed is in TEST: the manifest lists it by its inputs (the E3 checkpoint's sha256, the
       AM-10 list's sha256, the PTQ script's commit, the image digest and the qconfig). If its
       artifact does not exist at the freeze, it is made after the freeze and before the TEST
       unlock, in the pinned image on a TRAIN/VAL-only staged root, and its sha256 is appended to
       the manifest before the unlock. The same holds for every derived artifact (Definitions).
       These are the only entries added to the manifest after the freeze. A derived artifact
       therefore never moves the freeze or the TEST date, and cannot be withheld.

5. Divergence of E2 or E3 at seed 43 or 44 (amends AM-7a item 3 and, through it, AM-7).
   (a) A divergence (AM-7a item 1) of E2 or E3 at seed 43 or 44 follows AM-7a item 3's arm rule
       (DL-04):
       - the run stops and is recorded as diverged, and its run_abort record, telemetry and partial
         checkpoints are kept and hashed;
       - it is never relaunched: not with clipping, not with the same seed, not at another seed
         (AM-8a);
       - it triggers no clipping rule and no rerun of any other run.
       Its descendants follow item 4, and it is reported under item 6.
   (b) A divergence of a default candidate at seed 42 (λ = 1; α = 50 at the selected λ) still has
       AM-7's full consequence (AM-7a item 3; item 7 below). Nothing else in AM-7a item 3 changes.
   (c) Reason. This item holds under either schedule.
       - Seeds 43 and 44 enter only AM-8 and the per-seed tables (AM-1); no test uses them.
       - They launch after the selections, when the seed-42 FP32 runs of record are complete under
         one unclipped rule, or are being completed under it.
       - AM-7's consequence would retrain E1 at three seeds, and E2 and E3, with clipping because of
         a descriptive seed.
       Item 6 reports the divergence instead: an E3 divergence makes the verdict "not stable", and
       an E2 divergence is stated with the verdict.
   (d) Chapters 4 and 5 state such a divergence as a limitation of the seed-42 results: the recipe
       of record diverged at that seed, and no clipped rerun was made.

6. Seed stability with a missing run (extends AM-8, AM-16 item 1 and AM-17 item 4).
   (a) AM-8's criterion, its metric and its thresholds are unchanged. Conditions 1 and 2 use E1 and
       E3; condition 3 uses E3 and E6. A run exists when it is complete at the original freeze
       date; every such run is in TEST (item 3(d)).
   (b) Each condition is reported as "holds", "fails" or "not evaluable":
       - condition 1 fails if the E1 → E3 gain is zero or negative at any seed where both runs
         exist; it holds if both runs exist at all three seeds and the gain is positive at each;
         otherwise it is not evaluable;
       - condition 2 is evaluated only if E1 and E3 exist at all three seeds; otherwise it is not
         evaluable. No mean or standard deviation is taken over two seeds;
       - condition 3 fails if the E3 → E6 drop is 2.0 pp or more at any seed where both runs exist;
         it holds if both runs exist at all three seeds and the drop is below 2.0 pp at each;
         otherwise it is not evaluable.
   (c) A divergence of E3 at seed 43 or 44 is a seed-stability failure, whatever (b) gives.
   (d) Verdict. It keeps AM-8's two values: "stable" only if all three conditions hold, and "not
       stable" otherwise. A verdict of "not stable" is reported with its reason: "condition n fails
       at seed k", "E3 diverged at seed k", or "not evaluable: runs missing", naming the runs and
       why they are missing. A missing run never gives "stable", and it never softens the verdict.
       Each condition is reported with its status and with its values at every seed where they
       exist.
   (e) The per-seed table lists every planned cell. A missing cell reads "cut (date, rule)",
       "diverged (iteration, rule)", "aborted (rule, cause)", "not run: parent cut" or "not run:
       parent diverged". A divergence of E2 at seed 43 or 44 is shown in the table and is stated in
       the same sentence as the verdict wherever the verdict is reported. It does not change the
       verdict, because AM-8's conditions do not use E2.
   (f) Seeds 43 and 44 still enter no test (AM-1).

7. AM-7's full consequence under a schedule (amends AM-7 and AM-7a item 3; extends AM-7a item 5 and
   the cut order). If AM-7's full consequence fires (a default candidate at seed 42, or a run to
   which a rejection restores it):
   (a) The dates of the schedule in force do not move. Item 2 applies to a rerun sweep with its
       decision date: a rerun non-default candidate launches only if its launch meets that date,
       and after it only the sweep's default candidate is rerun.
   (b) Never cut, as before: the seed-42 runs E1–E7 of the clipped recipe (item 1(d) governs a
       delay). The U4 pilot is rerun on the clipped E1 seed 42, because it is E5 seed 42. The rerun
       E1 runs at seeds 43 and 44 are cuttable; they are added at the end of the cut order, after
       E3 seeds 43/44, and item 4 applies to their E4 and E5.
   (c) Entries already recorded from the unclipped E1 runs stand, and are labelled as computed on
       the superseded recipe: the AM-16 item 2 band and its s, the AM-16 item 4 score, AM-17 items
       1(f) and 3 and the dress rehearsal of item 9, AM-17b item 2, R3, and AM-18 items 1 and 6
       with their branches. None is recomputed; the rerun E1 values are reported beside them.
   (d) Runs of the superseded unclipped recipe (finished, cut or diverged), their selection files,
       and any arm or control run under that recipe are kept, are reported as superseded and enter
       nothing. A rerun of such an arm or control is a cuttable run in its existing place in the
       cut order. "Never relaunched" (item 5), "not rerun" (AM-7a item 3) and "no rerun" (AM-18
       item 3(e)) apply within one recipe.
   (e) The rerun sweeps are selected by the same rules, with the AM-7a item 5 value as the recipe's
       clipping value, in new selection files. The code for it (the trainers' real-run gates, the
       selection code's recipe check, the new selection-file paths and the launchers that read
       them) is merged and pinned before the first rerun candidate launches.

8. Rationale. Each item settles, before any run it governs exists, a case that the registered rules
   leave open or cannot carry out:
   - a λ shortfall selected at the freeze cannot be followed, and neither can an α fallback applied
     there (item 2);
   - a stop or a cut that an operator may choose after seeing partial scores is a selection, so
     stops, repeats and cuts are tied to timestamps and written rules (items 2 and 3);
   - the never-cut "E7 for all seeds" conflicts with E3 seeds 43/44 being cut last (item 4);
   - AM-8 does not say what a missing seed means (item 6);
   - AM-7 and AM-7a do not say what a rerun does to the dates, the band or the earlier runs
     (item 7).
   The manuscript due 2026-11-17 is the occasion for Schedule T, and only scope flexes to meet it:
   no test, threshold or recipe is relaxed. Item 5's ground is 5(c), not the deadline. Five gates or
   conditions are narrowed, and each is named here:
   - AM-7a item 4's STOP becomes a cut for a non-default candidate once its decision date has
     ended (item 2(b));
   - the selection's refusal of a failed check becomes a cut in the same case (item 2(b));
   - AM-8a's "only after a documented infrastructure fault" yields to one repeat after a
     non-divergence abort (item 3(a));
   - "complete and hashed" at the freeze becomes "complete", with the hashing a duty (Definitions);
   - the TEST unlock no longer needs a lane that serves only cut runs (item 3(d)).
   The decision dates and the launch order within a sweep were set before any KD run, from run-time
   estimates and AM-18 item 6(a)'s window only.

9. Disclosure. Chapter 4 states:
   - the schedule in force, and why;
   - each decision date's effect: the candidates cut, with their reasons and partial scores, and
     the shortfall;
   - every cut, with its rule, date and reason, and every run that was never launched;
   - every stop that was not the trainer's own, every repeat and every deviation;
   - the runs not run because a parent was cut or diverged;
   - every divergence at seeds 43 and 44;
   - the AM-8 verdict, with its reason and each condition's status and values;
   - any move of the freeze, and whether item 7 applied.

Code:
- K2, in src/training/sweep_select.py, scripts/select_lambda.py, scripts/select_alpha.py and
  configs/sweep_rules.json: the decision dates of both schedules and the launch order; the launch
  log; the status at the decision date and the on-course test (item 2(b)); the decision record and
  its checks (item 2(h)); repeats listed per grid value; the cut entries of the selection file; the
  α-sweep cut of item 2(g), which the launchers that read α accept from the committed decision
  record. Merged and pinned before the first KD run.
- L-AM8: item 6's condition statuses, verdict, reason and table cells.
- The TEST-manifest lane: the cut records, the parent rule, item 4(c)'s derived-artifact entries,
  item 3(d)'s completeness check and the generator pins of item 1(c), in the manifest and its
  validator.
- Item 7(e), only if it fires.
- Items 1(b), 1(d), 3(a)–(c), 5, 6(f) and 7(a)–(d) need no code. Item 5 uses the trainer's existing
  abort. The pod runbook's launch checklist checks the decision log for a recorded divergence of
  the same stage and seed, the launch order and launch log of item 1(e), a waiting adviser reply
  (item 1(b)) and the pod's clock offset.

## AM-20 — The unsent approval request: AM-18 item 6(a) settled without a window, and the 2026-10-05 in-person approval recorded as reported (amends AM-18's header request rule and item 6(a)'s availability rule; settles a reading of AM-18 item 6(b))

Dated 2026-10-06. Status: DRAFT (group-recorded; no approval request has been sent for it).
- Fixed text. From its commit this text is changed only by a new amendment, which lists the results
  and the AM-18 item 1 outputs known when it is written. A dated bracket note only points to a later
  record or records an outcome.
- In force from the time its commit reaches the remote (AM-19 Definitions: a record's timestamp).
  Approval gates nothing here.
- What changes: the request that AM-18's header requires is not sent (item 1), and item 6(a)'s hold
  ends through item 2, not through a reply or a window. Item 4 settles how item 6(b)'s "approved by
  the adviser" is read. Nothing else in AM-18 or AM-19 changes. Their "Approval means" bullets
  stand. No test, threshold, family member, grid, tie rule, seed, recipe, schedule, date, arm rule
  or rejection rule changes, and no teacher of record. Every other gate stands.
- A rejection of this amendment is entered verbatim in the decision log on the day it arrives, and
  is reported. It never reopens item 2's entry. It changes a rule only through a new amendment,
  which lists the results and the AM-18 item 1 outputs known when it is written.

State at amendment (as of the commit):
- No execution of AM-18 item 1 has started and none of its outputs exists, so F and margin_dedup do
  not exist. The AM-17 item 1(f) table, which is the VAL part of item 1(c), is registered separately
  and exists (DL-64).
- Nothing that item 6(a) holds back has run: no part of item 1(a) on any teacher, and no smoke of
  the K8 or flip targets on real teacher weights.
- No KD or QAT run has launched, and no E2–E7 or TEST result exists. The results known are those
  that AM-19's State block lists. Nothing that bears on F has been measured since AM-18's commit.
- The request that AM-18's header requires was not sent when AM-18 was committed (7a06ef7,
  2026-10-05), and no request was sent for AM-19. On 2026-10-06 Ice De Luna reported that neither
  will be sent.
- Five committed texts therefore record what did not happen (erratum E-52):
  - DL-69: a request sent on 2026-10-05, and a window ending on 2026-10-12;
  - the Status cells of DL-66 ("adviser approval requested") and DL-70 ("adviser approval requested
    2026-10-05");
  - the Status lines of AM-18 and AM-19 ("adviser approval requested").
- On 2026-10-05 at 13:44 (Asia/Manila) Ice De Luna reported in writing: "we alr talked to adviser
  now in person about the changes and she approved all too". That report is the only record of the
  approval:
  - no second member has confirmed it, and what the adviser was shown is not recorded;
  - no written reply from the adviser exists for AM-4a, AM-7a, AM-17b, AM-18 or AM-19 (her replies
    of 2026-09-29, DL-57, answer an email about AM-17 item 11), and none has arrived before this
    commit;
  - AM-7a, AM-18 and AM-19 were committed after the report (4f7d1b0, 7a06ef7 and 376d77f; commit
    times 15:56 to 15:58 that day), so for them it can only be an approval of the changes as
    presented.

1. The request.
   - The request was not sent at AM-18's commit and is not sent (State). This is a recorded
     deviation from AM-18's header (DL-82, E-52).
   - Approval of AM-18 or of AM-19 still means exactly what its header says. A reply that meets that
     definition counts whenever it arrives, and it is entered verbatim in the decision log on the
     day it is received. With no request sent, that is a reply that names the amendment.
   - A written message that confirms the 2026-10-05 approval without naming an amendment is
     information only.
   - If the group later asks the adviser in writing to approve AM-18's arms, the request states that
     item 6(a)'s correction is unavailable (item 2).
2. AM-18 item 6(a).
   - With no request sent, item 6(a)'s seven-day window does not exist, and its hold could end only
     through a reply.
   - Item 6(a)'s state is "no approval": no written reply that approves or declines the correction
     is in the decision log, and the in-person approval of item 4 is not such a reply. This commit
     enters the state in the decision log (DL-84).
   - Nothing that item 6(a) holds back starts before this commit has reached the remote: no part of
     item 1(a) on any teacher, and no smoke of the K8 or flip targets on real teacher weights. From
     then on the hold has ended, and item 1(a) runs under AM-18's execution rules.
   - The item 1(a) output names DL-84 as its state entry. The decision-log entry that records F
     gives the time this commit reached the remote, from GitHub's activity record, and the time
     item 1(a) started.
   - The entry is final (AM-18 item 6(a)), and the correction is unavailable for every run. If
     F ≥ 0.10, the registered single-draw targets stand, F is disclosed as a limitation, and K8 is
     an arm as in the middle branch.
   - No later reply, rejection or erratum makes the correction available, and neither does an
     amendment written with F known: with F known, K = 8 targets enter only as the descriptive arm
     K8. The entry stands even if another item of this amendment is later corrected.
3. What still waits for a written approval of AM-18.
   - No arm of AM-18 items 2 and 3 launches before a written reply that approves AM-18, as its
     header defines it, is in the decision log (AM-18's header, unchanged). The same holds for
     everything else that AM-18's header does not put in force from the commit.
   - Such a reply opens the arms whenever it arrives, and never the correction (item 2). The arms it
     opens follow AM-18 item 7 and AM-19's dates and cut rules. An arm that is already cut stays
     cut.
4. The 2026-10-05 in-person approval. It is recorded verbatim, with its date and its evidence
   (DL-83).
   - "All" means AM-4a, AM-7a, AM-17b, AM-18 and AM-19 as the group presented them that day (DL-83).
     It covers no later change to those texts, and no text written after the meeting: not AM-20,
     AM-21 or AM-19a.
   - AM-4a, AM-7a and AM-17b define no form of approval, and no run, arm or selection waits for
     their approval. For them it is recorded as a reported approval: approved by the adviser in
     person, as reported by one member, with no written record from her. This follows DL-65 with
     less evidence: DL-65 has two reports and a written acknowledgement.
   - For AM-18 and AM-19 it is information only. It is not the written reply their headers define.
     It opens no arm, puts nothing in AM-18 in force, makes no correction available and selects no
     schedule (AM-19 item 1(b) needs a written reply). It is not a rejection and excepts no item.
   - From this commit on, a reported in-person approval meets no gate. Where a text makes an action
     wait for the adviser's approval and defines no form of it, approval means an explicit written
     reply from the adviser that names that text, recorded verbatim before the action. This settles
     AM-18 item 6(b)'s "approved by the adviser", before margin_dedup exists. DL-65 stands as
     recorded.
   - Whatever the adviser later writes about the report is entered verbatim on the day it is
     received. If it contradicts the report for an amendment, that amendment's markers are corrected
     by an erratum, and no run is reclassified.
5. Disclosure. Chapter 4 states:
   - that the approval requests that the headers of AM-18 and AM-19 required were not sent, and that
     five entries which said otherwise were corrected (E-52);
   - that the adviser approved AM-4a, AM-7a, AM-17b, AM-18 and AM-19 in person on 2026-10-05, as
     reported by one group member, with no written record from her, and before AM-7a, AM-18 and
     AM-19 were committed;
   - that item 6(a)'s correction was unavailable because AM-18 requires a written approval and none
     was requested, although she had approved AM-18 in person; with F's value, the branch it
     selects, and the times of the state entry and of item 1(a)'s start;
   - which AM-18 arms did not run for want of a written approval.

## AM-21 — Non-finite states in QAT runs (amends AM-4a items 2 and 3; extends AM-19 item 3(a) for E5 and E6 runs)

Dated 2026-10-06. Status: DRAFT (group-recorded; no approval request has been sent for it).
- Fixed text. From its commit this text is changed only by a new amendment, which lists the results
  known when it is written. A dated bracket note only points to a later record or records an outcome.
- In force from the time its commit reaches the remote, for every E5 and E6 run launched after it.
  No QAT run launches before then. Approval gates nothing here.
- E6-KD keeps its generic abort on a non-finite loss or gradient norm (DL-04, DL-51) and follows
  AM-19 item 3(a). Items 2, 4 and 5 below apply to it.
- A rejection is entered verbatim in the decision log on the day it arrives. It changes a rule only
  if it is recorded before the first QAT run launches; the rejected item is then settled by a new
  amendment before that launch. A rejection recorded later is reported. It changes a rule only
  through a new amendment, which lists the results known when it is written, and it never reopens a
  selection already made or a run already launched.

State at amendment (as of the commit):
- No E4, E5, E6 or E7 run has launched, no QAT or PTQ result exists, and the U4 pilot has not run.
- The results known are those that AM-19's State block lists, and no output of AM-18 item 1 exists.
- Also known, and no QAT result: the Q2 plan audit's measurements on synthetic tensors with the
  student of record. A healthy prepared student holds five never-observed fake-quants; a non-finite
  gradient makes every parameter non-finite at that step; while observers are on, the next forward
  then raises.
- The QAT code exists on a lane branch (lane/q2-qat) and has run on synthetic data only. It is
  changed to match this text before it is merged and pinned.
No test is added to the Holm family. No test, threshold, family member, grid, tie rule, seed, recipe
value, freeze point, schedule or teacher of record changes.

1. An E5 or E6 run that reaches a non-finite state completes.
   (a) The state of a QAT model is finite when all of these hold: every parameter and every
       BatchNorm buffer is finite; every fake-quant scale is finite; and every moving-average
       observer holds finite minimum and maximum values with minimum ≤ maximum in every element, or
       holds exactly (+∞, −∞) and is a never-observed module. The never-observed modules are the
       fake-quants that no forward of the prepared student calls. A forward-hook census finds them
       before training. They are listed in run_meta, are the same in every QAT run, and are compared
       with the list of record at launch (DL-85).
   (b) The trainer evaluates (a) after every step whose loss or pre-clip gradient norm is
       non-finite, whenever a step or a VAL pass raises, and at the end of every epoch, on the state
       that its checkpoint holds.
   (c) Once the state is not finite, the trainer records the step at which it found this. It then
       keeps drawing batches and stepping the schedule through all 15 epochs. An exception that a
       step or a VAL pass raises in that state is recorded and does not end the run. Each epoch
       still writes its checkpoint, its VAL row and its end-of-epoch record, each carrying the state
       flag.
   (d) The trainer never skips an update while the state is finite and never repairs a state.
   (e) The run is complete (AM-19 Definitions) when its fifteenth epoch's record exists. An
       exception raised while the state is finite still ends the run as an abort, and a process that
       dies is a stop (AM-19 item 3(a)).
   (f) A run whose state became non-finite, or whose logged loss or pre-clip gradient norm was
       non-finite, is repeated only under AM-8a, and only if its fault report is committed before
       any record conversion of its checkpoints exists (for a pilot run: of either pilot run's
       checkpoints).
   (g) A seed-42 run that AM-19 item 3(a) records as "aborted (rule, cause)" is a STOP that a new
       amendment settles, as a default candidate is.
2. Epoch selection (AM-4a item 2).
   (a) An epoch whose checkpoint state is not finite is excluded from the selection and reported,
       and the selection continues over the remaining epochs. The checkpoint decides: item 1(a) is
       applied to it again at conversion and at selection.
   (b) If no epoch is convertible, no epoch is selected for the run. The run stays complete, so it
       does not move the freeze (AM-19 item 1(d)). It is entered in the decision log that day as
       "non-finite: no model". Nothing that needs its model is computed or launched until a new
       amendment settles it (for E6 seed 42: the AM-3 trigger and E6-KD). Only this halt is
       pre-registered. That amendment is written with the run's records known, says so, and uses no
       TEST result. If none is committed before the TEST manifest freeze, the run is in the manifest
       as "non-finite: no model", and every quantity that needs its model is reported as not
       evaluable.
   (c) Every other failure of conversion or scoring refuses the selection. The selection is re-made
       only after a written fault report (AM-8a), in a new evaluation directory, and two versions
       are never chosen between.
3. U4 pilot (AM-4a item 3).
   (a) A pilot run whose state became non-finite at any step is rejected. So is a pilot run with a
       step whose logged loss or pre-clip gradient norm is non-finite, whatever its state. The
       rejection is read from the run's own records: its telemetry (the file whose sha256 was taken
       on the pod), or an epoch checkpoint that fails item 1(a). A checkpoint that fails with no
       state flag in the telemetry rejects the run too, and is reported as a deviation of the
       trainer.
   (b) If one run is rejected, the other is the winner, provided it is complete and has a selected
       epoch.
   (c) If both are rejected, there is no winner, and no later QAT run launches until a new amendment
       decides the clip value. Only this halt is pre-registered. That amendment is written with both
       runs' records known, says so, and uses no TEST result.
   (d) A rejected run is still converted and scored as item 2(a) reads, and its records are kept.
       Its scores are reported and select nothing. Item 2(b) does not apply to it. If its conversion
       or scoring fails, item 2(c) applies to it alone, and the other run's win does not wait.
   (e) A rejection is lifted in one case only: a repeat under item 1(f), which then stands in the
       rejected run's place. If the repeat is rejected under (a) too, that clip value is rejected
       for good.
   (f) Nothing else rejects a pilot run. The registered pilot rule (configs/quant.py at 569cfbb, to
       which PREREGISTRATION U4 points; IMPLEMENTATION_CONTRACT restates it under "Remaining
       real-run values") rejects "a candidate whose training becomes non-finite or numerically
       unstable". Its first ground is (a). Its second ground has no registered definition and is
       not applied.
   (g) Otherwise AM-4a item 3 applies as written.
4. AM-4a in force. AM-4a (committed at 826d851; item 1 reworded at 73fd4d7 the same day), as this
   amendment amends it, governs every QAT run. No run is reclassified by the adviser's approval of
   AM-4a (DL-83), by its absence or by a later rejection. A rejection of AM-4a follows this
   amendment's own rejection rule (header).
5. Disclosure. Chapter 4 reports every excluded epoch, every rejected pilot run, every run with no
   convertible epoch, and the step at which each non-finite state was first recorded.

## AM-19a — Readings of AM-19 for the KD sweeps (settles readings that AM-19's Definitions and items 2 and 3 leave open)

Dated 2026-10-06. Status: DRAFT (group-recorded; no approval request has been sent for it).
- Fixed text. From its commit this text is changed only by a new amendment, which lists the results
  known when it is written. A dated bracket note only points to a later record or records an outcome.
- In force from the time its commit reaches the remote. No KD run launches before then. Approval
  gates nothing here.
- What it does. AM-19's header requires a new amendment for a reading that its text leaves open, and
  this is that amendment. No reading adds a cut, a selection or a way for a candidate to win, and
  none moves a date. Where two clauses of AM-19 conflict, or AM-19 names no rule for a case, the
  stricter reading is taken. Five readings say in words that they go beyond the text: readings 2, 5
  and 13 narrow a clause of item 2(b), reading 6 widens a record, and reading 19 adds how a void
  decision record is replaced.
- A refusal that no later input can lift is a STOP that a new amendment settles, with the results
  known then.
- A rejection is entered verbatim in the decision log on the day it arrives. It changes a reading
  only if it is recorded before the first KD run launches. The rejected reading is then settled by a
  new amendment before that launch.

State at amendment (as of the commit): no KD run has launched; no λ or α candidate, KD result, E4–E7
result or TEST result exists. The results known are those that AM-19's State block lists, and no
output of AM-18 item 1 exists. The selection code exists on a lane branch (lane/k2-kd-launch,
11afa15) and has run on synthetic run directories only. It implements these readings except readings
9, 10, 17, 18, 19 and 21, where this text differs from it or adds a step. The code and the runbook
are changed to match before the code is merged and pinned.

Terms. C is the instant at which a decision date ends (AM-19 Definitions). An attempt is one launch
line of a grid value in the launch log, with its run directory once it is launched. A value's
attempts are taken in the order of their launch lines; reading 12 makes that the order of their
launches.

1. Ended (item 2(h)). "Ended in a run_end record" means a run_end record with its checks passed. A
   run_end with a failed check is item 3(a)'s failed check, and item 3(a) governs its repeat.
2. What can cut (item 2(b)). Item 2(b) cuts a non-default candidate for "a refusal by the
   selection's checks", and it also makes a finished status final against a later fault or a missing
   file. A file that can change after C cannot serve both clauses, so this reading narrows the
   first.
   - Only checks on a run's run_meta and telemetry can make a candidate cut at its decision date.
   - A fault in its best.json file or its checkpoint (a file that is present and is unreadable, or
     disagrees with the run_end record) refuses the selection at any time and is never a cut.
   - A missing best.json or checkpoint changes nothing (item 2(b)). A file that is removed after it
     refused a selection is reported as a deviation.
3. On course (item 2(b)). The on-course test uses only the stopped attempt's own rows.
   - The remaining validations are the validation points (every multiple of the VAL interval, and
     the last iteration) that have no VAL row.
   - An attempt is not on course when an input of the formula is missing or is not a finite number:
     it has no train row or no VAL row; a row has no finite timestamp; an iter_seconds or
     val_seconds value is not finite; or an iteration is not an integer.
4. Timestamps (Definitions; item 2(b)). In a non-default attempt, a timestamp that steps backward is
   a fault only when it crosses C: a row earlier than C that follows, in file order, a row at or
   after C. That is a fault of the attempt's telemetry (reading 2). Every other backstep is counted
   and recorded. For an α run the test is made once the α decision date is derived (reading 10).
5. Identical recipe (item 2(b)). The candidates of a sweep share four values: num_workers, and the
   sha256 of the teacher's checkpoint, configuration and model configuration (DL-53). A difference
   among the finished and diverged candidates refuses the selection at any time. It is never
   attributed to one candidate and is never a cut. Item 2(b) does not say whose fault a difference
   is, so this reading narrows its "refusal by the selection's checks" for this check.
6. Launch log (Definitions).
   - The launch log covers every KD launch, not only a sweep candidate's. This widens the record;
     the schedule check needs it.
   - It holds launch lines (pushed before the launch), launched lines, not_launched lines and
     stopped lines.
   - A start is "not launched" when it wrote no run_meta row with mode real, whatever its return
     code. It is not a run: the attempt after it is not a repeat and needs no AM-8a report.
7. On-course repeat (items 2(b) and 2(h)).
   - The on-course exception is used once per value, by its first on-course stop. The repeat is
     read as a default candidate is, with no time limit: the value is finished if the repeat
     finishes and diverged if it diverges. A later stop, abort or failed check of the repeat is a
     cut.
   - While the repeat runs, the decision record lists it as "running (on-course repeat, item 2(b))"
     and is still written within item 2(h)'s 24 hours.
   - The record is not written before the repeat has launched and the stop has its stopped line. If
     that makes the record late, the delay is reported as a deviation from item 2(h).
   - The entry stays valid whatever status the repeat later reaches. The selection derives that
     status from the repeat's own rows.
8. The candidate table (item 2(e)). A cut candidate's GPU-hours run from its launch to its last row
   and are reported both up to C and in total. For a value with more than one attempt the table
   lists each attempt, and "its last iteration" is the largest over them.
9. Ends the same way (item 3(a)). An attempt ends the same way when an earlier attempt of the same
   value ended with the same (rule, cause), or when it and an earlier attempt both ended with a
   failed check. Attempts between the two change nothing, a stopped attempt included. An ending that
   differs from every earlier ending of the value gets its own single repeat.
10. The λ selection's commit day (item 2(a); Definitions, a record's timestamp).
    - D is the Asia/Manila day on which the commit that added the λ selection file reached the
      remote, on any ref. The α decision date is the later of its calendar date and D + 3 days.
    - Two records bound that instant: the latest telemetry timestamp the λ selection read, less 60
      seconds, and the launch time in the α default's first launched line, plus 60 seconds. If the
      upper bound's day + 3 days is no later than the calendar date, the calendar date stands and D
      is not needed. If both bounds fall on one day, that day is D.
    - Otherwise (the bounds fall on different days, or the α default has no launched line, so there
      is no upper bound) D comes from GitHub's activity record for the repository, saved verbatim
      and committed. D is the day of the earliest push, on any ref, of a commit that is or descends
      from the commit that added the file. The record must reach back past the lower bound, and that
      push must lie inside the bounds; otherwise the selection refuses.
    - A branch deletion pushes no commit and is not counted.
    - Whether each push after the lower bound carries the file is settled once, when the record is
      saved, and that list is committed with it. The launch gate and the selection use the list, and
      check it wherever the clone holds the pushed commit. A pushed commit that the remote no longer
      serves when the record is saved counts as carrying the file. The remote's answer is saved with
      the list, and the entry is named in the selection file and in Chapter 4.
    - No local clock is the record.
11. The default in the finished set (items 2(d) and 2(e)). The selection runs only on a finished set
    that contains the sweep's default candidate, and refuses a set without it. A diverged default is
    item 7's case.
12. Order of attempts (item 3(a)). A repeat launches after the attempt before it has ended. An
    attempt whose launch time is not later than the largest timestamp of the previous launched
    attempt refuses the selection; it is never a cut.
13. A non-finite row with no abort record (items 2(b) and 3(a)). The trainer flags a train row that
    holds a non-finite value, and a VAL row whose all-class mIoU is non-finite, just before it
    aborts. An attempt with such a row and no run_abort record after it ends with (rule, cause) =
    (non-finite row, abort record missing), whatever follows the row.
    - It is not a divergence: no valid abort record exists (AM-7a).
    - It is not treated as a stop either, because its own rows show why it ended. The on-course
      exception does not apply. This narrows item 2(b)'s "a stop that is not the trainer's own
      record".
    - It is repeated once under item 3(a).
14. A failed check at or after C (item 2(b)). A run_end with a failed check written at or after C
    gives the cut reason "aborted after the end of the date".
15. Stopped early with no row (item 2(h)). For "stopped early, unexplained", an attempt with no row
    is measured from its launch time.
16. The default's abort (items 2(c), 2(d), 2(g) and 3(a)). While the latest attempt of a default
    candidate is one that ended in an abort or a failed check, the selection refuses, on item 2(g)'s
    α-cut path too. The default is repeated under item 3(a). From the repeat's launch, its status is
    the default's (item 2(c)).
17. Ending the same way before C (items 2(b), 3(a) and 3(b)).
    - When a non-default value's latest attempt ends the same way (reading 9), the value is not
      repeated again.
    - Item 3(a) says that it "is cut", and item 3(b) allows a cut only at a decision date. So before
      C the selection waits for C (exit 3).
    - At C the value is cut, with the reason "aborted (rule, cause)".
18. Refusal before waiting (items 2(c) and 2(h)).
    - Before C, the selection gives every refusal that the complete launch log would also give
      before it waits for a missing record.
    - It waits instead of refusing only while an earlier attempt of a value is incomplete and could
      still make that value's latest ending its second same ending (readings 9 and 17).
19. A decision record and later launch lines (items 2(g) and 2(h)).
    - Item 2(h) sets a deadline for the record, and it lets the default's entry read "running (item
      2(d))", so the record may be written while the default runs. Both stand. The 24 hours count
      from the later of the end of the decision date and the default's last ending: its run_end with
      its checks passed, or its valid divergence record.
    - The record states the launch log it was written from (its line count and sha256), and item
      2(h)'s directory checks compare the record with those lines. A launch line of the default
      that is added later does not void the record: the selection derives the default's status and
      directories when it runs (item 2(h)), and it checks them against the launch log.
    - A launch line of a non-default value of the same sweep that is added after the record refuses
      the selection.
    - The record's decision date and instant must equal the derived ones. The way the α date was
      derived (reading 10) may differ once the α default has launched, as long as the date is the
      same.
    - AM-19 has no rule for a record that the selection's checks refuse for another reason. Such a
      record is void. It is kept and never edited. A corrected record is written once, to a new
      file, after a written fault report in AM-8a's form, and both sha256 values are entered in the
      decision log. This adds a step to item 2(h).
20. A launched attempt without its run directory (items 2(b) and 2(h)). A launched attempt whose run
    directory is not supplied is never "never launched" and never a cut. Before C the selection
    waits; from C it refuses. The same holds for a launch line that has neither a launched nor a
    not_launched line.
21. The end of a decision date (Definitions; items 2(e) and 2(h)). The selection and the record
    writer take the present time from the machine that runs them. Before a selection with a cut, and
    before a record is written, that machine's offset from a network time source is recorded; an
    offset above 60 seconds is a STOP. A decision record, or a selection file with a cut, whose
    commit reached the remote before C is void.
22. Disclosure. Chapter 4 lists these readings with AM-19 and names the five that go beyond its
    text.

## AM-22 — Early TEST freeze once every registered run is settled, and a launch cutoff for cuttable runs (amends AM-19 items 1(a), 1(c), 1(d) and 3(b) under Schedule T; extends AM-16's cut rule, AM-17 item 9, AM-18 items 2(c), 7(a) and 7(b), and AM-19 items 3(c), 3(d), 4(c), 6(a), 8 and 9)

Dated 2026-10-17. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation, 2026-10-14; a Tier F check run from am22v5_am23v4_check_prompt_20261014.md (sha256 f0e34c8f911df7ff14d56d0e19f32ad88b39f030df7f4fe250380787f32d38dd), and its confirmation run from am22v6_am23v5_confirm_prompt_20261014.md (sha256 fec13d3bfdbfcb809cfa503d99424f9af94cee262760af8772cad7d64de06cca); DL-126).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, under Schedule T, which is in force
  (DL-70). Under Schedule R nothing here applies. Approval gates nothing here. If the commit
  reaches the remote after the end of 2026-10-17, the cutoff date and the ceiling of item 2(a)
  move later by the number of days from 2026-10-17 to the day the commit reaches the remote, and
  item 2(e)'s figures are restated in the commit; no other date moves.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens
  a freeze already made, a cut already made or a TEST evaluation.
- This is the new amendment that AM-19 item 1(b) requires to change the schedule in force after the
  first KD run. It changes no decision date (AM-19 item 1(b), last clause).

State at amendment (as of the commit). The text was fixed on 2026-10-14 (v6, sha256
26c1231ab5f55221974882342d2b10de7ccba7d3981c3ed303d1c048bd6a6c69), after every
entry below not marked ‡ was known. The entries marked ‡ became known after that and before the
commit on 2026-10-17; no numbered item was changed for them.
- **Schedule and λ.** Schedule T is in force (DL-70). The λ sweep is complete and selected: λ = 0.5
  (DL-108, DL-109). Best VAL all-class mIoU by λ (reports/derived/lambda_selection.json at 2919936):
  - 0.25 → 0.3795648515224457;
  - 0.5 → 0.38749080896377563;
  - 1 → 0.37515392899513245;
  - 2 → 0.36609214544296265;
  - 4 → 0.3443554639816284.

  The α decision date is 2026-10-22 (DL-109).
- **The α sweep and E2 seeds 43 and 44 are complete** (DL-120), at the code pin 8487551 (DL-116),
  λ 0.5. Best VAL all-class mIoU (each run's best.json, MEASURED at copy-back):
  - α 25: 0.36337557435035706 (iteration 76000);
  - α 50: 0.323774516582489 (56000);
  - α 100: 0.31717488169670105 (80000);
  - E2 seed 43: 0.3716566562652588 (72000);
  - E2 seed 44: 0.3703170716762543 (48000).

  The α selection of record is α = 25, a boundary result (AM-16 item 2): reports/derived/
  alpha_selection.json at a1a4512 (DL-121). E3 seed 42 is the α 25 run.
- ‡ **Wave 3** launched on 2026-10-14 at the code pin 8487551 (the KD launch log at 31e12c4, lines
  24–26). E3 seeds 43 and 44 at α 25 are complete (run_end at 2026-10-15T17:09:50Z and 17:13:56Z,
  that is 2026-10-16 at 01:09 and 01:13 +08:00). Best VAL all-class mIoU (each run's best.json):
  seed 43 0.3819650709629059 (iteration 72000); seed 44 0.35045793652534485 (60000). E2 seed 42 at
  160,000 iterations ended on 2026-10-17 at 05:04:03 +08:00 with RESULT: PASS; best VAL all-class
  mIoU 0.38838109374046326 (iteration 116000).
- ‡ **E1 seed 42 at 160,000 iterations** launched on 2026-10-16 at 09:20:02Z (its run_meta row), at
  the code pin 8487551; it is running.
- **Arm teachers (AM-18 item 2).** R1 is complete (DL-118): its M12 selection is iteration 20000,
  mIoU_full 0.38849183917045593. R2 is complete (DL-122): its M12 selection is iteration 24000,
  mIoU_full 0.3971906304359436. ‡ Both go rules (AM-18 item 5) were evaluated on 2026-10-16
  (DL-123): R1 go (DL-124) and R2 go (DL-125). No E3-X has launched.
- **AM-18 item 1's outputs of record:**
  - F = 0.005870938034469149: item 6(a)'s lower branch, so no K8 arm and no correction (DL-96);
  - margin_dedup = 0.02401683637538049: "recorded, no change" (DL-97);
  - the other item 1 records (DL-90 to DL-98).
- AM-18 was approved in writing, as reported (DL-101).
- The item 3 arms' code is pinned in one commit, the arms pin P_K (572ab22, DL-115), made on
  2026-10-12, before E3 seed 42's α selection exists (AM-18 item 7(a)).
- Also known: everything that AM-19's and AM-21's State blocks list, and the DL-27 band,
  0.015621041685101825 (DL-99). L-AM17B-FG is merged (44c05dc, merged b4e9c57; DL-33). ‡ Lane Q2
  is merged at 2b3b556, the QAT pin.
- ‡ **The U4 pilot** (AM-4a item 3: E5 seed 42 at clip 1.0 and at clip 5.0) launched on 2026-10-16
  at the QAT pin 2b3b556. Both runs are complete and finite, 15 of 15 epochs. Block B on the laptop
  selected epoch 08 at clip 1.0 (converted VAL all-class mIoU 0.33294206857681274). Clip 5.0's first
  record scoring stopped after epoch 7 on a host fault, so its record conversion and scoring are
  being re-made once in a new evaluation directory (AM-8a; AM-21 item 2(c); the fault report
  reports/pilot_blockb_fault_20261017.md). No clip value of record and no winner record exist at the
  commit. No other E5 result, and no E4, E6 or E7 result, exists. TEST has not been evaluated.
- **Lanes not yet IMPLEMENTED that the TEST unlock waits for:** the lanes of the current plan's lane
  line, as it reads after this commit, that it does not mark done (none of lane Q2's, ‡ merged at
  2b3b556), each with its status at the commit:
  - L-CKPT-GUARD's Q-part and L-AM16-CALIB (lane LQP): Phase B done and checked, merge pending;
  - L-LAT-THREADS and L-RESIDUAL-SHA's efficiency half (lane LEFF; its corruption half is carried by
    L-CORR): plan, in its Tier F audit;
  - L-AM16-ARM, which serves only the ARM latency measurement (item 1(g)): planned as lane LEFF's
    third Phase B part, built only on spare capacity (DL-130);
  - L-AM3: Phase B (B-1, the trigger); ‡ L-FQOFF, carried with it: plan;
  - L-AM8 and the L-AM6 entry point (lane LREP): Phase B;
  - L-AM16-SEV with L-CORR: Phase B, its first part done and checked, merge pending;
  - the TEST-manifest lane: Phase B;
  - AM-23's quantization lane (L-AM23Q: E2 sources and the arm parents of E6-X): Phase B (B-1, the
    E6-X condition tool).

  The SegNeXt-L arm's lanes (AM-17 item 11) are not built (DL-129: the group's review of
  2026-10-14 recorded that none will be built).
- **Cuttable runs blocked only by a pod or a card** at the commit:
  - E3 at 160,000 iterations, A and F: since 2026-10-14, when the α selection of record was
    committed (DL-121);
  - G, which depends on no sweep (AM-17b item 1(f)): since 2026-10-10, when the first KD pod's smoke
    passed and the λ wave launched (DL-54, DL-106);
  - W (E3-flip): since 2026-10-14 (DL-121); its pod smoke and AM-19 item 3(b)'s arithmetic are
    entered on its card before it launches (DL-114);
  - ‡ E3-R1 and E3-R2: since 2026-10-17, when their go-rule records were committed (DL-124,
    DL-125).

  ‡ None of them had launched by the commit. The RunPod balance is funded just in time, with a
  top-up on 2026-10-17 sized from the kits then ready, and each kit was finished only once its
  inputs existed. They launch as cards free, in the card order of AM-19 item 1(e). E5 and E6 at
  seeds 43 and 44 are not in this list: they wait for the pilot's winner record, which follows clip
  5.0's re-made record scoring (AM-8a).
- **N** (item 2(f)) is 6 cards. The group set it at its review of 2026-10-14 from the workload of
  the registered runs still to run, and from no score (DL-128).
- **How the dates below were set.** From the KD runs' measured pace: about 28 h per 80,000-iteration
  KD run with validations, so about 57 h for a 160,000-iteration control (INFERRED from their
  telemetry). And from the manuscript due 2026-11-17. No score set them, and no condition below
  reads a score.

No test is added to the Holm family. No test, threshold, family member, grid, tie rule, seed, recipe,
decision date, never-cut item, cut order, launch order or teacher of record changes.

Definitions used below (AM-19's Definitions otherwise apply):
- **Registered runs.** Every training run that AM-1 to AM-21 register, at the seeds they name:
  - the never-cut runs of AM-17 item 9, as AM-19 item 4 reads them (with the two U4 pilot runs,
    whose winner is E5 seed 42, AM-4a);
  - every cuttable training run in the cut orders of AM-16, AM-17 item 9, AM-17b item 3, AM-18 item
    7(b) and AM-19 item 7(b).

  Excluded are runs that a registered branch has ruled out or that a record shows cannot exist:
  - K8 (DL-96);
  - B-avg, with E3-avg (DL-66: not executable);
  - E3-X for an arm teacher whose go rule gives no-go or that is reported as not evaluable (AM-18
    item 5), and the SegNeXt-L KD run when AM-17 item 11(b) gives no-go (AM-18 item 4);
  - E6-KD unless AM-3 triggers it.

  Derived artifacts (AM-19 Definitions), among them E4, E7 at every seed, E7-X and E7-flip, are not
  runs. The ARM latency measurement (AM-16) is not a registered run here (item 1(g)). The table at
  the end is informative; the registering amendments govern.
- **Settled.** A registered run is settled at a date when, by the end of that date, it is complete
  (AM-19 Definitions) or it is entered in the decision log as superseded (AM-19 item 7(d)). A
  cuttable registered run is also settled when it is so entered in one of these ways:
  - diverged;
  - "aborted (rule, cause)" (AM-19 item 3(a));
  - cut by a rule other than the freeze (AM-19 item 3(b), points 2 to 4, or item 2 below);
  - "not run: parent cut" or "not run: parent diverged" (AM-19 item 4(a)).

  A never-cut registered run is settled in no other way, unless the new amendment that settles its
  STOP says so (below). If AM-7's full consequence fires, the rerun runs are registered runs in the
  classes AM-19 item 7(b) gives them.

  A run whose record is a STOP that a new amendment settles is not settled until that amendment's
  commit reaches the remote; the amendment states how the run is settled, and a run it registers in
  that run's place is a registered run in the class it names. A default candidate's divergence is
  not such a STOP: AM-19 item 7 pre-sets its consequence, the diverged run is settled once it is
  entered as superseded (AM-19 item 7(d)), and the rerun runs are registered runs as stated above.
  Such STOPs are:
  - a default candidate, or a seed-42 QAT run, recorded as "aborted (rule, cause)" (AM-19 item
    3(a); AM-21 item 1(g));
  - E6-KD so recorded (a reading AM-19's header leaves to a new amendment);
  - a refusal that no later input can lift (AM-19a header).

  A run that stays complete under AM-21 item 2(b) is settled. The halts of AM-21 items 2(b) and
  3(c) hold condition 1 of item 1(a) through the never-cut runs that cannot launch (E6 seed 42; E5
  seed 42 as the winner), and they hold condition 2.

  A run that is launched and not complete, not launched (ready or not), or waiting for a repeat
  (AM-19 item 3(a)) is not settled. Under item 1 every never-cut run that is not superseded is
  complete at D, so AM-19 item 1(d) has nothing to move; it applies under item 1(f) only.

1. Early freeze (amends AM-19 items 1(a), 1(c) and 1(d) under Schedule T).
   (a) **The trigger date.** D is the first date, no later than 2026-11-02, at whose end all of
       these hold:
       1. every registered run is settled;
       2. AM-3's E6-KD trigger has been evaluated on E6 seed 42's converted-model VAL score and
          entered in the decision log, and, if it fired, E6-KD is settled. E6 seed 42's derived
          artifacts are made, and the trigger evaluated and entered, by the end of the second day
          after the day E6 seed 42 is complete; a later entry is a deviation, reported in Chapter
          4, and changes nothing else. If E6 seed 42 is entered as "non-finite: no model" (AM-21
          item 2(b)), this condition holds only once the new amendment that AM-21 item 2(b)
          requires has been committed and what it settles about the trigger and E6-KD is done;
       3. every derived artifact that AM-19's Definitions require before the freeze has been made
          (those of E6 seed 42);
       4. every lane that serves a run or a quantity in TEST is IMPLEMENTED, or entered as not
          required (AM-19 item 3(d));
       5. the TEST-day manifest is drafted with every entry that AM-17 item 9 and AM-19 items 1(c),
          3(d) and 4(c) require at the freeze, the evaluator commit among them, and its validator
          passes on it.

       Each condition reads records only: statuses, dates, hashes, merge records, the trigger's
       entry and the validator's verdict. Condition 1 reads an arm's go-rule entry (AM-18 item 5;
       AM-17 item 11(b)) as a record, not its values, and no other score enters any condition.
       Condition 2 reads that the AM-3 trigger was evaluated, not its value.
   (b) **The freeze.** The TEST manifest is frozen at the end of the day after D. That date
       replaces 2026-11-03 in every sense AM-19 item 1(c) gives "the freeze":
       - "the original freeze date" in every cut rule, and in AM-19 item 3(b)'s arithmetic from the
         freeze entry's commit;
       - "complete at the original freeze date" in AM-19 items 3(d) and 6(a), and "complete at the
         freeze" in AM-19 item 4(c);
       - the freeze of "no run is added to TEST after the freeze" and of "frozen at the freeze date";
       - the freeze of AM-17 item 9, AM-17b item 3 and AM-18 items 2(c) and 7.

       The decision-log entry of the freeze lists each condition of (a) with the record that meets
       it and that record's date. Its commit reaches the remote before the end of the freeze date.
   (c) **Before the freeze entry exists.** "The original freeze date" in AM-19 item 3(b)'s
       arithmetic is 2026-11-03.
   (d) **No discretion.** Nobody delays a freeze that (a) and (b) give, and nobody brings one
       forward. Runs are cut only by the rules of AM-19 item 3(b) and item 2 below.
   (e) **TEST.** The single TEST evaluation takes place after the freeze, once its unchanged unlock
       gate is met, and no later than 2026-11-08 (AM-19 item 1(a)).
   (f) **Fallback.** If (a) has given no D by the end of 2026-11-02, AM-19 applies as committed,
       with item 2's cuts standing and with item 2's point in AM-19 item 3(b): the freeze is
       2026-11-03, the cut list is fixed there, the unlock gate is unchanged, and AM-19 item 1(d)
       moves the freeze for a never-cut run that is not complete then. Conditions 2 to 5 of (a)
       then bind nothing before the freeze.
   (g) **ARM latency.** The ARM latency measurement (AM-16 item 7) neither holds the trigger nor
       falls under item 2, and condition 4 of (a) does not read L-AM16-ARM, the lane that serves
       only that measurement. If the measurement is not complete at the freeze, it is cut there
       (AM-19 item 3(b), first point), and L-AM16-ARM is then entered as not required (AM-19 item
       3(d)).
   (h) **Unchanged:**
       - derived artifacts follow AM-19 item 4(c);
       - no run is added to TEST after the freeze;
       - TEST is evaluated once, never split or repeated;
       - the analysis does not change;
       - if the TEST date moves past 2026-11-17, the manuscript is submitted without final TEST
         results and says so (AM-19 item 1(d)).

2. Launch cutoff for cuttable runs (extends AM-19 item 3(b)).
   (a) A cuttable registered run that has not launched (AM-19 Definitions) by the end of its cutoff
       date is cut on that date. Its cutoff date is 2026-10-20, or, for a run whose launch waits
       for a record that a registered rule writes, the later of 2026-10-20 and the end of the
       second day after the day on which the last such record is committed or written, and in no
       case later than 2026-10-29. Those records are: the α selection file or the α-cut decision
       record (AM-19 item 2(g)); the run's parent's end-of-run record (AM-19 Definitions; item 4);
       R1's end-of-run record, for R2 (AM-18 item 7(a)); the pilot's winner record (AM-21 item 3);
       and, for an arm's KD run, its arm teacher's selection record (M12). Code merged and pinned,
       a pod and a card do not move the cutoff. A teacher fine-tune, whose trainer writes no
       run_meta row, is launched when its launcher's launch record exists (for R1 and R2,
       teacher_arm_launch_provenance.json, written by scripts/launch_teacher_arm.py, with
       "launch": true), at the recorded_utc that record gives; the SegNeXt-L lane names its launch
       record before L launches. Its decision-log entry
       (AM-19 item 3(c)) is made on the day after its cutoff date, from the timestamps that meet
       that date; it states why it was not launched (a gate not met, code not merged, no card) and
       since when, as for a run cut at the freeze, and for an AM-18 arm or the AM-17 item 11 arm
       it is the arm's "not launched" record (AM-18 item 7(a)). AM-19 item 3(b)'s list of cuts
       gains this point.
   (b) A repeat under AM-19 item 3(a) or AM-8a of a run launched before its cutoff date is not a
       launch under (a). It launches on the first card AM-19 item 1(e) gives it, subject to AM-19
       item 3(b)'s arithmetic. A repeat of a cuttable run that has not launched by the end of the
       third day after the day of the last row the attempt before it wrote is cut on that date,
       with (a)'s entry; the attempt's VAL rows are reported under AM-19 item 3(c). For a teacher
       fine-tune, whose scalar rows carry no wall-clock time, that day is the day of the last
       time-stamped line its trainer wrote to its training log, read as UTC (its lines carry
       "MM/DD HH:MM:SS" from the pod's UTC clock, with no year; the year is 2026); if there is
       none, it is the day its stop is entered in the decision log, which is done on the day the
       stop is found. This does not apply to a sweep candidate's on-course repeat (AM-19 item 2(b);
       AM-19a reading 7).
   (c) A cuttable run whose parent is still running at its cutoff date, the ceiling of (a) having
       been reached, is not exempt. If it has not launched by then, it is cut under (a), and its
       parent is unaffected.
   (d) Never-cut runs have no cutoff. The cutoff cuts every affected run on its cutoff date, at
       once. It is not a card choice, so the cut order is not consulted; cards are given under
       (f).
   (e) **Reason.** A cuttable run that never launches would otherwise keep item 1(a)1 from holding
       until 2026-11-02. With the cutoff, every cuttable run that launches can finish well before
       2026-11-02: the longest, a 160,000-iteration control, takes about 57 h (INFERRED from the KD
       runs' measured pace). The extension in (a) leaves the same margin after a late selection or
       parent, and its ceiling keeps the longest run inside 2026-11-02. No date of the freeze is
       estimated here: D follows item 1(a) only.
   (f) **Cards.** At the commit the group enters in the decision log N, the number of cards it keeps
       for registered runs until every cuttable registered run is settled. On any day on which fewer
       than N cards hold registered runs, it rents a card for each waiting run whose every gate
       other than a pod and a card is met, up to N, in the order of AM-19 item 1(e). It never
       lowers N. A cut entry under (a) gives "no card" only if, on every day on which the run's
       every other gate was met, N cards held registered runs, or the provider's dated evidence
       shows that no card could be rented. Any other case is a deviation from AM-19 item 1(e),
       reported in Chapter 4; it does not undo the cut.

3. Relation to the registered rules.
   - **Unchanged:** the planning dates of AM-19 item 1(a) (2026-10-26 and 2026-10-30, which stand
     as planning dates; under item 1 the manifest is drafted before D, condition 5), the λ and α
     decision dates, the never-cut list, the cut order, the launch order and the card rules of
     AM-19 item 1(e) as item 2(f) extends them, the single TEST evaluation, and the MVA 2027
     clause with its date.
   - **AM-19 item 8's list of narrowed gates gains three:**
     - the freeze may come before 2026-11-03 (item 1);
     - a cuttable run that has not launched by its cutoff date is cut then (item 2(a));
     - a repeat of a cuttable run that has not launched within three days is cut then (item 2(b)).

     Only scope flexes; no test, threshold or recipe is relaxed.
   - **Reason for item 1.** AM-19 item 3(d) puts in the manifest every run complete at the original
     freeze date. Under AM-19, then, the manifest cannot freeze before 2026-11-03, even when every
     registered run is settled earlier. Item 1 lets the freeze follow as soon as the runs are
     settled and the harness is final. Chapters 4 and 5 then get final TEST results earlier,
     before the manuscript due 2026-11-17.

4. Disclosure (extends AM-19 item 9). Chapter 4 states:
   - the freeze date, and whether it came from item 1 or from item 1(f)'s fallback;
   - for item 1, each condition's record and its date;
   - every launch-cutoff cut, with its reason;
   - that this amendment was written after the results its State block lists were known, and that
     no condition of items 1 and 2 reads a score beyond the registered rules it names (AM-18 item
     5; AM-3), and that item 2's dates were set then, from the measured pace and the manuscript
     date;
   - item 2(f)'s N and, for every cuttable run that was blocked only by a pod or a card and was not
     launched, the date it became so and the cards held on each day it waited;
   - the ARM latency measurement's status at the freeze (item 1(g)), and each lane entered as not
     required, with its cut entries.

Code:
- **The TEST-manifest lane** implements item 1(a)'s check, in the manifest's validator or a script
  beside it. The check reads the decision log, the merge records and the runs' records, and prints
  for each condition either the record that meets it or what is missing.
  - The lane also implements the freeze entry's fields and item 2's cut entries.
  - Until the lane is IMPLEMENTED, conditions 4 and 5 cannot hold, so no early freeze can occur.
- Item 2's cuts need no code beyond their decision-log entries.

Informative table: registered runs at the commit (the registering amendments govern; the
commit restates each status; ‡ marks a status known only after the text was fixed):

| Run | Class | Status at the commit |
|---|---|---|
| E1 seed 42 | never cut | complete |
| E1 seeds 43, 44 | in no cut order (AM-17 item 9's never-cut list names seed-42 runs) | complete |
| λ sweep: E2 seed 42 at λ 1, 0.25, 2, 4 | sweep candidates (AM-19 item 2) | complete (DL-108) |
| E2 seed 42 (λ 0.5, the λ winner) | never cut | complete |
| α sweep: E3 seed 42 at α 50, 25, 100 (the winner is E3 seed 42) | α 50 is never stopped (AM-19 item 2(d)); α 25 and 100 are cut only at the decision date (AM-19 item 2) | complete (DL-120); α = 25 selected (DL-121) |
| U4 pilot: two E5 seed-42 runs (the winner is E5 seed 42) | never cut | ‡ complete (both runs finite, 15 of 15 epochs); clip 5.0's record scoring being re-made (AM-8a); no winner record yet |
| E6 seed 42 | never cut | ‡ not launched; waits for the pilot's winner record (lane Q2 merged at 2b3b556) |
| E6-KD seed 42 | never cut, if AM-3 triggers | not evaluated (E6 seed 42 is not complete) |
| E2 seeds 43, 44 | cuttable (AM-16 order) | complete (DL-120) |
| E3 seeds 43, 44 | cuttable | ‡ complete (wave 3; best VAL 0.3819650709629059 and 0.35045793652534485) |
| E5 and E6, seeds 43 and 44 | cuttable | ‡ not launched; waits for the pilot's winner record (E3 seeds 43 and 44 complete) |
| E1, E2, E3 at 160,000 iterations (AM-16 item 3) | cuttable | ‡ E2 complete (2026-10-17; best 0.38838109374046326 at iteration 116000); E1 launched 2026-10-16, running; E3 not launched |
| A (the CWD-only arm, AM-17 item 7), F and G (AM-17b) | cuttable | not launched |
| SegNeXt-L arm, teacher and KD run (AM-17 item 11) | cuttable | lane not built (DL-129) |
| R1: teacher, then E3-R1 if go | cuttable | teacher complete (DL-118); ‡ go (DL-124); E3-R1 not launched |
| R2: teacher, then E3-R2 if go | cuttable | teacher complete (DL-122); ‡ go (DL-125); E3-R2 not launched |
| W: E3-flip | cuttable | not launched (α = 25 selected, DL-121) |
| Rerun E1 seeds 43, 44 (AM-19 item 7(b)) | cuttable, only if AM-7's full consequence fires | none |
| E6-R2 and E6-R1, QAT of E3-R2 and E3-R1, each only if its E3-X beats E3 seed 42 on VAL (AM-23 item 3) | cuttable, first in every cut order (E6-R2, then E6-R1) | not launched; no E3-X exists |
| E6-E2, QAT of E2 seed 42 (AM-23 item 1) | cuttable, next in every cut order (after E6-R2 and E6-R1) | not launched; AM-23's lane not merged |
| K8 | — | ruled out (DL-96) |
| B-avg with E3-avg | — | not executable (DL-66) |

## AM-23 — Descriptive quantizations of E2 seed 42 (E6-E2 and E7-E2) and of the arms' KD runs (E6-X) (amends AM-18 item 3(a), AM-21 items 1(g) and 2(b) and the seed-42 QAT STOP of AM-22's Definitions for its own runs, and AM-19 item 4(c) for E7-E2; extends AM-4a, AM-10, AM-16 item 4, AM-17b item 4, AM-18 items 3(d), 7(b) and 8(c), AM-19 items 3(d) and 4, and AM-22's Definitions and items 1(a) and 2(a); amends no registered run)

Dated 2026-10-17. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation, 2026-10-14; a Tier F check run from am22v5_am23v4_check_prompt_20261014.md (sha256 f0e34c8f911df7ff14d56d0e19f32ad88b39f030df7f4fe250380787f32d38dd), and its confirmation run from am22v6_am23v5_confirm_prompt_20261014.md (sha256 fec13d3bfdbfcb809cfa503d99424f9af94cee262760af8772cad7d64de06cca); DL-127).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote. It is committed with AM-22 or after it,
  and it uses AM-22's terms. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens
  a run already launched or a TEST evaluation.
- **Written after results.** This amendment was written after the λ and α selections, the α
  sweep's VAL scores and the arm teachers' in-training selections were known (State), and before
  any arm teacher's go rule was evaluated or any E3-X existed. It adds descriptive quantities only.

State at amendment (as of the commit). The text was fixed on 2026-10-14 (v6, sha256
c6fafec1538fe2a59d91248979108c36bde72540937d26ed6d6183e66b0aa231), after every
entry below not marked ‡ was known. The entries marked ‡ became known after that and before the
commit on 2026-10-17; no numbered item was changed for them.
- The λ selection: λ = 0.5; E2 seed 42 = run e2_s42_lambda0.5_80k_a1, best VAL all-class mIoU
  0.38749080896377563, checkpoint sha256
  73dbc32dfc988124a9b81df24abd97c526f927ac2b094996411d174e89d32f06 (DL-109). E2 seeds 43 and 44
  are complete, best VAL 0.3716566562652588 and 0.3703170716762543 (DL-120); everything AM-22's
  State lists is also known (its ‡ entries as marked there).
- The α selection: α = 25, a boundary result; E3 seed 42 = run e3_s42_lambda0.5_alpha25_80k_a1,
  best VAL 0.36337557435035706 (reports/derived/alpha_selection.json at a1a4512, DL-121). E1 seed
  42's VAL is 0.36314016580581665 (DL-17).
- Arm teachers (AM-18 item 2): R1 is complete (DL-118), its M12 selection iteration 20000, mIoU_full
  0.38849183917045593; R2 is complete (DL-122), its M12 selection iteration 24000, mIoU_full
  0.3971906304359436. ‡ Both go rules (AM-18 item 5) were evaluated on 2026-10-16 (DL-123): R1 go
  (DL-124) and R2 go (DL-125). No E3-X has launched.
- ‡ The U4 pilot launched on 2026-10-16 at 2b3b556 and is complete: clip 5.0's record scoring is
  being re-made (AM-8a), so no clip value of record and no winner record exist at the commit. No
  other E5 result, and no E4, E6 or E7 result, exists. TEST has not been evaluated.
- The quantization code routes E6 and E7 to an E3 source only (src/quant/stages.py), and its E3
  source loader refuses a checkpoint whose stage is not E3 (src/quant/checkpoint.py), at 2b6000e and
  on lane/q2-qat at c19c0c2. At seed 42, E6's parent check accepts only the α winner's run
  (src/quant/qat.py, e6_parent_binding, on lane/q2-qat at c19c0c2), and an arm's KD run is an E3 row
  whose run_meta names its arm (src/training/train_distill.py at a1a4512). ‡ Lane Q2 (the QAT
  code) is merged at 2b3b556, where all of this still holds. So every quantity below needs code
  (item 4).

No test is added to the Holm family. No test, threshold, family member, grid, tie rule, seed, recipe,
decision date, never-cut item, cut order of a registered run, launch order or teacher of record
changes. E6 and E7 of record stay built from E3 at every seed (AM-15; AM-19 item 4(a)), and the
non-inferiority check is unchanged.

1. **E6-E2.** QAT of E2 seed 42's best.json checkpoint (the λ winner of record), at seed 42 only:
   AM-4a item 1's recipe, AM-4a item 2's selection as AM-21 amends it, AM-21 items 1(a) to 1(f), 2,
   4 and 5, and the U4 pilot's clip value of record (AM-4a item 3). Only the parent differs from E6
   seed 42.
   - It is a cuttable registered run, and a registered run of AM-22's Definitions, which this
     amendment extends to it. It is cut before every AM-18 arm, after item 3's E6-X runs (item
     3(d)).
   - Card priority: AM-19 item 1(e), in which only item 3's E6-X runs come after it among the
     cuttable runs (the reverse of the cut order). No other gate is added.
   - Its launch waits for the pilot's winner record (AM-21 item 3), a record a registered rule
     writes, so AM-22 item 2(a)'s extension applies to its cutoff date. If the pilot has no winner
     (AM-21 item 3(c)), it waits as every later QAT run does, and AM-22 item 2(a)'s ceiling applies.
   - AM-21 item 1(g) does not apply. If AM-19 item 3(a) records E6-E2 as "aborted (rule, cause)",
     that record settles it as a cuttable run (AM-22 Definitions); it is not a STOP. If no epoch is
     convertible (AM-21 item 2(b)), it is entered as "non-finite: no model", stays complete and
     settled, and every quantity that needs its model is reported as not evaluable; no new
     amendment is required.
   - It is descriptive: never a parent, not in the Holm family, not in the robustness or efficiency
     analyses, no seeds 43/44.
2. **E7-E2.** PTQ of E2 seed 42's best.json checkpoint with the AM-10 calibration list of record
   (calibration pass only). It is a derived artifact (AM-19 Definitions) of a complete parent, not a
   run (AM-22 Definitions), and follows AM-19 item 4(c), except as item 4 says.
3. **E6-X** (amends AM-18 item 3(a)'s "no E4/E5/E6-X" for E6 only).
   (a) **The run.** For each arm teacher X ∈ {R1, R2}, E6-X is the QAT of E3-X's best.json
       checkpoint, at seed 42 only, with E6-E2's recipe (item 1). Only the parent differs from E6
       seed 42. B-avg has no E3-avg (DL-66), so no E6-avg exists. AM-18 item 3(a)'s other
       exclusions stand: no E2-X, E4-X or E5-X, no seeds 43/44, no robustness or efficiency scoring.
   (b) **Condition.** E6-X runs only if E3-X is complete (AM-19 Definitions) and the best VAL
       all-class mIoU that its best.json records is greater than E3 seed 42's,
       0.36337557435035706 (State). The outcome (yes or no, with that value, the sha256 of the
       checkpoint best.json names, and best.json's sha256) is entered in the decision log once
       E3-X is complete, by the end of the following day, and before E6-X launches. The outcome
       follows from that value alone; an entry whose verdict disagrees with its value is void and
       is corrected in a new entry before any launch. A "no" rules E6-X out. If E3-X is cut or
       diverges, E6-X is "not run: parent cut" or "not run: parent diverged" (AM-19 item 4(a)).
   (c) **AM-22.** E6-X is a cuttable registered run, and a registered run of AM-22's Definitions,
       which this amendment extends to it. It is excluded there, as a run a registered branch has
       ruled out, when E3-X is excluded and when its condition gives "no". Condition 1 of AM-22
       item 1(a) reads the condition's entry as a record, not its value, as it reads an arm's
       go-rule entry. Its launch waits for E3-X's end-of-run record and the pilot's winner record,
       both of which AM-22 item 2(a) lists, so its extension applies to E6-X's cutoff date; the
       condition's entry is not such a record and moves no cutoff.
   (d) **Cut order and cards.** The runs of this amendment are first in every cut order, first to
       last: E6-R2, E6-R1, E6-E2. AM-17b item 4 cuts an arm registered later before every arm listed
       there, AM-18's arms are cut first under that rule (AM-18 item 7(b)), and these runs,
       registered later, are cut before them; E6-X follows AM-18 item 7(b)'s order of the arms.
       Card priority: AM-19 item 1(e), the reverse of that order. No other gate is added.
   (e) **As for E6-E2** (item 1): AM-21 item 1(g) does not apply, an "aborted (rule, cause)" record
       settles E6-X as a cuttable run, and AM-21 item 2(b)'s entry needs no new amendment. E6-X is
       registered here, not under AM-18 item 3, so AM-18 item 7(a)'s rule that the item 3 arms'
       code is pinned before E3 seed 42's α selection does not reach it: it trains with the QAT code
       of record, and its only new training code is item 4's E6-X stages with their parent check.
   (f) It is descriptive: never a parent, not in the Holm family, not in the robustness or
       efficiency analyses. E6 and E7 of record stay built only from E3 (AM-18 item 3(d)).
   (g) **Reason.** The group set the condition on 2026-10-14, before any E3-X existed, to limit
       cost: a QAT run is made only for an arm whose KD run beats E3 on VAL. It takes up the QAT of
       arm students that the AM-18 vote deferred (DL-66), under AM-17b item 4 and AM-18 item 10,
       with the arm teachers' M12 results known (item 7).
4. **Code.** A lane adds the two stages with E2 as the source stage, an E2 source loader (E2's
   checkpoint carries no projection; asserted on load, as AM-4a item 5), the parent check for an
   E2 run directory, the E6-X stages (E6-R1 and E6-R2), and the entries of all four in the
   evaluation artifacts and the TEST manifest. An E6-X stage's parent check accepts only seed 42
   and only the run directory of E3-X for the same X (named by its run_meta's arm, with
   parent_of_e4_e7 false), and refuses one whose best.json VAL is not above item 3(b)'s value or
   whose best.json sha256 is not the one item 3(b)'s entry records. E6's parent check is
   unchanged: at seed 42 it accepts only the α winner's run. The lane's merge does not move any
   cutoff (AM-22 item 2(a)). If the lane is not merged by the end of a run's cutoff date, that run
   is cut then with reason "code not merged"; for E6-E2, E7-E2 is entered in the decision log as
   "not made: code not merged" in the same entry (AM-22 item 2(a)). That entry is E7-E2's record
   and counts as a cut quantity under AM-19 item 3(d), and AM-19 item 4(c)'s "cannot be withheld"
   does not apply to it.
5. **TEST.** E6-E2, E7-E2 and E6-X, when they exist, are scored once at the single TEST evaluation:
   clean, canvas protocol, descriptive (as AM-18 item 2(c) scores arm teachers), and also under the
   upstream PlantSeg protocol, as AM-16 item 4 scores every student. E6-X is reported with AM-18
   item 3(d)'s quantities. AM-18 item 8(c)'s duplicate-free subset reports them as it reports every
   arm. Their converted VAL scores are also reported.
6. **Reporting.** Chapter 4 reports E6-E2 − E6 and E7-E2 − E7 seed 42 as descriptive contrasts of
   the parent under one quantization recipe, beside E2 − E3, on VAL and on clean TEST, with no test
   and no claim beyond them. E6-X − E6 seed 42 joins AM-18 item 3(d)'s contrasts, beside E3-X − E3
   and E7-X − E7, read the same way, with no test.
7. **Disclosure.** Chapter 4 states that this amendment was written after the results its State
   lists were known and before any E3-X existed: E6-E2 and E7-E2 after E2 seed 42's VAL was known
   to exceed E3 seed 42's (seed 42 is the seed of the λ sweep and of every never-cut training run,
   not a seed chosen on its result), and E6-X after the arm teachers' M12 results were known. It
   also states that this amendment adds no test; that E6 and E7 of record stay built from E3; that
   E6-X runs only for an arm whose E3-X beat E3 on VAL, so E6-X − E6 is reported only for arms
   already ahead of E3 on VAL and is read with that selection in mind; and each of E6-E2's,
   E7-E2's and E6-X's records (launched, complete, cut, not run, not made).

Code: one lane (AM-23's quantization lane: E2 sources and the arm parents of E6-X). The
TEST-manifest lane lists every quantity here.

## AM-24 — Exploratory items after the freeze (EXPLORE-2): INT8-loss diagnostics and QAT variants, FP32 KD variants and, after TEST, PTQ variants, a float-head QAT, the x86-copy parity, the phone's latency and the phone demo (amends no registered run; adds no test; changes no registered analysis)

Dated 2026-11-04. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation, 2026-11-04, in the REC-3 kick-off line; the orchestrators' rulings EXPLORE-2 and MVA-1 (ORCH-5, 3 Nov 2026), AM24-MOVE-1 (ORCH-5, 2 Nov 2026), CREDIT-PLAN-REVIEW-1 (a) (ORCH-3), REC2B-RULE-1 R6-1 and R6-2 (ORCH-5, 2 Nov 2026) and AM24V2-RULINGS-1 (ORCH-6, 4 Nov 2026); DL-232).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, after the TEST manifest's freeze
  (DL-228) and before TEST is unlocked. No item launches before then. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after results.** This amendment was written after every result its State lists was
  known, and before TEST was unlocked or evaluated; its items were chosen from the VAL results known
  on 2026-11-03 (EXPLORE-AUDIT-1, at master 93d096e, adopted by EXPLORE-2). The PTQ values of the
  local d4 and d5 checks and of the VAL-score check (State) were known when it was written and chose
  nothing. It adds exploratory items only; none reads TEST, and none changes a registered analysis.

State at amendment (as of the commit).
- The TEST-day manifest was frozen on 2026-11-03 (DL-228). After the freeze and before the unlock,
  the PTQ block made the 16 PTQ slots the manifest lists by inputs, every E4, E7 and E7-E2 artifact
  among them, and appended each to the manifest (DL-229 to DL-231). TEST has not been unlocked or
  evaluated.
- FP32, best VAL all-class mIoU of record: the teacher of record 0.38576993346214294 (AM-17 item
  1(a)); E1 seed 42 0.36314016580581665 (DL-17; DL-99); E2 seeds 42, 43 and 44 0.38749080896377563,
  0.3716566562652588 and 0.3703170716762543 (DL-109; DL-120); E3 seeds 42, 43 and 44
  0.36337557435035706, 0.3819650709629059 and 0.35045793652534485 (DL-121; DL-158); the arms A, G
  and F 0.3509308695793152, 0.3659243881702423 and 0.17468085885047913 (DL-165); arm teacher R2's
  M12 selection (iteration 24000) 0.3971906304359436 (DL-122) and E3-R2 0.3842073380947113 (DL-136).
  E2 seed 42's value is post-selection: the best of five λ candidates (DL-109) and of its run's 20
  VAL evaluations.
- QAT, converted QNNPACK VAL of record, each the best of 15 converted epochs: E5 seeds 42, 43 and 44
  0.3343045115470886, 0.31922274827957153 and 0.33282384276390076 (DL-139; DL-142; DL-144); E6 seeds
  42, 43 and 44 0.33082112669944763, 0.3489743173122406 and 0.319689005613327 (DL-131; DL-143;
  DL-145); E6-E2 seed 42 at epoch 06 0.35132896900177 (DL-146); E6-KD seed 42 at epoch 04
  0.3320615291595459 (DL-171). L-FQOFF's fake-quant-off VAL of those eight models is recorded
  (DL-176); E6-E2's is 0.3615630865097046.
- PTQ, INT8 VAL from the local d4 check (provisional; canvas, batch 1, threads 1; DL-235): E4 seed
  42 0.3171420395374298 and E7 seed 42 0.32679593563079834. The local d5 check (DL-235) scored
  their x86 latency copies on VAL under the x86 engine: 0.26196855306625366 and
  0.15147320926189423, x86 minus QNNPACK −5.517 and −17.532 pp (descriptive; no threshold).
- PTQ, INT8 VAL from the VAL-score check, scored as the d4 check scored (DL-236): E7-E2
  0.35287559032440186, E7-R1 0.3220382630825043, E7-R2 0.3355395495891571 and E7-flip
  0.32010215520858765 (AM-23 item 5; AM-18 item 3(d)).
- ORCH-3's QGAP-1 (relayed in ORCH-4's ORCH3-INFO-1): the fake-quant VAL mIoU minus the converted
  INT8 VAL mIoU is positive at 30 of 30 epochs (E6-E2 1.08–2.75 pp; E6-KD 0.52–2.44 pp); at the
  selected epochs, FP32 to fake-quant plus fake-quant to INT8 is 1.75 + 1.87 = 3.62 pp (E6-E2, epoch
  06) and 1.56 + 1.56 = 3.13 pp (E6-KD, epoch 04).
- E6-E2-M (TF32 off and the ten sites fake-quantized on their input's grid) was never registered and
  never launched (DL-180). Lane L-AM24 (item 4) is not merged: its branch lane/l-am24, based on
  fe93a24, adds new files only, its smokes pass by its report (docs/lane_reports/l-am24.md on the
  branch), and its Fable audit is not yet recorded.

No test is added to the Holm family. No test, threshold, family member, recipe, model of record,
selection, seed, decision date, never-cut item, cut order, launch order, TEST scope or TEST quantity
changes. Every item below is exploratory and descriptive: it trains on TRAIN only, is scored on VAL
only or on no dataset image (items 11(m) and 11(n)), and is never run on TEST. VAL also selected the
checkpoints, the clip and these items, so a VAL reading here is not an unbiased estimate and
supports no claim of an effect (item 7 sets the words). An item not listed here is not run. The
per-class INT8 changes after TEST are AM-17 item 8's registered table (its E1→E4, E1→E5, E1→E6,
E3→E6 and E3→E7 changes with the classes whose IoU falls to 0 after INT8 conversion), not an item
here.

1. **Scope.** This amendment registers no run, no test, no family member and no derived artifact.
   Every item is exploratory and descriptive, uses TRAIN and VAL only (the 846-image VAL split,
   canvas protocol core_preprocess/1.0.0, union-present all-class mIoU), and runs at seed 42 unless
   the item names seeds. Nothing here touches TEST, the TEST-day manifest, a run or derived artifact
   of record, a registered selection or a registered analysis. AM-23's E6-E2 (seed 42 only; AM-23
   item 1) is unchanged by item 11(c).
2. **TEST.** No exploratory model, checkpoint, converted artifact, loss variant, fake-quant path or
   PTQ variant is scored on TEST, listed in the TEST-day manifest or present in the TEST session,
   for the thesis or for any paper. Exploratory entry points refuse --split test, any split but
   train and val, any data root that fails src/data/isolation.py's assert_trainval_only_root
   (checked before any data is read) and any output path of a run or record of record; they run only
   on a TRAIN/VAL-only staged root (AM-19 item 4(c)), and their artifacts carry artifact_status
   exploratory, split val and amendment AM-24. TEST is evaluated once, never split or repeated
   (AM-19 item 1(c); AM-22 item 1(h)). Any later TEST use (e.g. MVA-AUDIT-1's PX-1) needs its own
   amendment, written after the thesis TEST results are committed.
3. **Ordering.** (a) The TEST session and the Chapter 5 data work take precedence (every E4, E7 and
   E7-E2 artifact already exists, DL-230); an exploratory launch or block-B scoring that would delay
   them is not started. (b) Items 11(j) to 11(n) launch only after the TEST results are committed.
   (c) Exploratory runs use their own pods; the laptop, the TEST host (DL-220), runs no exploratory
   item (no training, scoring, conversion or decomposition) between the TEST unlock and the commit
   of the TEST results; it may launch pods.
4. **Code.** The code of items 11(a) to 11(l) lives in one lane, L-AM24 (EXPLORE-2), on the branch
   lane/l-am24 from fe93a24 (items 11(k) and 11(l) by its addendum L-AM24-ADD-1, MVA-1; item 11(j)
   later, under the same rules): new files only, which import the pinned trainers, quantizers,
   loaders and evaluator unchanged. No file that the TEST-day manifest or a derived-artifact pin
   names is modified before the TEST results are committed, and the lane is merged to master only
   after that. No item of the lane launches before a Fable audit of its code is recorded (EXPLORE-2;
   DL-24). Item 11(n)'s code is the DEMO-1 lane's. Each item runs from a kit or card that names its
   code by commit and sha256.
5. **No feedback.** No exploratory result selects, re-selects, re-scores or amends anything of
   record, or is the reason for any decision of record: no epoch, checkpoint, λ, α, clip,
   calibration list, qconfig, evaluator setting or teacher of record (item 11(f)'s use of R2 argues
   nothing about the teacher of record). The corrected fake-quant path (item 11(e)), the KD-in-QAT
   path (item 11(d)) and the float logit head (item 11(k)) are never applied to E5, E6, E6-KD or
   E6-E2 of record in training or conversion; no B3 variant replaces E4, E7 or E7-E2 of record; and
   no model of record is re-scored through any of them, except by the diagnostics of items 11(b)
   and 11(l), which score models and copies of record on VAL through named settings; their numbers
   are exploratory, are never a value of record, and replace, amend or select nothing.
6. **One shot.** Each item is one run per named configuration, its recipe written here before
   launch; nothing is decided at the pod, and no value changes after any VAL number of the item is
   seen. (a) A run stopped by an infrastructure cause (host fault, OOM, pod loss, a non-finite value
   caused by hardware) is relaunched once, identical, from iteration or epoch 0 in a fresh directory
   (AM-8a's form); the stopped attempt's rows are evidence, never a result. (b) A run that
   completes, diverges (AM-7's (a) or (b)) or ends non-finite is the item's result and is not
   repeated or re-tuned; a completed run below its comparator is a result. An exploratory run
   belongs to no registered stage, so its divergence stops that run only and fires no consequence of
   AM-7 or AM-7a. (c) A run that stops at a pre-training check before its first training step is not
   a launch. After a cause outside its recipe is fixed (data staging, the environment, or code
   changed under item 4's rules with a Fable audit of the change), it is started once more; the stop
   and the fix are recorded as a deviation. A fix that changes its recipe means the item is not run
   here (MVA track). No item stops early on a VAL value: items 11(f) to 11(h) run to 80,000
   iterations and stop only under (a) or (b). L-AM24's optional futility flag
   (l_am24_brief_20261103.md, item E4) is off at every launch.
7. **Labelling and claims.** Run IDs start with x-; run_meta carries exploratory true, amendment
   AM-24, split val, the item's id, its full recipe, its commit and the sha256 of every pinned
   module it imports. Chapter 5 reports items 11(a) to 11(l) in a separate section after the
   confirmatory results, never in a table with a Holm-family contrast, each with the words
   "exploratory; VAL (846 images); seed 42 [or the seeds]; not pre-registered; not evaluated on
   TEST". A single-seed result may state its value, its difference from the matched run of record at
   the same seed, and the confirmatory seed spread as context (E2 0.3703–0.3875; E3 0.3505–0.3820;
   E6 0.3197–0.3490); it may say that a hypothesis is "consistent with" or "not supported by" the
   run. It may not say "significantly", "outperforms" or "confirms", or generalize to TEST or
   deployment. A difference smaller than the comparator's seed spread is reported as "within the
   observed seed spread". E2 seed 42's VAL value is cited as a post-selection value, and every INT8
   VAL value of record as the best of 15 converted epochs. D's trigger and every comparator are
   numbers written here; none is a judgment.
8. **MVA 2027.** Exploratory runs enter the MVA 2027 paper only as development-set ablations so
   labelled; a claim about a method there needs at least three seeds. No exploratory run is scored
   on TEST for the paper (item 2); any other held-out protocol is a matter for a new
   pre-registration.
9. **Records.** Each item's launch, end or stop, VAL value or values, GPU-hours and the sha256 of
   its checkpoint or artifact are entered in the decision log by the end of the day after its end,
   marked "exploratory (AM-24)", as for a run of record; the entry names the comparator of record
   and its value. An item that is not run (its condition false, cut, or its code not built) is
   entered with its reason.
10. **Held fixed.** Each item changes only what it names against one of two reference recipes.
    (a) **E2 seed 42's recipe**, for items 11(f) to 11(h) (EXPLORE-AUDIT-1 §6.1): the TRAIN and VAL
        lists of record (split manifest 35f6788e…, DL-176); the augmentation of record
        (configs/augment.py and src/data/transforms.py at the hashes DL-88 pins); 512 crops; ignore
        255; the class weights of record (fd78ba13…, DL-88); SGD at lr 1e-2, momentum 0.9 and weight
        decay 1e-4, poly 0.9 over 80,000 iterations, batch 16, no clipping and AM-7's divergence
        rule; VAL every 4,000 iterations; seed 42 with set_seed and both loaders seeded; the KD
        image of record (cb413304…, torch 2.1.0+cu121); a commit whose trainer, loss, data and
        evaluator modules hash-match the KD pin 8487551, or a run record that lists every module
        that differs and why; the teacher of record (iter_24000, 8c0e649a…, DL-88) with the M4 NMF
        stream and one frozen forward per step; CE + Dice unchanged, a one-epoch linear ramp on
        every distillation term, T = 4; the checkpoint with the best VAL all-class mIoU over the 20
        evaluations (best.json), as for E2 and E3 (DL-109; DL-121); the evaluator of record, canvas
        protocol, union-present mIoU, as the KD runs' in-training VAL, with the best checkpoint
        re-scored once on CPU by scripts/evaluate_model.py for the record, as E3 seed 42's was
        (DL-132).
    (b) **E6-E2's recipe**, for items 11(c) to 11(e), 11(i) and 11(k) (AM-23 item 1: AM-4a item 1's
        recipe with the clip of record, 5.0, DL-139; EXPLORE-AUDIT-1 §6.2): the parent by sha256
        through an exploratory parent check; the source seed, set before CUDA, loaders seeded (AM-4a
        item 4); SGD at lr 3e-4, momentum 0.9 and weight decay 1e-4, cosine with T_max 5,025, batch
        16 with drop_last, 15 epochs, clip 5.0; fake-quant from step 0, BN frozen at the top of
        epoch 11, observers off at the top of epoch 13, the VAL bracket; the QNNPACK qconfig of
        record (per-channel symmetric INT8 weights, per-tensor UINT8 activations); TF32 at torch's
        defaults; block B as AM-23's: all 15 epochs converted and each scored on CPU in the student
        image of record (b80b645d…) at 8 threads, as the VAL block (DL-176), the epoch selected by
        configs/qat_selection_rules_am23.json (the highest converted VAL, ties to the earlier
        epoch), the QNNPACK TorchScript artifact finalized, and the selected epoch's fake-quant VAL
        and fake-quant-off VAL recorded as DL-176 records them.
    (c) **Comparators** (State): for (a), E2 seed 42 0.38749080896377563, E3 seed 42
        0.36337557435035706 and the arms A, G and F; for (b), E6-E2 seed 42 0.35132896900177, E6 and
        E5 at the item's seed, and E6-KD 0.3320615291595459.
11. **The items, in launch order.** N4 and B1 first; then C1, N1 and N2; then N3, A1'' and A2, each
    on its own pod; D only on its trigger; then, after the TEST results are committed, B3, N5, N6
    (the x86-copy parity), PHONE-LAT-1/2 and PHONE-DEMO-1. Item 6 is every item's stop rule.
    (a) **N4, decompositions from existing records** (CPU, no GPU; on the laptop only outside item
        3(c)'s window). From E3 seed 42's telemetry, each loss term's mean over its last 10,000
        iterations, and the weight α = 0.5 × mean L_logitKD / mean L_feat for item 11(g), printed
        with its inputs; and, for the eight QAT models of record, one table of parent VAL,
        selected-epoch fake-quant VAL, converted VAL and fake-quant-off VAL from their records
        (DL-176's form). A value missing from a record is reported as missing, never estimated.
        Split: existing TRAIN telemetry and VAL records; nothing is scored. May show: measured
        values for the decompositions EXPLORE-AUDIT-1 infers. May not show: anything new about a
        model.
    (b) **B1, the INT8 conversion gap by site (D-1, DL-180).** Models: E6, E6-E2 and E6-KD at seed
        42, each its selected epoch's checkpoint of record, by the sha256 its selection records
        (DL-131; DL-146; DL-171). Change: none to a model. The ten sites are the eight
        squeeze-excitation blocks' global average pools, the LR-ASPP head's context pool and its one
        quantized bilinear interpolate, as src/models/student.py builds the model at the evaluator
        commit of record, dc40dd2 (DL-220); L-AM24 names them by module in the decision log before
        B1 launches, and a different set STOPs B1 and item 11(e) for a ruling. VAL is scored through
        each model's fake-quant graph with each of the ten sites alone on its input's grid, with all
        ten together, with TF32 off (both flags) alone, and with all ten and TF32 off (the full
        corrected simulation: its residual against the converted VAL of record is item 11(e)'s
        validation); the sum of the shares is reconciled with the total, interactions are reported,
        and the SE-pool sites are reported first. The fake-quant passes run on the GPU class, and
        with the TF32 state, under which each model's fake-quant VAL of record was logged. Split:
        VAL. May show: each site's and TF32's share of the conversion gap, and whether the ten sites
        explain it. May not show: what a trained corrected model does (item 11(e)). Stop: one pass
        per site, configuration and model; no site is tuned. Slot: about 1 GPU-hour.
    (c) **C1, E6-E2 at seeds 43 and 44.** Change against item 10(b): the parent and the seed only,
        E2 seeds 43 and 44's best checkpoints of record (e3c4e05c… and be48da05…, DL-218), each at
        its source seed. Split: TRAIN; VAL for selection and reporting. May show: whether E6-E2's
        lead over E6 holds at seeds 43 and 44; until C1 is entered, no sentence reads E6-E2 − E6
        beyond AM-23 item 6's seed-42 contrast. May not show: a registered E6-E2 quantity, which
        stays seed 42 only. Slot: an exploratory QAT pod, two 15-epoch runs; about 4 GPU-hours.
    (d) **N1, E6-E2-KD.** Change against item 10(b): E2 seed 42's parent (73dbc32d…, DL-109) at seed
        42, with E2's logit-KD term added to the QAT loss: λ 0.5 at full weight, T 4, E6-KD's
        one-epoch ramp (DL-141) and its teacher stream; no CWD term. Split: as item 11(c). May show:
        whether keeping the distillation during QAT reduces the training-side loss (E6-E2's
        fake-quant-off VAL is 0.3615630865097046, E1 seed 42's VAL 0.36314016580581665) and the
        converted VAL loss. May not show: a general QAT-KD claim. Slot: an exploratory QAT pod;
        about 2.5 GPU-hours.
    (e) **N2, E6-E2-M** (DL-180's shelved run). Change against item 10(b), as one configuration: E2
        seed 42's parent at seed 42, with the ten sites of item 11(b) fake-quantized on their
        input's grid (a fake-quant sharing its input's quantization parameters after each of the ten
        operations) and TF32 off for both cudnn and matmul. It launches after item 11(b)'s record is
        entered. Split: as item 11(c). May show: how much of E6-E2's conversion gap (1.87 pp at
        epoch 06, QGAP-1) a QAT whose fake-quant graph matches the converted model at the ten sites
        recovers, against item 11(b)'s ceiling. May not show: anything about E5, E6, E6-KD or E6-E2
        of record. Slot: an exploratory QAT pod; about 3 GPU-hours.
    (f) **N3, E2-R2.** Change against item 10(a): the teacher is arm teacher R2 at its M12
        selection, iteration 24000 (iter_24000.pth, sha256 d5085961…, DL-122), loaded as E3-R2's run
        loaded it (DL-136); stage e2, logit KD only, λ 0.5, T 4. Split: TRAIN; VAL for the
        checkpoint and reporting. May show: whether the teacher, not the loss form, moves this
        student (E3-R2 − E3 seed 42 is +2.08 pp; DL-121; DL-136). May not show: anything about the
        registered pipeline, which excludes E2-X (AM-18 item 3(a); AM-23 item 3(a)), or about the
        teacher of record; a sentence about N3 states that exclusion. Slot: the first 28-GPU-hour
        slot, on its own pod.
    (g) **A1'', the feature-map CWD at the logit-KD term's scale.** Change against item 10(a) with
        E3 seed 42's three terms (λ 0.5 logit KD, the feature-map CWD through its 1×1 projection,
        the logit-map CWD at weight 3): the feature-map weight α, 25 in E3, is item 11(a)'s value,
        entered in the decision log before launch; if item 11(a) cannot compute it, A1'' is not run.
        Split: as item 11(f). May show: whether a feature term at that scale helps at all, the
        question the α sweep's boundary result left (DL-121). May not show: anything about α or E3
        of record. Slot: the second 28-GPU-hour slot, on its own pod (funded, EXPLORE-2).
    (h) **A2, DIST in place of the KL term.** Change against item 10(a): λ·KL is replaced by DIST
        (Huang et al., 2022) as its official segmentation code computes it, with no tuning: logits
        flattened to (B·H·W, C), softmax at τ = 1, β = γ = 1, weight 1 against CE; E2's stride-8
        logit grid, validity mask and ramp unchanged. The teacher of record is at parity with E2
        seed 42 on VAL (0.38576993346214294 against 0.38749080896377563), so a null result is the
        expected outcome. Split: as item 11(f). May show: whether a relation-matching loss changes
        anything under a parity teacher. May not show: that DIST beats KD (one untuned run against a
        λ-tuned, post-selection E2). Slot: the third 28-GPU-hour slot, on its own pod (funded,
        EXPLORE-2).
    (i) **D, QAT of each exploratory FP32 winner.** Trigger: a best VAL of at least 0.3875, compared
        unrounded (E2 seed 42's 0.38749080896377563, DL-109, does not reach it), in item 11(f),
        11(g) or 11(h); a stopped attempt does not qualify. Each qualifying run gets its own D,
        launched after that run's record is entered: at most three, with no selection among them; if
        none qualifies, D is not run. Change against item 10(b): the parent only, the qualifying
        run's best.json checkpoint by an explicit sha256, at seed 42; E6-E2's recipe of record, not
        item 11(d)'s or 11(e)'s. Split: as item 11(c). May show: each exploratory student's INT8 VAL
        against E6-E2's 0.35132896900177 under the identical recipe, graded by margin (item 7). May
        not show: anything beyond one seed. Slot: an exploratory QAT pod; about 2 GPU-hours per D.
    (j) **B3, PTQ variants** (INT8-EXPLORE-1 with E2 seed 42 added; EXPLORE-2: after the TEST
        results are committed). Models: E1, E2 and E3 at seed 42, their best checkpoints of record
        (cf0879f7…, DL-99; 73dbc32d…, DL-109; 4baa5bad…, DL-121). Change against the PTQ recipe of
        record (src/quant/qconfig.py ptq_qconfig; DL-160), calibrated on the AM-10 list of record
        (seed 42; DL-10) and made in the student image of record (b80b645d…), as the PTQ of record
        is (DL-160): (i) cross-layer equalization plus bias correction, only across ReLU-joined
        pairs (MobileNetV3's early ReLU blocks; the hard-swish blocks cannot be equalized, a limit
        stated with the result); (ii) mixed precision, the SE gates (pool, fc, fc, hardsigmoid, mul)
        and the LR-ASPP head (pool branch, sigmoid, both 1×1 classifiers) in FP32 and the rest by
        the recipe of record, with the share of MACs left in FP32 reported; the artifact is mixed
        precision, never called INT8. Per-channel weights and histogram calibration are already in
        the recipe of record, so they are not variants. Split: the TRAIN calibration list; VAL for
        reporting. B3 scores only its own variants, on CPU under d4's settings (the KD image, canvas
        protocol core_preprocess/1.0.0, batch 1, threads 1), and never scores an artifact of record.
        Its comparators are numbers of record for the PTQ artifact of the same parent at seed 42
        (DL-230): E4 0.3171420395374298 and E7 0.32679593563079834 (the d4 check; DL-235) and
        E7-E2 0.35287559032440186 (AM-23 item 5's converted VAL score; DL-236), each scored with
        d4's settings. May show: how close a better PTQ gets to QAT for this student. May not
        show: anything about E4, E7 or E7-E2, which their inputs pin (AM-19 item 4(c)). Stop: each
        variant once per model, at the settings named here; no search. Slot: CPU.
    (k) **N5, E6-E2 with the LR-ASPP logit head in float** (MVA-1; L-AM24-ADD-1; MVA-AUDIT-1 W3 (b);
        after the TEST results are committed). Change against item 10(b): E2 seed 42's parent at
        seed 42, with head.high_logits, head.low_logits and head.ff_add kept in float, dequantized
        before them, in training and in every converted epoch, and everything else as item 10(b)
        (the final upsample is already float at dc40dd2, src/models/student.py:148-149); the
        artifact is mixed precision, never called INT8. Split: as item 11(c). May show: how much of
        E6-E2's INT8 loss its quantized logit head carries (MVA-AUDIT-1's P2(b)). May not show: an
        INT8 result, or anything about E6-E2 of record. Slot: an exploratory QAT pod.
    (l) **N6, the x86-copy parity (KL-3)** (MVA-1; L-AM24-ADD-1; after the TEST results are
        committed). A CPU tool scores on VAL the seven x86 latency copies, each named by the
        x86_copy_sha256 that the frozen TEST-day manifest's body (DL-228) holds for its QAT slot: E5
        at seeds 42, 43 and 44 (fd5f4b31…, 8aa1be08…, 45d78007…), E6 at seeds 42, 43 and 44
        (f81c2f73…, 6fbf91a5…, e74ddd90…) and E6-E2 at seed 42 (eed07f98…); E6-KD's slot holds none
        (DL-220). Each copy is scored on CPU in the student image of record (b80b645d…) at 8
        threads, canvas, as block B (DL-146; DL-176), with the quantized engine its finalize record
        names, and is compared with its QNNPACK artifact's converted VAL of record (DL-139, DL-142
        and DL-144 for E5; DL-131, DL-143 and DL-145 for E6; DL-146 for E6-E2). Change: none to a
        model. Split: VAL. May show: the accuracy parity that KL-3 records as unmeasured; a measured
        parity is entered under item 9 and may be pointed to by a dated bracket note on KL-3. May
        not show: anything about a latency or efficiency quantity of record, which stays as
        measured. Stop: one VAL pass per copy. Slot: CPU.
    (m) **PHONE-LAT-1/2, the phone's latency** (MVA-1: P1 waits until after the TEST results).
        Models: FP32 E3 seed 42, with E1 seed 42 as a check that the weights do not change the time;
        INT8 by QAT E6 seed 42's converted QNNPACK artifact, with E5 seed 42's as the same check;
        INT8 by PTQ E7 seed 42's artifact (DL-230); each by sha256; not the teacher. Method: a fixed
        input on the phone, warm-up then timed runs, the median and the spread, the threads stated
        and the phone's state recorded; the FP32 path runs with mkldnn off (PHONE-FIX-1), so it is
        not the phone's fastest FP32, and QNNPACK is unaffected. Split: no dataset image, ever; no
        accuracy number from the phone. May show: the phone's latency of these exact artifacts. May
        not show: any accuracy, or AM-16 item 7's ARM latency measurement, which stays cut (DL-130;
        DL-224). Stop: one timing sitting per model, never during a laptop transfer (XFER-QUIET-1);
        no further seeds. Slot: the phone; no pod. Reporting: a result made by the cut may enter
        Chapter 4, labelled exploratory.
    (n) **PHONE-DEMO-1, the phone demo** (the DEMO-1 lane; after the TEST results are committed): a
        demonstration, never a result. Model: the INT8 model the demo card names, by sha256, chosen
        without reading any TEST score. Input: Ice's own camera photos of leaves only, never a web
        image and never a dataset image (DEMO-PHOTO-2; PHONE-OPT-1); a dataset mode, if built, shows
        VAL images with their masks only. Method: laptop first, then the phone, with PHONE-FIX-1's
        line and the qnnpack engine; it shows the predicted disease pixels, the class names, the
        share of the leaf flagged and the time, and no accuracy on a photo, which has no ground
        truth. Split: no TEST image, ever. Stop: a minimal version by 2026-11-12; the demo freezes
        on 2026-11-25. Reporting: Chapter 4 describes it as a demonstration only if it is made by
        the cut; a later version goes only to the defense and MVA.
12. **The cut and the reporting.** The cut is 12:00 +08:00 on 2026-11-12, by the clock, never by a
    result. An item not launched by the end of 2026-11-11 goes to December (MVA, paper deadline
    2027-01-14). Each of items 11(f) to 11(h) is launched only if at least 58 h remain before the
    cut, two runs of about 29 h (EXPLORE-AUDIT-1 §7.2): the run and its one identical relaunch (item
    6(a)); otherwise it goes to the MVA track. A result made by the cut may enter Chapter 5 (items
    11(m) and 11(n): Chapter 4), labelled exploratory (POSTTEST-PA-1); a later result goes only to
    the defense backup slides and the MVA track, never to the 17 Nov manuscript.
13. **Not run here.** A1 (class-masked CWD) and B2 (the unconditional TF32-off QAT) are dropped
    (EXPLORE-2), and no TF32-only QAT runs; QAT-DROP-1's condition gates nothing here. A3 (CIRKD)
    goes to the MVA track and is not under this amendment, and so does AdaRound, EXPLORE-AUDIT-1's
    third B3 variant, under its own amendment, since no settings for it could be written before the
    unlock. D-1 (DL-180) is item 11(b), the conditional TF32-off QAT is folded into item 11(e), and
    INT8-EXPLORE-1 is item 11(j).

Code: one lane, L-AM24 (item 4), for items 11(a) to 11(l): items 11(a) to 11(i) in its first part,
items 11(k) and 11(l) by its addendum L-AM24-ADD-1, and item 11(j) later. Items 11(m) and 11(n) run
from the code their kits name, item 11(n) the DEMO-1 lane's. The TEST-manifest lane lists none of
these quantities.

## AM-25 — The phone demo's photos: camera photos taken for the demo by a named person (amends AM-24 item 11(n)'s Input clause; amends no registered run; adds no test and no result; changes no registered analysis)

Dated 2026-11-11. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation, 2026-11-11, in the words "AM-25 today"; the orchestrator's rulings DEMO-PHOTO-PROV-1 and DEMO-PHOTO-PROV-2 (ORCH-7, 11 Nov 2026); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote. No photo that only this amendment
  admits is given to the demo before then. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after the photos.** This amendment was written after the photos of item 2 were taken
  and after the orchestrator had seen five of them (State), and before any demo block read a photo:
  no model of the study had been run on any of them, and no demo output existed. Ice asked for it
  after the orchestrator had found, from the EXIF, that the photos were not from his own camera, and
  after he had given their origin. It admits photos; it chooses no model, no setting and no result.

State at amendment (as of the commit).
- The TEST results of record (DL-249), the exploratory records up to DL-258 and the seven parity
  records of N6 (AM-24 item 11(l), made on 2026-11-11) are known. None was made by or for the demo,
  and none bears on this amendment.
- The demo (AM-24 item 11(n)) has no output: no demo block that reads a photo has been run.
- The photos. On 2026-11-11 Ice sent eleven JPEG photos, 13573.jpg to 13583.jpg. By his statement
  of that day they were taken at his request, for this demo, by a family member of his with that
  person's phone. The orchestrator read five of them (13578, 13579, 13581, 13582 and 13583): the
  EXIF of each gives make samsung, model Galaxy S25 FE and a time from 13:17:54 to 13:19:08 +08:00
  on 2026-11-11, with no location; each shows a potted plant; 13581.jpg shows part of a person in
  the background. The other six were not opened.
- Earlier that day Ice had uploaded re-saved copies of five of the photos (HEIC, without camera
  data). The orchestrator converted them and placed four in the demo's input folder at 16:06 on the
  assumption that they were Ice's own, and withdrew them at 16:53, when the EXIF of 13582.jpg was
  read. Nothing had used them.

1. **The Input clause of AM-24 item 11(n)** reads from now on: "Input: only camera photos of
   leaves taken for this demo, by Ice or by a person whom the photo record names (AM-25 item 2),
   never a web image and never a dataset image (DEMO-PHOTO-2; PHONE-OPT-1); a dataset mode, if
   built, shows VAL images with their masks only." Everything else in item 11(n) stands: a
   demonstration, never a result; no accuracy on a photo; no TEST image, ever; the minimal version
   by 2026-11-12; the freeze on 2026-11-25; the reporting rule. AM-24 item 12 stands.
2. **The photo record.** A photo that Ice did not take is used only if a decision-log row,
   recorded before the photo is used, gives its file name, its sha256, who took it (by name or by
   relation to a group member) and the device and the time as its EXIF states them. A photo whose
   EXIF names no device is not admitted under this item. No photo that shows a person is used. The
   first photos admitted are four of the State's, taken as the State says:
   (a) 13578.jpg, sha256 da099f938bee63ac8f85d66dccd4892fba62d1e97aaa7c8e60c39d8788f8f340, EXIF time 13:17:54;
   (b) 13579.jpg, sha256 15aa2eab763b16723b1fafd86c8af0a8e06eec5807e83c12332e6c2de8d8796d, EXIF time 13:18:16;
   (c) 13582.jpg, sha256 944242c33a7faee7b318083814559d46e90fcfd5b2f9102513efaa77ffeb7d92, EXIF time 13:18:48;
   (d) 13583.jpg, sha256 dafb2e8e5d9a72b003e00d42c5303eb24545a1b99cbc1cc0c9a479b4bce0354c, EXIF time 13:19:08.
   13581.jpg (sha256 bdcee59ebe67a9adc1437de847d7c0ce30c9f077869ebbf532e86024690e9797) is not
   admitted: it shows a person. Each of the other six is admitted only by a later row made as this
   item says. A copy given to the demo is the photo itself, checked by its sha256, or differs from
   it only by a provenance block that the orchestrator's file delivery adds, which the row or the
   orchestrator's ledger states with the check that the remaining bytes are the photo's.
3. **Why.** DEMO-PHOTO-2's reason is that a web image may be a dataset image, even a TEST image.
   A camera photo taken for the demo by a named person, whose EXIF gives the device and the time, is
   not a web image, and the ruling itself lists "a groupmate's photo taken for this" among its
   alternatives. AM-24 item 11(n) had narrowed this to Ice's own camera.
4. **What may be said.** The manuscript, the defense and any record state the origin of these
   photos as it is: taken for the demonstration by a family member of a group member with a phone
   camera. They are never described as Ice's own photos or as photos taken by the group. No claim
   rests on a photo: the demo shows no accuracy and is not a result (AM-24 item 11(n)).

## AM-26 — The phone demo's manuscript cut: 2026-11-16, for item 11(n) only (amends AM-24 item 11(n)'s Reporting clause and, for item 11(n) only, the cut of AM-24 item 12; amends no registered run; adds no test and no result; changes no registered analysis)

Dated 2026-11-11. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation, 2026-11-11, in the words "lets try to do it until nov 16 and finish the manuscript part on the demo last bef submission on nov 17"; the orchestrator's ruling DEMO-CUT-1 (ORCH-7, 11 Nov 2026); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, and only if that is before the cut of
  AM-24 item 12 (12:00 +08:00 on 2026-11-12). If its commit reaches the remote later, it is void and
  AM-24's cut stands for the demo. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written before any demo output.** This amendment was written before the cut that it moves had
  passed, before any demo block had read a photo and before any demo output existed. The demo has
  no result (AM-24 item 11(n): a demonstration, never a result). It moves a date by the clock; it
  chooses no model, no setting and no result.

State at amendment (as of the commit).
- The TEST results of record (DL-249), the exploratory records up to DL-258 and the seven parity
  records of N6 (AM-24 item 11(l), made on 2026-11-11) are known. None was made by or for the demo,
  and none bears on this amendment.
- AM-25 (the demo's photos) is on the remote. The demo has no output.
- The manuscript is due on 2026-11-17, and the orchestrator freezes its numbers on 2026-11-14.

1. **The demo's cut.** For AM-24 item 11(n) only, the cut of AM-24 item 12 is 12:00 +08:00 on
   2026-11-16, by the clock, never by a result. The Reporting clause of item 11(n) reads from now
   on: "Reporting: Chapter 4 and Appendix D of the manuscript describe and show it as a
   demonstration only, in the build made by 12:00 +08:00 on 2026-11-16 that AM-26 item 2 admits; a
   later version goes only to the defense and MVA." Items 11(a) to 11(m) keep the cut of 2026-11-12.
2. **The builds.** (a) The minimal version is still made by 12:00 +08:00 on 2026-11-12 (the Stop of
   item 11(n) stands), and the launch rule of AM-24 item 12 stands: the demo is launched by the end
   of 2026-11-11 or goes to December. (b) A build is described or shown in the manuscript only if a
   decision-log row, committed before the manuscript is submitted, gives the time by the clock at
   which the build was made, the commit of its code and the sha256 of its model and of each
   screenshot shown. (c) If no later build is admitted, the manuscript shows the last build that
   is; if none is, the manuscript does not describe the demo.
3. **What does not move.** No other part of the manuscript waits for the demo, and after the
   freeze of 2026-11-14 only the demo's paragraph in Chapter 4 and its screenshots in Appendix D may
   change for it. The demo still shows no accuracy on a photo and is never a result; no TEST image,
   ever; its input is as AM-25 says; the freeze of 2026-11-25 stands for the defense version.
4. **Why.** The cut of AM-24 item 12 keeps late exploratory results out of the manuscript. The demo
   has no result, so a later cut for it changes no analysis and no claim. It lets the manuscript
   show the interface that the group will present.

## AM-27 — The qualitative TEST figures: one later use of TEST for the figures that Chapter III plans and DL-182 selects the images of (the amendment that AM-24 item 2 requires for a later TEST use; amends no registered run; adds no test and no result; changes no registered analysis)

Dated 2026-11-12. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation, 2026-11-12, in the words "am-27 ok"; the orchestrator's ruling QUAL-PLAN-1 (ORCH-7, 12 Nov 2026); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote. Before then no TEST image, no mask, no
  per-image file and no cached corrupted copy is read for a figure. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after the TEST results, before any figure.** AM-24 item 2 says: "Any later TEST use
  (e.g. MVA-AUDIT-1's PX-1) needs its own amendment, written after the thesis TEST results are
  committed." This is that amendment for the qualitative figures. It was written after the TEST
  results of record were committed (DL-249) and before the image set S was computed, before any
  prediction map existed and before any TEST image was opened for a figure. It chooses no image, no
  model and no result: the images follow DL-182, which was fixed before TEST was opened.

State at amendment (as of the commit).
- The TEST results of record (DL-249), the exploratory records up to DL-259 and the demo's records
  (DL-260 to DL-262) are known. None was made by or for these figures.
- Chapter III plans the figures from the held-out TEST images (Section E.2, item g; DL-182 cites
  its pp. 133–134) and planned stored prediction maps (Section E.2, item d). The evaluator stored no
  prediction map in the TEST session, so the figures can be made only by running the models of
  record again on the selected images.
- No qualitative figure exists. Chapter 4's draft holds five placeholders.

1. **The use.** One later use of TEST is registered: the qualitative figures of Chapter III's
   Section E.2, item g, on the image set S of DL-182. For it a kit reads, in the TEST session's
   files and data root, only: (a) the official per-image artifacts of the four models of item 2 on
   clean TEST, and of E1, E3 and E6 under motion blur, Gaussian noise and fog at severity 2; (b) the
   TEST split's manifest, for the image order that DL-182 calls manifest order; (c) the images and
   masks of the nine images of S; (d) the cached corrupted copies of those nine images for the
   three corruptions at severity 2, never regenerated. S is computed exactly as DL-182 says, from
   E6 seed 42's official clean per-image artifact and that order. The eligibility of DL-182 item 1
   is read from the official artifacts; if they do not carry it, the kit stops, and no mask outside
   S is read.
2. **The models.** The four models of record at seed 42, by slot in the TEST-day manifest
   (reports/derived/tday_manifest.json): teacher:s42:40k, E1:s42:80k,
   E3:s42:lambda0.5:alpha25:80k and E6:s42:sel (the INT8 QNNPACK artifact). Each file is checked
   against the manifest's sha256 before it is loaded. No other model, seed, slot or copy is run. The
   appendix panels that Chapter III allows for E2, E4, E5 and E7 "where useful" are not made.
3. **The figures.** Five, with the number of images fixed here before any output exists (DL-182
   item 4: a figure that shows k images shows the first k of S):
   (a) Figure 4.2, one image traced through the system: the 50th-percentile pick;
   (b) Figure 4.3, k = 9: input, ground truth and the predictions of the Teacher, E1, E3 and E6;
   (c) Figure 4.4, k = 9: error maps (true positives, false positives and false negatives) for the
       same four models;
   (d) Figure 4.5, k = 3: clean, motion blur, Gaussian noise and fog at severity 2, with the
       predictions of E1, E3 and E6;
   (e) Figure 4.6, k = 3: class-confusion overlays for the four models.
   Each image is shown as it comes out (DL-182 item 5). A figure's number may change with the
   manuscript's numbering; its content and k do not.
4. **Nothing is scored.** No dataset-level or per-image score of record is computed, changed or
   replaced, and no statistic is computed from the nine images. The only numbers a figure prints
   are per-image values of record. As a check, and not as a result, the kit recomputes for each
   image, model and condition shown the per-image disease-only mIoU from its own prediction, with
   the evaluator's own function, and compares it with the official value: within 1e-6 where the
   device class is the record's, within 0.5 pp otherwise. A larger gap stops the run before any
   figure is rendered, and a second run is made only after a decision-log row states the cause.
   Chapter 4 states the largest gap.
5. **Code, audit and run.** The code is new files on a lane branch from master
   f3bd4f3a539d2ce254594ac398488f3523dd1b91. It imports the evaluator's own model loading,
   preprocessing (core_preprocess/1.0.0) and per-image metric, and it changes no existing file. A
   Fable audit of that code is recorded in the decision log before the run (DL-24). The run is made
   once, from the audited commit, on the machine that holds the TEST session, in the image or
   images in which that session scored the four models. The random picks are drawn under
   CPython 3.11.16 in the KD image of record
   (sha256:cb413304e2445e5c8ac3786f7a370f2ed05a07d11843b11687bb9eb23dc32c2b), as DL-182 item 3
   says. A fault of layout is corrected by rendering again from the arrays that the run saved,
   never by a new selection or a new prediction.
6. **Who sees what.** No AI session opens a TEST image, a mask, a per-image file, the cache, the
   identities of S or a figure of this run. The kit prints counts, hashes and PASS or STOP lines.
   The group views the figures and places them in the manuscript. The run's manifest (the
   identities of S, the sha256 of every input and output, each tile's check) stays with the TEST
   session's records, outside the repository; the decision-log row of the run gives its sha256 and
   the sha256 of each figure.
7. **Reporting.** Chapter 4 shows the figures as examples chosen by DL-182's rule and says so. It
   states that each image is shown as it came out, and it gives the check's outcome. No claim rests
   on a figure. If the run has not passed by 12:00 +08:00 on 2026-11-15, the manuscript submitted on
   2026-11-17 says that the qualitative figures are not included, and nothing is substituted; the
   figures may then be made later under this amendment, unchanged, for the defense and the final
   manuscript.
8. **What does not change.** TEST stays evaluated once, never split or repeated (AM-19 item 1(c);
   AM-22 item 1(h)): this use scores nothing. No exploratory model or artifact touches TEST (AM-24
   item 2). DL-182 stands as it is. Any other later use of TEST still needs its own amendment.
9. **Why.** Chapter III plans these figures from the held-out TEST images, and the template that
   the group follows for Chapter 4 asks for a sample simulation of test data. DL-182 fixed the
   images before TEST was opened, so that the choice could favour no model. The predictions were
   not stored on TEST day, so the planned figures need the models of record run again on nine
   images.

## AM-28 — E6-R1 and E6-R2 restored after TEST as exploratory runs with one TEST look each, and DL-212 (c)'s per-image readings made late: two named slots after the numbers freeze (amends, for E6-R1 and E6-R2 only, AM-22 item 2(a)'s cut and the settled state that AM-22's Definitions gave them, and AM-22 item 1(h), AM-19 item 1(c), AM-24 item 2 and AM-23 item 5 on TEST; amends the cut of AM-24 item 12 for this amendment's two slots only; adds a late branch to DL-212 (c); amends no run of record; adds no test; changes no registered analysis and no result of record)

Dated 2026-11-16. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation on 2026-11-14, in the words "AM-28 ok: E6-X + per-image" at 17:19 and "both in parallel" at 18:07 (+08:00); the orchestrator's rulings AM28-EARLY-1 to AM28-EARLY-5 and DEADLINE-23 (ORCH-7, 14 Nov 2026) and, for the records cut of item 8(e), AM29-MS-1 (ORCH-8, 15 Nov 2026); planned in DL-269 (h); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, and only if that is no later than 22:00
  +08:00 on 2026-11-17. If its commit reaches the remote later, it is void: E6-R1 and E6-R2 stay cut,
  DL-212 (c)'s "not produced" branch stands, and the manuscript keeps the text of the freeze for both.
  Before it is in force no E6-X run launches, and no TEST file or per-image artifact is read for
  anything here. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after the TEST results.** AM-24 item 2 says: "Any later TEST use (e.g. MVA-AUDIT-1's PX-1)
  needs its own amendment, written after the thesis TEST results are committed." This is that amendment
  for E6-R1 and E6-R2, and for the per-image readings that DL-212 (c) deferred. It was written after
  the TEST results of record (DL-249), the arms' and E6-KD's TEST results and the numbers freeze
  (DL-269) were known, before any E6-R1 or E6-R2 run, conversion or score existed and before any
  per-image artifact was read for DL-212 (c). It chooses no model and no result: it restores both cut
  runs as AM-23 item 3 registered them, never one of them, and it keeps the method that DL-212 (c)
  fixed before TEST. DL-269 (h) planned its drafting after 18:00 on 2026-11-15; the drafting began at
  14:30 that day, on Ice De Luna's call, a change of time that changes nothing else.

State at amendment (as of the commit).
- Every decision-log row up to DL-269 is known: the TEST results of record (DL-249) and the numbers
  freeze of the manuscript at 11:00 +08:00 on 2026-11-15 (DL-269) among them.
- E3-R1 and E3-R2 are complete, with best VAL all-class mIoU 0.3687419891357422 and
  0.3842073380947113 (DL-135, DL-136), both above E3 seed 42's 0.36337557435035706, so AM-23 item
  3(b) gives yes for both. Those entries were made late and by hand. The condition tool's records
  (reports/arms/e6x_condition_R1.json and reports/arms/e6x_condition_R2.json) were never made, and
  without them the code of record refuses an E6-X launch (src/quant/qat.py, e6x_parent_binding and
  condition_dl_row).
- E6-R1 and E6-R2 were cut at the end of 2026-10-24 by AM-22 item 2(a), because a required pre-launch
  entry and the run kit were not prepared in time (DL-137, DL-138): a planning deviation, not a
  result. No E6-R1 or E6-R2 run, conversion or score exists.
- Known on clean TEST at seed 42 (dataset-level all-class mIoU; Tables E.1 and F.2): E6 35.48%; E7
  36.37%, E7-R1 36.27% and E7-R2 36.25%; E3 40.65%, E3-R1 39.95% and E3-R2 41.72%; E6-KD 36.50%.
  These values could suggest which E6-X would score higher, which is why both runs are restored and
  neither is chosen.
- The code: E6-R1's and E6-R2's stages, parent check and entry points (scripts/run_e6_r1.py,
  scripts/run_e6_r2.py) were merged with lane L-AM23Q at 3373139 (DL-137, DL-138); src/quant/qat.py, qat_artifacts.py, e6x_condition.py and both entry points are byte-identical at 3373139 and at master aa8cac2; stages.py, runner.py and qat_select.py changed after 3373139. The evaluator (scripts/evaluate_model.py, src/eval), the quantization
  code (src/quant) and src/stats/arm_tables.py are the same at the TEST session's commit dc40dd2
  (DL-248) and at aa8cac2.
- AM-29, drafted after this amendment, changes nothing here, and nothing here waits for it.

No test is added to the Holm family. No test, threshold, family member, recipe, seed, selection rule,
teacher of record or result of record changes. E6 and E7 of record stay built from E3 (AM-18 item
3(d)), and the eight tests, the non-inferiority check and the conclusions are unchanged.

1. **The two runs.** E6-R1 and E6-R2 are restored, both, exactly as AM-23 items 3(a), 3(e) and 4
   register them: for X ∈ {R1, R2}, the QAT of E3-X's best.json checkpoint (DL-135, DL-136), at seed
   42 only, with E6-E2's recipe (AM-23 item 1: AM-4a item 1's recipe, AM-4a item 2's selection as AM-21
   amends it, AM-21 items 1(a) to 1(f), 2, 4 and 5, and the clip value of record, 5.0, DL-139), through
   the code of record and its entry points scripts/run_e6_r1.py and scripts/run_e6_r2.py. The epoch is
   selected by configs/qat_selection_rules_am23.json: the highest converted VAL all-class mIoU of the
   15 epochs, ties to the earlier. Only the parent differs from E6 seed 42.
   (a) For these two runs only, AM-22 item 2(a)'s cut and the settled state that AM-22's Definitions gave them (DL-137,
       DL-138: "AM-22 never reopens a cut") are lifted. The cut entries stay in the log, and the
       deviation stays reported.
   (b) The launch is decided for both at once: no pod is created until item 2's records and rows exist for both, and both are then launched in one session. A run that then fails to launch or to complete is recorded as items 3, 8(c) and 9 say; the other is unaffected. No condition, value or result chooses one of them.
   (c) They are exploratory. As AM-23 item 3(f) says, they are never a parent and are not in the Holm
       family or in the robustness or efficiency analyses; no seed 43 or 44 is run.
   (d) No new code trains, converts or scores them.
2. **Before launch: the condition records.** For each X, AM-23 item 3(b)'s condition is recorded by
   its tool (scripts/e6x_condition.py record, at master) from E3-X's run directory as kept on the laptop
   (keep_e3-r1_s42_lambda0.5_alpha25_80k_a2.tar and keep_e3-r2_s42_lambda0.5_alpha25_80k_a2.tar, each
   checked against the sha256 that DL-135 or DL-136 gives before it is opened).
   (a) Each record's verdict and value must equal those of DL-135 or DL-136. If one does not, or the tool refuses a record, neither run is launched until a decision-log row states the cause.
   (b) Each record is committed alone at reports/arms/e6x_condition_<X>.json, after this amendment's
       commit. The text that the tool prints is entered as a RECORDED decision-log row, as the launch
       gate requires.
   (c) These entries are late (DL-135, DL-136): a deviation that changes nothing else, since the
       outcome follows from the value alone.
3. **The pods.** One A40 pod per run. Both are launched in one session, one after the other, from
   master at a commit that holds item 2's records and rows.
   (a) Each pod is stopped when its run ends. Its kept files are copied to the laptop and checked by
       sha256 on both sides before the pod is terminated (as DL-146).
   (b) A host fault is repeated once under AM-8a if the repeat can launch before item 8(c)'s cutoff;
       otherwise the run is "not completed".
   (c) A run with no convertible epoch, or one aborted by a rule, is handled as AM-23 item 3(e) says.
   (d) Nothing here is decided by a value.
   (e) AM-22 item 2(f)'s N, 6 cards, governs registered runs; these two runs take two cards, and AM-29's exploratory pods are not registered runs.
4. **Block B** (on the laptop, one kit at a time). E6-R1 runs first, then E6-R2: the priority that AM-23 item 3(d) registered before any E3-X existed. No value fixes the order. For each run, the 15 epochs are converted and scored on VAL, the epoch is selected
   by item 1's rules file, and the INT8 QNNPACK artifact and its x86 latency copy are finalized, as for
   E6-E2 (DL-146). This runs in the student image of record, with an evaluation clone at the pods'
   commit, mounted read-only.
5. **The VAL dry run.** Before any TEST look, E6 seed 42's converted artifact of record (DL-131) is
   scored on the full VAL split, as a check and not as a result, in item 6's image, evaluator commit and thread setting.
   (a) Its all-class mIoU is compared with 0.33082112669944763 (the repr of the float); an exact match passes.
   (b) If it differs by at most 1e-4 (DL-17's band, in which a difference is recorded and is not a failure; block B made the value of record in the student image with no thread setting, so an exact match in item 6's image is not certain), the difference is entered in a decision-log row and the looks go ahead. If it differs by more, or the run fails, no TEST look is made until a decision-log row states the cause and a repeated dry run passes.
6. **One TEST look each.** Fixed here, before any training: each run's selected INT8 QNNPACK artifact
   is scored once on the full clean TEST split, under the canvas protocol and under the upstream
   PlantSeg protocol (AM-23 item 5).
   (a) The scoring uses scripts/evaluate_model.py at the TEST session's commit, dc40dd2, in the TEST
       session's KD image (sha256:cb413304e2445e5c8ac3786f7a370f2ed05a07d11843b11687bb9eb23dc32c2b), on
       CPU, at batch 1 with one thread (DL-248), with the TEST session's single-run flags and every TEST
       guard of the evaluator: --confirm-test-split and the expected checkpoint and converted sha256s. The
       artifact status is official, as E6's at the TEST session; if the evaluator's own official-INT8 gate refuses the artifact, no look is made until a decision-log row states the cause.
   (b) If the evaluator at dc40dd2 refuses an artifact made at the pods' commit on code identity
       alone, the look is made at the pods' commit instead (the evaluator is the same at both), after a
       decision-log row names the refusal.
   (c) A look starts only after the run's selection record exists and its sha256 has been sent to the
       orchestrator.
   (d) A look is two scorings, canvas then upstream. A scoring whose summary is written is never repeated, re-scored or replaced; one that fails before its summary is written is made once more, alone, after a decision-log row gives the cause.
   (e) For these two models only, AM-22 item 1(h)'s "no run is added to TEST after the freeze", the rule that TEST is evaluated once (AM-19 item 1(c); AM-22 item 1(h); AM-24 item 2), AM-24 item 2's first sentence and AM-23 item 5's "at the single TEST evaluation" give way to one look each. For every other model they stand.
7. **DL-212 (c)'s per-image readings, made late.** The per-image mean ΔmIoU with its BCa 95%
   interval, for F − E1, G − E1, A − E1 and E3 − A at seed 42 (AM-17b item 1(e)), is computed once, on
   the laptop, from the clean TEST per-image artifacts of record of E1, E3, A, F and G.
   (a) The method is the one used for the arms' per-image readings in src/stats/arm_tables.py
       (arm_row): the official statistics artifact and the TEST inventory of DL-248 and DL-249, the
       per-image disease-only mIoU vectors aligned under the artifact's policy (align_runs on
       align.METRIC_DISEASE_ONLY), and the mean Δ with its two-sided BCa 95% interval at
       B = 10,000 (lrep_descriptive.mean_delta_task), its seed drawn from LREP's descriptive namespace.
       The contrast ids, fixed here, are am17b__f__e1, am17b__g__e1, am17b__a__e1 and am17b__e3__a. A driver calls these functions unchanged (src/stats is byte-identical at dc40dd2), since arm_tables itself skips A, F and G: the driver that AUDIT-AM28-1 audited (am28_perimage_20261115.py, sha256 5889cd2811f6ccca2f9f796c13425f7b1956e4cd46c8b62039be027998811d61, outside the repository), changed only by that audit's fixes F10 (b) and (c), and committed as the new file scripts/am28_perimage.py in a records commit before item 7 runs.
   (b) Every input is checked by the LREP readers against its sha256 in the TEST session's binding (reports/derived/tday_binding.json, DL-248) or in the official statistics artifact (DL-249) before it is
       read. A missing or mismatched file stops the kit, and "not produced" then stands.
   (c) The readings are descriptive, with no test. The kit prints only the four summary rows.
   (d) A run that stops before it prints its rows is made again after the cause is fixed. A run that
       has printed its rows is never repeated.
8. **Deadlines.** All times are +08:00, by the clock and never by a result. Each is a deadline, not a
   start time: a step starts as soon as the step before it is done.
   (a) This amendment is on the remote by 22:00 on 2026-11-17 (otherwise void, as above).
   (b) The VAL dry run (item 5) and the per-image readings (item 7) are done by 22:00 on 2026-11-18.
       If the readings miss this, "not produced" stands for the manuscript. A dry run made later only has to precede the first look.
   (c) Item 2's records and rows are on the remote, and both pods have launched, by 12:00 on
       2026-11-19. A run not launched by then is entered as "not run: AM-28's launch cutoff".
   (d) Both block B runs and both TEST looks are done by 22:00 on 2026-11-20. A look made later, under this amendment and unchanged, goes only to the defense.
   (e) The records commit is on the remote by 12:00 on 2026-11-21, and the slots (item 10) are filled
       by 22:00 that day. For this amendment's two slots only, this replaces the cut of AM-24 item 12
       (12:00 on 2026-11-12), which keeps late exploratory results out of the manuscript.
9. **Reporting and the fallback, by completion only.** At 12:00 on 2026-11-21 (item 8(e)), a run counts
   as complete if a records commit on the remote holds its TEST look.
   (a) Both complete: both enter slot 1.
   (b) One complete: that one enters slot 1, with the other's record as it stands: "not run: AM-28's launch cutoff"; "aborted (rule, cause)"; "non-finite: no model", not evaluable (AM-23 item 3(e)); otherwise "E6-R1 [or E6-R2] was not completed by the manuscript's cut and is reported at the defense."
   (c) Neither complete: Table 4.5 and the rest of slot 1 keep the text of the freeze.
   (d) Slot 2 gets item 7's readings only from a records commit on the remote by that time; otherwise
       "not produced" stands.
   (e) A later result goes only to the defense and to the final manuscript after it, never into the
       manuscript submitted by 2026-11-23.
   (f) A complete run is reported as AM-23 items 5 to 7 register it, and as src/stats/arm_tables.py
       places its row: E6-X − E6 at seed 42 on clean TEST, all-class with disease-only alongside,
       beside √2·s = 1.56 pp ("not distinguishable from seed noise" inside it); the per-image mean Δ
       with its BCa 95% interval, made by item 7's path with the contrast ids that the code registered
       before TEST (arm__r2__e6 and arm__r1__e6, lrep_descriptive.arm_contrast_id); the converted VAL
       selection value; and the upstream protocol's values beside them, as AM-16 item 4 reports every student. AM-23 item 5's duplicate-free subset (AM-18 item 8(c)) is not produced for E6-X under this amendment.
   (g) It is reported whatever it shows, with no test. It is never called "best", and "significantly",
       "outperforms" and "confirms" are not used for it (AM-24).
10. **The slots.** These are the slots that DL-269 (a) and (h) allow after the freeze. Every value
    comes from the records commit through the orchestrator's builder, never typed (ruling
    GDOC-COPY-1).
    (a) Slot 1, E6-R1 and E6-R2:
        - Table F.2 gains the rows E6-R1 − E6 and E6-R2 − E6 (item 9(f)). Its source line "E6-R1 and
          E6-R2 were cut (Table 4.5)" becomes "E6-R1 and E6-R2 were restored after TEST by AM-28".
        - Table B.3's two rows give the runs' records.
        - Table 4.5's row keeps its cut and gains "(restored after TEST by AM-28)".
        - The glossary line gains "restored after TEST as exploratory runs (AM-28)".
        - The paragraph of item 11 is added after Table 4.5.
    (b) Slot 2, the per-image readings:
        - The four readings join the four bullets that follow Table 4.19 ("per image, mean … pp, BCa
          95% CI … to …").
        - Section B.5's paragraph "Readings not produced" gains: "They were produced later, after the
          numbers freeze, under AM-28, by the method that DL-212 (c) fixed before TEST; the deviation
          stands."
11. **Disclosure** (pre-written for Chapter 4, passive voice). "E6-R1 and E6-R2 were restored after the
    TEST session by AM-28, which was registered after the TEST results were known and before either run
    was launched. Both cut runs were restored, as AM-23 item 3 had registered them, so that neither was
    chosen on a result; each was scored once on TEST, and both are reported whatever they show. AM-28
    also moved the cut of AM-24 item 12, which keeps late exploratory results out of the manuscript, for these runs; the per-image readings that DL-212 (c) had deferred were produced late under this amendment. The runs had been cut for a
    planning deviation (the pre-launch entry and the kit were not ready; DL-137; DL-138), not for a
    result. The runs are exploratory: no test is made, they enter no conclusion, and E6 of record is
    unchanged. As AM-23 item 7 notes, E6-X exists only for arms whose E3-X scored above E3 on VAL, so
    E6-X − E6 is read with that selection in mind. The duplicate-free subset that AM-23 item 5 lists was not produced for these runs."
12. **Who sees what.** AM-27 item 6 applies to every step. No AI session opens a TEST image, a mask, a
    per-image file, the cache or the identities of S, and none prints a per-image value. The kits print
    only counts, hashes, PASS or STOP lines and the summary values of items 5 to 7 and 9(f).
13. **Kits and audit.** Each step runs from a kit outside the repository that names the code it calls
    by commit and sha256. Each kit is audited before it runs (DL-24) and is run by Ice De Luna. A kit that writes records or pushes runs only after its sha256 is checked. This text was audited by AUDIT-AM28-1 (Fable 5.2; PASS WITH CHANGES, 15 Nov 2026), and its fixes are folded in.
14. **What does not change.**
    - TEST is not split, and no model of record is scored on TEST again.
    - No exploratory result selects, re-selects or amends anything of record (AM-24 item 5).
    - The TEST session's records, the eight tests and the conclusions stand.
    - Any other later use of TEST still needs its own amendment.
15. **Why.** The two runs were registered before TEST (AM-23 item 3) and were cut only because their
    pre-launch entry and kit were late. Restoring both, with one look each fixed before training,
    reports what the registered design would have shown, without choosing a model on a result. The
    per-image readings were fixed before TEST (DL-212 (c)) and need no new look: only their date moves.

## AM-29 — The INT8 follow-ups after the numbers freeze: where the INT8 loss sits, the highest all-INT8 student of seven candidates at seed 42, distillation during QAT at seeds 43 and 44, a lower QAT learning rate at three seeds, and AM-24 item 11(e)'s matched graph with a matched try, as exploratory runs with listed TEST looks and named slots (amends, for these runs and looks only, AM-24's rule that no exploratory item touches TEST (its opening paragraph and items 1 and 2), its items 5, 7 (the label words, the chapter and the reading scale), 8, 11 and 11(e) (the launch order and what N2 may show) and 12 (the launch date and the cut), AM-19 item 1(c), AM-22 item 1(h), AM-27 item 8 and AM-3's "seed 42 only" (DL-39); uses DL-269 (a)'s slot rule and extends DL-269 (h); supersedes DL-250's "not run now" and its December track for N2; amends no run of record; adds no test; changes no registered analysis and no result of record)

Dated 2026-11-16. Status: DRAFT (group-recorded; OK by Ice De Luna under the group's delegation on 2026-11-15, in the word "go" at 19:23 (+08:00) on the orchestrator's plan FINAL PLAN-4; the orchestrator's rulings AM29-MS-1, TIMELINE-2, POD-TIMING-1, BUDGET-2, RUN4-T-1, RUN4-GRID-2 and RUN-N2-1 (ORCH-8, 15 Nov 2026), which that "go" locked; rulings made after it under the delegation: POOL-D-1 (19:33, D among the candidates), which he confirmed at 09:14 on 16 Nov 2026 in the words "keep D"; and, on 16 Nov 2026, RUN4-RAMP-1 (run 4's term has no warm-up ramp; it withdraws L-AM29 ADDENDUM-1's ramp, which never reached the lane), Rul-2 to Rul-5 (AUDIT-AM29-TEXT-1's rulings), LAM29-FIX-1 to LAM29-FIX-4 and LAM24-FIX-1 to LAM24-FIX-4 (the code audits' fixes), TIMELINE-4 and NO-CUT-1 (the schedule); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, and only if that is no later than 08:00
  +08:00 on 2026-11-18. If its commit reaches the remote later, it is void: nothing here runs, no TEST look is made, no slot of item 12 is opened and the manuscript keeps the text of the freeze; a later run or look then needs a new amendment. Before it is in force no run of this amendment launches, no conversion or score of items 2 to 6 is made, and no TEST file is read for anything here. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after the TEST results.** AM-24 item 2 says: "Any later TEST use (e.g. MVA-AUDIT-1's PX-1)
  needs its own amendment, written after the thesis TEST results are committed." This is that
  amendment for the runs and looks listed here. It was written after the TEST results of record
  (DL-249), the arms' and E6-KD's TEST results, the numbers freeze (DL-269) and AM-28's text were
  known, and before any run, conversion or score of this amendment existed, except D, which AM-24 trained and scored on VAL before this text was written (DL-256). Its runs were chosen after
  E6-KD's and E3-R2's TEST results were known, on Ice De Luna's decision (the orchestrator's plans
  PLAN-ALL-2 to FINAL PLAN-4, 15 Nov 2026), and an audit of the plan (AUDIT-RUNPLAN-1) shaped them. E3-R2 was taken as the parent of five candidates with its TEST value (41.72%) known; on VAL, N3 and E2 seed 42 are above it. D joined the candidates after the "go" (POOL-D-1), with its VAL value known.
  DL-269 (h) planned AM-28 only; this amendment extends it.

State at amendment (as of the commit).
- Every decision-log row up to DL-272 is known, AM-28's rows among them. No AM-28 run result was known when this text was fixed: its two runs were launched at 15:37 and 16:00 +08:00 on 2026-11-16, and none of their values had been read. If an AM-28 value is read before this commit reaches the remote, the decision-log row of this commit lists it, and this text is not changed for it. This text was fixed on 2026-11-16 (v3, sha256 d5eda958936447eccc141a164ad5173663d8219de17cda10d088b8d04054870c, the file with its four at-commit marks in place) after AUDIT-AM29-TEXT-1 and its confirmation of v2, and before any AM-28 look; after that only those four values were filled: this sha256, here and in item 15, and the two projection.pt sha256 of item 4.
- Known on clean TEST at seed 42 (dataset-level all-class mIoU; Tables E.1 and F.2): E2 39.06%; E3
  40.65% and E3-R2 41.72%; E6 35.48%, E6-KD 36.50% and E6-E2 34.27%; E7 36.37%, E7-R2 36.25% and E7-E2 36.07%. Also known: E3's and E6's TEST values at seeds 43 and 44, the comparators of items 4 and 5 (E3 40.55% at seed 43 and 39.28% at seed 44; E6 37.43% and 37.24%; the builder's summaries extract, DOCUMENTED), and every other value of the TEST results of record (DL-249). These values could suggest which candidate would score higher on TEST. The rules
  below select on VAL only, every candidate is reported, and none is chosen here.
- Known on VAL (all-class mIoU): E2 seed 42 0.38749080896377563 (DL-109); E3 seed 42
  0.36337557435035706 (DL-121); E3-R2 0.3842073380947113 (DL-136); E6 seed 42, converted,
  0.33082112669944763 (DL-131); E6-KD 0.3320615291595459 (DL-171); E6-E2 0.35132896900177 (DL-146);
  E7 0.32679593563079834 (DL-235); E7-R2 0.3355395495891571 (DL-236); AM-24's N3 0.3882349729537964
  (DL-254) and its D, the QAT of N3, 0.3556724190711975 at epoch 5 (DL-256). E3 seeds 43 and 44 0.3819650709629059 and 0.35045793652534485 (DL-158) and E6 seeds 43 and 44 0.3489743173122406 and 0.319689005613327 (DL-143; DL-145), the parents and comparators of items 4 and 5; E7-E2 0.35287559032440186 (DL-236), above E6-E2. E2 seed 42's value is a post-selection value (AM-24 item 7). For E6-E2 and E6-KD the fake-quant VAL minus the converted VAL is 1.87 and 1.56 pp at the selected epochs and positive at 30 of 30 epochs (QGAP-1, which covers these two runs; AM-24 State); for D it is 1.23 pp at epoch 5 (0.3680218458175659 against 0.3556724190711975; DL-256).
- The code. (a) Lane L-AM29, branch lane/l-am29 from aa8cac2: new files only (AUDIT-LAM29-1 Q1, MEASURED), with every QAT_CODE_PATHS file (src/quant/qat.py:120-135) byte-identical and, for item 4, every E6KD_CODE_PATHS file (src/quant/qat_kd.py:105-124) byte-identical or listed with its difference (the 44 files of QAT_CODE_PATHS and its 21 further files are all byte-identical; AUDIT-LAM29-1 Q1, MEASURED). It holds the runner of item 3(a), items 4 and 5, the FP32 groups of item 2, the selection rules and the scoring path of item 8. The runner's allow-list (the nine arms of src/quant/am29.py ARMS, each recorded under its own stage, AM29-T1 to AM29-T4, AM29-A3-S43, AM29-A3-S44 and AM29-LR-S42 to AM29-LR-S44) replaces, for these runs only, the gates of the code of record that refuse them: qat_kd.py's seed 42 (line 81), its trigger file and its seed-42 parent binding, and the fixed weight factor (line 82) and learning rate. If the lane changes an existing file, it is merged to master only after AM-28's two pods have launched; every kit names the lane's code by its head and sha256 (head 2a94019f4dc11b8c0b543107e026ecb5ecc108c5, code commit cf567caf4a8a539753ab815984df6053dc90967d; AUDIT-LAM29-1, DL-274).
  (b) Lane L-AM24, branch lane/l-am24: N2's path, unchanged since 60dc294, which AUDIT-LAM24-1 found
  READY with card fix 1 (DL-251), and the item N2R2 for E6-R2-M added by L-AM24-ADD-2 (head e11073a0c6038fb5abd8a7423aa5d29f55ff0f1a, code commit a8718d776c068cbe60e685c52afe545d8bc4fa36; AUDIT-LAM24-2, DL-275). The lane adds new files only, and fe93a24, its base, equals aa8cac2 in src/, scripts/
  and configs/, so its pinned files are those of record.

No test is added to the Holm family. No test, threshold, family member, recipe of record, seed of
record, selection rule of record, teacher of record or result of record changes. E6 and E7 of record
stay built from E3 (AM-18 item 3(d)), and the eight tests, the non-inferiority check and the
conclusions are unchanged. AM-28 is unchanged and goes first (item 10).

1. **Labels.** Every run, score and look here is exploratory and descriptive: outside the Holm family,
   never a parent, never a value of record. AM-24 items 6 (one shot) and 7 (labelling and claims) apply to every run here and to Step 1, with "AM-29" in place of "AM-24" in the labels, and so do item 2's isolation rules (every entry point but item 8's scoring path refuses any split but train and val and runs only on a TRAIN/VAL-only staged root) and item 9's row contents (at the times of item 9 here). Item 7 is changed in four ways: the section is in Chapter IV (item 12), not Chapter 5; a result reads "exploratory; registered after TEST (AM-29); VAL (846 images); seed [n]; not evaluated on TEST", and for an artifact with a look of item 8 the last words are "evaluated on TEST once"; item 11's scale is read beside item 7's seed spread; and for the nine runs of L-AM29 the run ID is the name of the run's out-dir, which its kit sets to start with x-, and run_meta marks the run by its stage (AM29-T1 to AM29-LR-S44) and its am29 block: the exploratory, amendment and split keys are not required of these runs, and their decision-log rows carry those words. The two runs on lane L-AM24, and D, keep that lane's labels in their files (amendment AM-24, split val, test_scored false); their decision-log rows, and the record of any look, name AM-29. TRAIN and VAL only, except the looks of item 8; no corrupted-TEST, robustness, latency or efficiency scoring is made for any model here. This amendment's A3 (item 4) is not AM-24 item 13's A3 (CIRKD), which stays on the MVA track.

2. **Step 1: where the INT8 loss sits** (VAL only, on the laptop, no pod).
   (a) Models: E6 seed 42's selected QAT checkpoint of record (epoch_ckpts/e15.pt, sha256 74fd438a9e953ce84117a61454b879940b0a6a8f357e7705c22a86ab0ed847a5, reports/derived/tday_manifest.json entry E6:s42:sel; its selection record is qat_selection.json, sha256 ce435dea034073a45ae7353846f2c0a84c277e6126a838eb4d36d18de19358eb, DL-131), converted as block B converts it; and E3 seed 42's and E3-R2 seed 42's best
       checkpoints (4baa5bad…, DL-121; da70d82f…, DL-136) through the PTQ recipe of record (DL-160: its qconfig, the AM-10 calibration list of seed 42, the student image b80b645d…), as E7 is made and as AM-18 item 3(a) makes E7-R2.
   (b) Groups kept in FP32, each kept module between a DeQuantStub and a QuantStub: G0 none (all-INT8); G1 the logit head (head.high_logits, head.low_logits and head.ff_add; AM-24 item 11(k)); G2 the eight SE gates (pool, fc, fc, hardsigmoid, mul; AM-24 item 11(j)(ii)); G3 the LR-ASPP context branch (head.context.0, the adaptive average pool; head.context.1, the 1 × 1 convolution from 160 to 256 channels; head.context.2, the sigmoid); G4 AM-24 item 11(b)'s ten sites (the eight SE global average pools, the head's context pool and its one quantized bilinear interpolate). One group at a time; no union of groups is made. Each group's modules, named by path from src/models/student.py at dc40dd2, are entered in a decision-log row of this commit (DL-274), before any launch and before any AM-28 look. Re-entry: on E6 seed 42 a group's output re-enters on the quantization parameters the checkpoint stores for that tensor and, where it stores none (G4's ten sites), on the site's input parameters, as the converted model of record has them; in the PTQ of E3 and of E3-R2 it re-enters on the scale and zero point that G0 holds at that point (AUDIT-LAM29-1, section 3 and Q5; the lane's reentry_reuses_stored_qparams checks pass on both paths). On its input's parameters a G4 site differs from G0 only by rounding: on E6 seed 42, G4 is a control of the group code, is not eligible (item 2(e)), and is never read as the ten sites' share of the conversion gap, which AM-24 item 11(b) would measure and which is not measured here.
   (c) Reproduction first. Each reproduction is made in the setting of its record, and every variant of a model is scored in the setting of that model's G0. In block B's setting (item 10), G0 must reproduce E6 seed 42's converted VAL of record, 0.33082112669944763 (DL-131), exactly, and its state_dict companion of record (sha256 34b0e9077debedf1826a760ee18ad940f7a5f4a8c41817019a93aaa7f280eaa2; reports/derived/tday_manifest.json entry E6:s42:sel) by sha256, G0 first and alone, G1 to G4 only after it passes (the TorchScript artifact's own bytes, cf14ae0362d07f6a576405320780622f504f1bccd032335c2968c02e37dbb0bb, depend on the invocation and are not compared: AUDIT-LAM29-1 F-06), or, where only the file's container differs, by the equality of every tensor and quantization parameter, which the kit checks and prints. Under d4's settings (the KD image, canvas, batch 1, one thread; DL-235), G0 must reproduce E7's and E7-R2's VAL of record, 0.32679593563079834 (DL-235) and 0.3355395495891571 (DL-236), exactly. A miss stops Step 1 and is entered with its cause. Step 1 restarts only after a decision-log row states the cause and all three reproductions pass; no value made before they pass counts. If they have not passed by item 9(c)'s time, Step 1 is not completed, no group is adopted and there is no Step 2.
   (d) Each variant reports its INT8 share of parameters and of MACs, by the lane's counter as audited (MACs at one 1 × 3 × 512 × 512 input, the network only). G2 keeps 1,512,280 of the 2,922,192 convolution parameters in FP32 (INT8 share 0.4825): it is never eligible and is a reported row only (AUDIT-LAM29-1 F-12). A variant with less than 90% of
       its parameters in INT8 is reported and is not eligible.
   (e) Adoption, fixed here before any Step 1 value exists. On E6 seed 42, the eligible group (item 2(d); never G4, item 2(b)) whose VAL all-class mIoU exceeds G0's by more than s = 0.011045744504733232 (1.10 pp; the sample SD of E1's best VAL over seeds 42 to 44, DL-99), compared on the recorded values, unrounded, is adopted; if more than one does, the one with the highest VAL; ties to the lower group
       number. E7's and E7-R2's variants are descriptive and adopt nothing. No group is tuned and no
       other seed is swept.
   (f) A model with any group in FP32 is "mixed precision" and is never called INT8 (AM-24 items
       11(j)(ii) and 11(k)).
   (g) For Step 1, and for Step 2's one look of E6 seed 42 (item 6), two rules of AM-24 item 5 give way: that the float logit head (item 11(k)) is never applied to E6 of record in conversion, for G1 on E6 seed 42; and that "no model of record is re-scored through any of them", for E6 seed 42 and the PTQ of E3 and of E3-R2 scored on VAL through the named groups and, if a group is adopted, for E6 seed 42 scored once on TEST through it. Nothing here is applied to a model of record in training. The numbers are exploratory, are never a value of record, and replace, amend or select nothing of record. AM-24 item 11(j)'s B3 is unchanged and is not run here.

3. **The candidates for the highest all-INT8 student at seed 42.** Seven candidates: six new runs (T1 to T4, E6-R2-M and N2), each on its own A40 pod at seed 42, in the student image of record (b80b645d…; src/quant/qat.py:105), as D was trained (DL-256) (the pod kit passes and checks it; LAM29-FIX-1, LAM24-FIX-1), and D (AM-24 item 11(i)), already made.
   (a) **T1 to T4.** Parent: E3-R2 seed 42's best.json checkpoint (sha256
       da70d82fcba6543488d6748691fbe9f56a4bf8c29b1c9d29d92f0d5287291ef4; DL-136), at seed 42. Recipe: E6's QAT recipe of record (AM-4 and AM-4a, as AM-21 amends them: 15 epochs × 335 steps, batch 16 with drop_last, SGD with momentum 0.9 and weight decay 1e-4, cosine with T_max 5,025, no EMA, BN frozen at the top of epoch 11, observers frozen at the top of epoch 13; clip 5.0, DL-139), with one term added to the QAT loss of record:
       factor × 0.5 × logit_kd_kl(student logits, teacher logits). The term is E3's own logit-KD term (src/training/losses.py logit_kd_kl; λ 0.5, DL-06) at E3's temperature, T_LOGIT = 4 (src/training/train_distill.py:142). The function's own T² factor (losses.py:125) is the only T² scaling; none is added. The student's logits are the prepared student's head_logits tap (the head's ff_add), a fake-quant tap as E6-KD takes it (src/quant/qat_kd.py:9-10); the teacher's are the same point of the FP32 copy; both are on the logit map's own grid (64 × 64 for a 512 × 512 input), and the mask is losses.downsample_validity(target, that grid), as E3's term builds it. The term is not ramped: its weight is constant from the first step (RUN4-RAMP-1; src/quant/am29.py ramp 1.0, as AUDIT-LAM29-1 Q2 found, MEASURED); CE + Dice is never ramped. The teacher is a frozen FP32 copy of the same checkpoint, in eval mode, with no gradient and outside the optimizer; it sees the student's input batch, and building it draws nothing from the global random stream (AUDIT-LAM29-1 Q2: at weight 0 a T run's rows and states are bitwise run_qat's, MEASURED). There is no SegNeXt-B
       term and no projection. (factor, learning rate): T1 (0.5, 3e-4), T2 (0.5, 6.25e-5), T3 (1.0, 3e-4), T4 (1.0, 6.25e-5), so the term's weight is 0.25 for T1 and T2 and 0.5 for T3 and T4. The rate is the starting rate of every parameter group, and the cosine of record runs from it. Their comparator is AM-28's E6-R2 (the same parent, recipe and seed, no term, 3e-4); T2 and T4 differ from it in two things, and no difference among T1 to T4 is read as the effect of the factor or of the rate alone. 3e-4 is the QAT rate of record; 6.25e-5 is torchvision's
       MobileNetV3-Large QAT rate (1e-3 at 8 × 32) scaled linearly to batch 16. No value is claimed
       ideal, and T is not swept.
   (b) **E6-R2-M** (lane L-AM24 item N2R2, run ID x-n2r2-s42): AM-28's E6-R2 (AM-23 item 3(a), E6-E2's
       recipe, with its parent check) with AM-24 item 11(e)'s change: the ten sites of item 11(b)
       fake-quantized on their input's grid, and TF32 off for cuDNN and matmul. Its comparator is AM-28's E6-R2 at the same seed; if that run has no block B record by item 9(c)'s time, E6-R2-M is reported without a comparator and without a difference, and nothing is put in its place. It differs from E6-R2 in the ten sites and in TF32 together, as one configuration (AM-24 item 11(e)); the difference is never read as the effect of either alone. It is named "the matched graph with TF32 off" (AUDIT-LAM24-2 Q8). After both runs, a kit step compares E6-R2-M's run_meta code_files_sha256 with AM-28's E6-R2's, and their train rows' batch_sha256 step by step; the row says "batch-matched" or "recipe-matched, not batch-matched" (LAM24-FIX-4).
   (c) **N2** (E6-E2-M; AM-24 item 11(e); run ID x-n2-s42), exactly as that item registers it, except as item 3(h) says. Its parent is E2 seed 42's best checkpoint (sha256 73dbc32dfc988124a9b81df24abd97c526f927ac2b094996411d174e89d32f06; DL-109), whose VAL is a post-selection value. Its comparator is E6-E2 of record, 0.35132896900177 (DL-146).
   (d) **D** (x-d-n3-s42; AM-24 item 11(i); DL-256): the QAT of N3 under E6-E2's recipe, already selected at epoch 5 with converted VAL 0.3556724190711975, a value known when this rule was written (POOL-D-1). Its artifact is converted/e05_int8_qnnpack.torchscript.pt, sha256 deea7036f6fcbaeb8fcdf0f4460079db2366b56ca29418b80166e07259f4308c, from the checkpoint epoch_ckpts/e05.pt, sha256 780734cd293eff397c440b621a60b9f83a90659775d7573149740185994174e8 (DL-256). It is a candidate only; nothing of it is rerun or re-selected. Its parent N3 gets no TEST look, so D is reported without a parent difference on TEST. The registered pipeline excludes E2-X (AM-18 item 3(a); AM-23 item 3(a)), and a sentence about D or N3 says so (AM-24 item 11(f)). D is a candidate only if, before block B of the first new run starts, its artifact reproduces 0.3556724190711975 on VAL through item 8(a)'s path (a dry run of item 8(b)), entered in a decision-log row; if it does not, D is reported beside the candidates, is not one and gets no look.
   (e) **Selection within a run.** Each new run's epoch is the one with the highest all-INT8 converted VAL all-class mIoU of its 15 epochs, ties to the earlier, an epoch whose checkpoint state is not finite excluded (AM-4a item 2, as AM-21 item 2 amends it), as AM-23's rule selects: configs/qat_selection_rules_am29.json (sha256 1f1f9a43097a88b9e02c83cf1481773507fa87f06950b4566e26cdfc227d28c7) for T1 to T4, and AM-23's file (sha256 e299941524968f143359d154566930819cd064152691395fb3647f4de0d98f3d; DL-146) through lane L-AM24's block B for E6-R2-M and N2. Fake-quant VAL never selects. A run with no convertible epoch has no model and is not a candidate. Before L-AM29's block B scores its first run, the evaluator it calls scores E6 seed 42's converted artifact of record once, in block B's setting, and must give 0.33082112669944763 exactly, so that its values and lane L-AM24's are on one scale; if it does not, that block B does not start until a decision-log row states the cause and the check passes.
   (f) **The shown student.** It is the candidate with the highest selected all-INT8 converted VAL, compared on the recorded values, unrounded; ties go to the earlier in the order T1, T2, T3, T4, E6-R2-M, N2, D. A new run is a candidate only if its block B is complete by 12:00 on 2026-11-20: every epoch converted and scored and its selection record written, by the kit's log. For E6-R2-M, block B is complete when x_blockb.json records convert, score, select and finalize, each with exit 0, selection_rules.ok true and a float fake-quant VAL of the selected epoch; its fake-quant-off VAL is not produced ([fqoff_stage_not_in_scope]: src/eval/artifacts.py FQOFF_STAGES holds no E6-R2), and block B's exit 3 with that reason is its expected end (AUDIT-LAM24-2 F3; AUDIT-LAM29-1 F-10). A run that is late, not launched, not cleared (item 3(g)), aborted or without a model is not a candidate; its slot line is item 12's, and nothing completed later changes the shown student. If no new run is a candidate, D is the shown student if it is a candidate (item 3(d)); if nothing is a candidate, there is no shown student, no look is made for one, and the slots that name it keep their pre-written lines (item 12). The student is written as "the highest of the candidates on VAL (k candidates, n VAL scorings)", with k and n counted from the records (seven and 105 if all seven are candidates) and the runs that were not candidates named; never "best", and never "the highest all-INT8 student of the study": AM-28's E6-R1 and E6-R2 are not candidates, and if either has the higher converted VAL the section says so.
   (g) **The condition of N2 and E6-R2-M** (RUN-N2-1; AM-24 item 4). Each launches only if a Fable audit of lane L-AM24 at the head that adds item N2R2 (AUDIT-LAM24-2) clears its code path (PASS, or PASS WITH CHANGES with every blocking change made and its sha256 checked by the orchestrator), and that audit is entered in a decision-log row, with the ten-site list by module (DL-251's records rule), before this amendment's first pod launches. The list must be the ten sites of AM-24 item 11(b): the eight SE global average pools, the head's context pool and its one quantized bilinear interpolate; with a different set neither run is launched. Each run's row names its run-time substitution (DL-251). A run whose path is not cleared by then is not run and is entered with that reason; this audit never delays another run. Completion decides, never a value.
   (h) **AM-24 item 11(e)'s order.** For N2 and E6-R2-M, item 11's launch order ("N4 and B1 first") and item 11(e)'s "It launches after item 11(b)'s record is entered" are amended: they launch without item 11(b)'s record, and B1 stays not run (DL-250). For N2, AM-24 item 12's "An item not launched by the end of 2026-11-11 goes to December" gives way, and DL-250's "not run now" and its December track are superseded. In place of item 11(b)'s residual, each run's own fake-quant VAL in training minus its converted VAL is reported at each of its 15 epochs, beside the same gap of its comparator at the same epochs where the comparator exists (E6-E2's of record, QGAP-1; AM-28's E6-R2's). The section gives the largest absolute gap of the 15 and the comparator's range; it says "closes the gap" of no run, and "reduced" only where the absolute gap is smaller than the comparator's at all 15 epochs. From what N2 may show, "against item 11(b)'s ceiling" is dropped; neither run shows a site's or TF32's share of the gap, which item 11(b) would measure.
   (i) **E3-R2 as a QAT parent.** These runs are exploratory and register no arm and no E6-X. AM-23 item 3(b)'s condition for R2 holds (0.3842073380947113 > 0.36337557435035706; DL-136). E6-R2-M takes the condition tool's record (reports/arms/e6x_condition_R2.json, which AM-28 makes) where E6-R2's loader requires it, through a checkout of master at 9bb8502f4c0c415e564585b00af3ad7f4c0a336b given as its records root, with the record's sha256 73ee7e984db08488a3c805b5ee28bf91ce6633b09c2e5c0062fcf1fb3dce5449 and its RECORDED row DL-272, not DL-136 (AUDIT-LAM24-2 Q3 and F5); AM-28 committed both on 2026-11-16. AM-23 item 3(e) is unchanged: AM-28's E6-R1 and E6-R2 train with the QAT code of record, which this amendment's lanes leave byte-identical (State). An aborted, diverged or non-finite run of this amendment is handled by AM-24 item 6 (item 1). AM-18 item 3(a)'s and AM-23 item 3(a)'s exclusions (no E2-X, E4-X or E5-X, no seeds 43 or 44, no robustness or efficiency scoring; E6-X only as AM-23 item 3 registers it) stand for the registered pipeline and are unchanged, as for AM-24 item 11(f): T1 to T4 and E6-R2-M show nothing about the registered pipeline, and a sentence about them says that it has no such run.

4. **A3: distillation during QAT at seeds 43 and 44.** E6-KD's recipe exactly (AM-3; DL-39; DL-51; src/quant/qat_kd.py), at seeds 43 and 44, in the image E6-KD of record ran in (the KD image, sha256:cb413304e2445e5c8ac3786f7a370f2ed05a07d11843b11687bb9eb23dc32c2b): the parents are E3 seed 43's and seed 44's best.json checkpoints of record (sha256 f4d6f689d5545fb222fc9cb706c8143e5c04dff2082e86135dfdcabab4fc9a0e, e3_student_best_iter72000.pt, and 6585ed09398ec8225a2d49304e1e5d8611b585456ac3e7c111eb1744c313363b, e3_student_best_iter60000.pt; DL-218), the parents of E6 of record at those seeds (AM-4a item 5), each with its own projection.pt (sha256 a0ee72d87336feccefc05c8de148ae4730e041a2dd6c1e5856bb74487d4fd816 and db0da3205d5ad6d9ff4e052d9c2109d3355f932ed6abb90ea790e71d791e6ba7, read from their keep tars by the parents kit and entered in DL-276; the pairing of DL-51, per seed), at their source seeds; the teacher of record on its M4-KD stream, begun as the code of record begins it (begun from the fixed M4_NMF_SEED once after set_seed, src/quant/qat_kd.py:529-532, so the stream does not depend on the run's seed; REPOSITORY-PROVEN); every distillation weight 0.5× E3's (0.25, 12.5 and 1.5); T unchanged; learning rate 3e-4; the epoch selected by configs/qat_selection_rules_am29.json (sha256 1f1f9a43097a88b9e02c83cf1481773507fa87f06950b4566e26cdfc227d28c7), which the lane registers for all nine AM-29 arms, with AM-23's epoch rule (strict greater, ties to the earlier, a non-finite epoch excluded; AUDIT-LAM29-1 Q6), not by E6-KD's configs/e6kd_selection_rules.json (sha256 5acad295ffd71ea7630bf10184d0ae0f959a395ed7a27306b23f7dc86c847304; DL-171); no finalize, as for E6-KD. For these two runs AM-3's "E6-KD runs at seed 42 only" (DL-39) gives way, and with it the trigger file and the seed-42 parent binding of the code of record, which do not exist at seeds 43 and 44. With E6-KD seed 42 of record they give three seeds of E6-KD − E6; the two new seeds are also read alone (item 11), because seed 42's difference was known when these runs were chosen.

5. **The learning-rate runs.** Plain QAT, E6's recipe of record, from the parents of E6 of record, E3 seeds 42, 43 and 44's best.json checkpoints (sha256 4baa5bad682995091b66c67fb2d2ce467b3f139e02cc5a5cc62c243fe00f1a0d, DL-121; f4d6f689d5545fb222fc9cb706c8143e5c04dff2082e86135dfdcabab4fc9a0e and 6585ed09398ec8225a2d49304e1e5d8611b585456ac3e7c111eb1744c313363b, DL-218), each at its source seed, in the student image of record (the pod kit passes and checks it; LAM29-FIX-1, LAM24-FIX-1), at learning rate 6.25e-5 as the starting rate of every parameter group, everything else as E6 of record; the epoch selected by configs/qat_selection_rules_am29.json, as item 3(e). They are compared with E6 at seeds 42 to 44 (State).

6. **Step 2: mixed-precision looks.** Only if item 2(e) adopts a group: two looks, inside item 8's session: E6 seed 42's selected checkpoint (item 2(a)) and the shown student's selected checkpoint, each converted with the adopted group by the code as audited before launch, labelled "mixed precision"; no epoch is selected again. Each such artifact is made and scored once on VAL, in block B's setting, before item 8(b)'s dry runs, and it enters item 8(c)'s manifest by sha256; that VAL value selects nothing. If the audited code cannot convert the shown student's checkpoint with the adopted group, that look is not made and S29-6 says so; no code is changed for it. Nothing is chosen from these looks, and the all-INT8 look stays the shown student's value. If no group is adopted, there is no Step 2.

7. **Pods, costs and stops.** One A40 pod per run. A pod launches only between 08:00 and 17:00 +08:00
   and is stopped by hand at its end, since a pod's own key cannot stop it (POD-TIMING-1). Each pod's kit passes 12 loader workers and its run's image (the student image b80b645d…; for A3 the KD image cb413304…) and stops the run unless its first run_meta row shows the launch profile of record (AUDIT-LAM29-1 section 6.3; AUDIT-LAM24-2 section 5.3; LAM29-FIX-1, LAM24-FIX-1). A run stopped by an infrastructure cause is relaunched once, identical, as AM-24 item 6(a) says, if the relaunch can start in these hours by 17:00 on 2026-11-19 (item 9(b), whose rule for a pod launched after 10:00 on 2026-11-18 holds for a relaunch too) and billed RunPod spend plus the relaunch's planned cost stays at or below USD 35 (BUDGET-2), faults taken in the order they occur; otherwise the run is entered as not completed. Never because of a value. DL-250's budget (USD 67, no further recharge) covered AM-24's plan; these pods are paid under BUDGET-2, Ice De Luna's decision of 15 Nov 2026. Planned spend, AM-28's two pods included, is
   about USD 31.67 for 13 pods (INFERRED).

8. **TEST looks.** Fixed here, before any training. In one session on the laptop, after every VAL
   choice of this amendment is entered in a decision-log row on master: the shown student's selected all-INT8 artifact; the selected all-INT8 artifact of A3 at seeds 43 and 44 and of the learning-rate runs at seeds 42, 43 and 44, each only if its block B is complete by item 9(c)'s time; and item 6's two looks if a group is adopted. That is at most eight artifacts, each scored once. The number is fixed by completion and adoption alone: no look of the manifest (c) is left out, stopped or reordered because of a value. Two looks can fall on the shown student's weights, and a second on E6 seed 42's, as different artifacts: AM29-MS-1's "one per model" is read as one per artifact, as the fold of AUDIT-RUNPLAN-1 set it (18:28, 15 Nov 2026).
   (a) Each artifact is scored once on the full clean TEST split, under the canvas protocol and under the upstream PlantSeg protocol (AM-23 item 5). The canvas value is the look's value; the upstream value is printed beside it; neither replaces the other. The scoring runs on CPU, at batch 1 with one thread (DL-248), with the TEST session's single-run flags, in the TEST session's KD image (sha256:cb413304e2445e5c8ac3786f7a370f2ed05a07d11843b11687bb9eb23dc32c2b), with every TEST guard of the evaluator: --confirm-test-split and the expected checkpoint and converted sha256s. The evaluator is scripts/evaluate_model.py at dc40dd2. Where it refuses an artifact only because dc40dd2 does not know the artifact's stage, status or code identity (never for a guard on the split, the data root or a sha256), that look is made through L-AM29's scoring path at the head of lane/l-am29 that carries AUDIT-LAM29-1's fixes F-01 to F-03 and F-08 and no other change to the code the path runs (lane L-AM29-FIX; LAM29-FIX-4), named with its diff-only audit in a decision-log row before the session and before any dry run through it, after a decision-log row names the refusal. That path is used only if its audits show that it runs the evaluator's code of dc40dd2 with AM-29's stages registered in its own process alone, and that it keeps every TEST guard (AUDIT-LAM29-1 Q1 found that code unchanged but for the new src/eval/am29_score.py, MEASURED; DL-274); otherwise the look is not made. N2, E6-R2-M and D are scored only through this path, which binds each by its run ID; none is scored or labelled as an official artifact of a stage of record, and none stands in AM-28's E6-R2 slot or in E6-E2's (AUDIT-LAM29-1 F-11; AUDIT-LAM24-2 F7). The path of each look is fixed by its dry run (b) and written in the manifest (c) before any TEST file is read. The evaluator's gate result is recorded; every look is labelled exploratory, never official, and a mixed-precision artifact is labelled so.
   (b) The dry runs. Before the manifest is committed, each artifact to be scored is scored once on the full VAL split through the exact path of its look (the same evaluator, image, batch and thread setting), on a root without TEST. It must reproduce its recorded converted VAL exactly (D's artifact: 0.3556724190711975; a mixed-precision artifact: its VAL value of item 6). A difference of at most 0.0001 in mIoU is accepted only after a decision-log row states its cause (the image or the thread setting); a larger one blocks that look until a row states the cause and a repeated dry run passes, and if none passes before the manifest is committed the look is not made.
   (c) The manifest. After the dry runs and before the session, a manifest (reports/derived/am29_look_manifest.json) is committed on master with the VAL choices' row. It lists, in the order of scoring, each look's run ID, selected epoch, checkpoint sha256, artifact sha256, conversion (all-INT8, or mixed precision with the group), scoring path and dry-run value: the shown student; A3 at seeds 43 and 44; the learning-rate runs at seeds 42, 43 and 44; then item 6's looks, E6 seed 42 first. The session scores exactly these artifacts, each checked by sha256 before it is scored, and nothing else.
   (d) A look is never repeated, re-scored or replaced. A look that fails before its summary is written is made once more, after a decision-log row gives the cause. An interrupted session resumes at the first look without a summary (item 9(d)).
   (e) Dataset-level all-class and disease-only mIoU only. No per-image value is printed or kept by an AI session. If the evaluator writes a per-image file, the kit records its sha256 only: the file is not opened, analysed or committed, and no per-image statistic of these looks (no per-image mean, no BCa interval) is computed without a new amendment.
   (f) For these looks only, AM-19 item 1(c), AM-22 item 1(h), AM-24's rule that no exploratory item touches TEST (its opening paragraph and items 1 and 2) and AM-27 item 8 give way. For every other model they stand. The candidates of item 3 other than the shown student, N3, and every variant of item 2 other than item 6's two artifacts get no TEST look.

9. **Deadlines** (+08:00, by the clock, never by a result).
   (a) In force by 08:00 on 2026-11-18 (see the head).
   (b) Launch: a pod launches only in item 7's hours, once this amendment is in force and every audit of item 15 that covers it is entered: between 13:00 and 15:00 on 2026-11-16 if that holds by 12:00 that day, otherwise from the first such hour after it holds. If pods are short, the order is T1, T2, T3, T4, E6-R2-M, N2, A3 at seeds 43 and 44, then the learning-rate runs. The last launch session starts no later than 08:00 on 2026-11-18 and launches its last pod by 10:00 that day (PLAN-FINAL-3's "no launch after Wed 18 08:00" is read as the start of that session, since POD-TIMING-1 opens the day at 08:00); a pod that this item and item 3(g) allow, and that is not launched by then, is launched in the first of item 7's hours in which the cause of its delay has cleared, in the same order and no later than 17:00 on 2026-11-19; its decision-log row gives that cause, and whether or when it launches is never decided by a value. A pod not launched by 17:00 on 2026-11-19 is not run and is entered with that reason. Such a pod's results follow items 3(f) and 9(c) to 9(e) like any other run's (NO-CUT-1, which moves, for such a pod only, PLAN-FINAL-3's "no launch after Wed 18 08:00" and its "for the defense and the revision only"). N2 and E6-R2-M launch only under item 3(g), whose time is the first pod's launch. The learning-rate runs launch only if the first pod launches by 17:00 on 2026-11-17.
   (c) Step 1 complete (its record written, with the adoption or none) and each run's block B complete (item 3(f)) by 12:00 on 2026-11-20. If Step 1 is not complete by then, no group is adopted and there is no Step 2. A run whose block B is not complete by then is not a candidate, gets no TEST look and keeps its slot line; what it completes later is VAL only and goes only to the defense and the final manuscript.
   (d) The VAL choices' row (each run's selected epoch with its checkpoint and artifact sha256, the candidates' values and the shown student, Step 1's record and its adoption), the dry runs and the manifest (item 8(b) and 8(c)) before the TEST session; the session finished by 22:00 on 2026-11-20. If it is not, it is held or finished once, under item 8's rules and its one manifest, by 12:00 on 2026-11-26; every look of the manifest not yet made is then made, in order, whatever the looks already made show, and those results go only to the defense and the final manuscript. No TEST look is made after that, or outside the manifest, without a new amendment.
   (e) The records commit by 12:00 on 2026-11-21, the manuscript's cut (AM29-MS-1); the slots filled by 22:00 that day. A result whose records reach master later goes to the defense only if they are on master by 12:00 on 2026-11-26 (MVA-TIME-2), and to the final manuscript after it; never into the manuscript submitted by 2026-11-23.

10. **The laptop's order** (one kit at a time). AM-28 first and never delayed: its block B, VAL dry run, looks and records as AM-28 sets them. Block B of this amendment's runs starts only after them or, for an AM-28 step that is not run or is void, after the decision-log row that closes it. Step 1 runs once this amendment is in force, whenever the laptop is free of AM-28's work (for example while the pods train), and never delays an AM-28 step (TIMELINE-2). Then block B of the candidates in the order T1, T2, T3, T4, E6-R2-M, N2; then A3 at seeds 43 and 44; then the learning-rate runs at seeds 42, 43 and 44; then item 8(b)'s dry runs; then item 8's session. The order is not changed because of a value. Block B is AM-24 item 10(b)'s (CPU, the student image b80b645d…, 8 threads: DL-251's card fix 5), with the selected epoch's fake-quant VAL recorded and, for N2 only, its fake-quant-off VAL (item 10(b); card fix 1): the pinned evaluator's fake-quant-off precision takes E5, E6, E6-E2 and E6-KD only (src/eval/artifacts.py), so for the other runs the gap per epoch is built from the telemetry's fake-quant VAL and the selection record's converted values, and DL-176's four-way table is complete for the N2 and E6-E2 pair only (AUDIT-LAM29-1 F-15; AUDIT-LAM24-2 Q8). Block B passes 8 threads with OMP_NUM_THREADS=8, and every score row is checked for 8 threads, a clean code identity and the image digest (AUDIT-LAM29-1 F-09; AUDIT-LAM24-2 F4).

11. **Reporting and the fallback, by completion only.** At 12:00 on 2026-11-21 a run, step or look counts if it met item 9(c)'s or 9(d)'s time and its records are on master; otherwise its slot keeps its pre-written line (item 12). Every value is reported
    whatever it shows. Wording follows AM-24 item 7 as item 1 changes it: a result states its value, its difference from its comparator at the same seed and the seed spread of record as context; it may say that a hypothesis is "consistent with" or "not supported by" a run; a difference smaller than the comparator's seed spread is "within the observed seed spread"; never "significantly", "outperforms", "confirms" or "best"; a VAL-only result is not generalized to TEST or deployment; every INT8 VAL value is the best of 15 converted epochs, and the shown student's is the highest of the scorings that item 3(f) counts. Beside it the seed-noise scale of AM-16 item 2 is read (DL-99: s = 0.011045744504733232): a difference of two runs inside √2·s (1.56 pp) is "not distinguishable from seed noise" (AM-18 item 3(d)), with s (1.10 pp) and 2s (2.21 pp) printed as context; a difference of two three-seed means is read the same way against s·√(2/3) (0.90 pp, registered here), and of two two-seed means against s (1.10 pp). For items 4 and 5 the three per-seed differences are listed beside the mean, and for item 4 the mean of seeds 43 and 44 is also given alone. No scale licenses a claim of an effect: s is E1's FP32 spread at three seeds, and the INT8 students of record spread more (E6 0.3197 to 0.3490). A difference between two conversions of the same weights (items 2 and 6) holds for those weights only. No robustness, latency, size or efficiency claim is made (DL-16), and a mixed-precision model is never set beside an INT8 model's efficiency.

12. **The slots.** These are the slots that DL-269 (a) allows after the freeze, opened here. Every value
    comes from a committed record through the builder. One labelled section of Chapter IV after the
    registered results, "INT8 follow-ups registered after TEST (AM-29; exploratory)":
    - S29-1 Step 1's VAL table (groups G0 to G4, parameter and MAC shares, eligibility, adoption);
    - S29-2 the candidates' VAL table and the shown student's TEST look;
    - S29-3 A3's rows (VAL, TEST) with E6-KD − E6 at three seeds;
    - S29-4 the learning-rate rows (VAL, TEST) with their difference from E6 at three seeds;
    - S29-5 N2's and E6-R2-M's rows with their comparators and their gaps per epoch;
    - S29-6 Step 2's looks, or "no group adopted";
    - S29-7 one sentence in Chapter V, pre-written, with no value and no reading: "Exploratory INT8 follow-ups, registered after the TEST results were known (AM-29), are reported in Chapter IV's section "INT8 follow-ups registered after TEST"; no conclusion of this chapter is changed by them.";
    - S29-8 two glossary lines, pre-written: "Mixed precision: a converted model in which a named group of modules is kept in FP32; such a model is never called INT8." and "Matched graph: QAT in which the ten sites of AM-24 item 11(b) are fake-quantized on their input's grid, as the converted model computes them.";
    - S29-9 the rows this amendment adds outside the section (the amendment list, the run-record table and Table B.6's entries, in Appendix B).
    Each slot's pre-written lines, used by completion alone. For a run or step that was made and missed item 9(c)'s, 9(d)'s or 9(e)'s time: "Not completed by the times that AM-29 set for the manuscript (scoring by 12:00 on 20 November 2026 and records by 12:00 on 21 November 2026, +08:00); a result completed later is reported at the defense or in the final manuscript." For one that was not made: "Not run ([the launch time had passed | the code was not cleared before launch | a required record was missing]; AM-29); no result exists." For Step 1 stopped at item 2(c): "Step 1 was stopped at its reproduction check; no value counts and no group was adopted." Each slot fill is recorded in the decision log (DL-269 (a)). AM-24 item 12's cut is amended for these slots only. AM-24 item
    8 is amended for these results only: they may enter the MVA 2027 paper labelled as here, each TEST
    value as one look registered after TEST.

13. **Disclosure** (pre-written for Chapter 4, passive voice). "The runs and TEST evaluations in this
    section were registered after the TEST results of the study were known (amendment AM-29). They
    were chosen after the TEST results of E6-KD and E3-R2 were known, on the group's decision, and they
    are exploratory. The student shown is the highest of [k] candidates on the validation split ([n] validation scorings), and its INT8 artifact was evaluated on TEST once. [A mixed-precision conversion was adopted on the validation split by a margin fixed beforehand, and the same weights were evaluated on TEST once more under it.] [One candidate (D) had been trained and scored on the validation split under AM-24 before AM-29 was written, and its value was known when the candidates were fixed.] E3-R2, the parent of five candidates, was taken with its TEST value known. The eight pre-registered tests and the conclusions of the study are unchanged." The first bracketed sentence is used only if a group is adopted, and the second only if D is a candidate; k and n come from the records.

14. **Who sees what.** AM-27 item 6 applies to every step. No AI session opens a TEST image, a mask, a
    per-image file, the cache or the identities of S. Kits print counts, hashes and PASS or STOP lines, as AM-27 item 6 says, and, added here, the dataset-level values of items 2 to 8; none prints a per-image value.

15. **Kits and audit.** Each step runs from a kit outside the repository that names its code by commit
    and sha256, audited before use (DL-24) and run by Ice De Luna after the orchestrator's GO. This text was audited by AUDIT-AM29-TEXT-1 (Fable 5.2; PASS WITH CHANGES, 15 Nov 2026), and confirmed in its v2 (CONFIRMED WITH CHANGES, 16 Nov 2026); the fixes of both are folded in (v3, sha256 d5eda958936447eccc141a164ad5173663d8219de17cda10d088b8d04054870c). L-AM29's code is audited by AUDIT-LAM29-1 and lane L-AM24's by AUDIT-LAM24-2 (Fable), each entered in a decision-log row before any launch it covers.

16. **What does not change.** No run, selection, artifact, value, test, threshold or conclusion of
    record. E6 and E7 of record stay built from E3. AM-28 is unchanged. Chapters I to III are untouched
    (DL-20), and Chapter V's conclusions are unchanged.

17. **Why.** On VAL at seed 42 the INT8 student of record loses 3.25 pp to its FP32 parent (E3's CPU score 0.36334073543548584 against E6's converted 0.33082112669944763; DL-171). In the two runs where it was measured, E6-E2 and E6-KD, about half of the loss at the selected epoch is the gap between the QAT graph and the converted model (1.87 of 3.62 pp and 1.56 of 3.13 pp; QGAP-1). Step 1 looks for the loss by module group at no pod cost. The candidates try three levers at seed 42, with no test: distillation from the FP32 parent during QAT and a lower QAT rate, from E3-R2 (the FP32 student with the highest TEST value in the State; on VAL, N3 and E2 seed 42 are above it), and a training graph matched to the converted model, from E3-R2 and from E2 seed 42. They give the highest all-INT8 converted VAL among the candidates, not of the study. A3 checks distillation during QAT with the teacher of record (E6-KD's recipe), and the learning-rate runs check the lower rate, each at three seeds, as a method claim in the MVA paper needs (AM-24 item 8); the parent-teacher term and the matched graph are tried at one seed only.

## AM-29a — One more candidate for AM-29's shown student: E6-R2-MT, the matched graph with TF32 off and the parent-teacher term, at seed 42 (amends AM-29 items 3, 3(e), 3(f), 3(g), 3(h), 7, 8(a), 8(c), 8(f), 9(b), 10, 11 (one reading scale), 12, 13 and 15, for this run only, and applies AM-29 items 1, 3(b), 3(i), 6, 8(b), 9(c) and 9(d) to it; through AM-29 item 3(f) it can change which candidate is the shown student, and so which artifact gets that look; extends to this run and its looks, and to nothing else, what AM-29's head amends "for these runs and looks only"; amends no run of record; adds no test; changes no registered analysis and no result of record)

Dated 2026-11-16. Status: DRAFT (OK by Ice De Luna under the group's delegation on 2026-11-16, in the words "lets add that also" at 20:28 (+08:00), and in his instruction at 20:35 to put the added run into AM-29 and to start its code; the orchestrator's rulings AM29A-1, which supersedes QUANT-METHOD-1's "no amendment" for this one run, BUDGET-6's budget clause for it and GO-LAM24-ADD3-1 (ORCH-8, 16 Nov 2026), and AUDIT-FALLBACK-1 and AM29A-3 for v3's one change (ORCH-8, 16 Nov 2026), with Ice De Luna's OK by his GO for this commit; its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, and only if that is no later than 12:00
  +08:00 on 2026-11-17 and before block B of any AM-29 run has scored an epoch, before any group G1 to G4 of AM-29 item 2 has been scored, and only if the sha256 that the State gives for this text was recorded before the first AM-29 pod launched. No AM-29 VAL value, in training or converted, is read before this commit reaches the remote (AM29A-1); a value that a kit prints or that is read before then is listed in the commit's decision-log row. Whether and when this text is committed is never decided by a value, and no AM-28 or AM-29 step waits for the commit. If its commit reaches the remote later, or one of these conditions fails, it is void: E6-R2-MT is not run, and AM-29 stands unchanged with seven candidates. Before it is in force no pod is launched for E6-R2-MT. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after AM-29's commit.** This text was written after AM-29's commit reached the remote (master d3a8cbdc52af034b5f749a5d5c74c6a48e7d2694, 19:04 +08:00 on 2026-11-16) and after the in-training VAL values of AM-28's two runs were read (State). It was fixed before any AM-29 run launched (AM-29's pods launch from 08:00 on 2026-11-17) and before any AM-29 value existed, except D's (DL-256), which AM-24 made and AM-29's State lists. For E6-R2-MT and its looks this is the amendment that AM-24 item 2 requires, as AM-29 is for its own runs and looks. The run was added on Ice De Luna's decision at 20:28 on 2026-11-16. It followed his question at 20:23 on the quantization method and the orchestrator's ruling QUANT-METHOD-1 at 20:25, which had kept AM-29 unchanged and which AM29A-1 supersedes for this one run. That ruling had named the one option that AM-28's in-training values suggested (a later or no BN freeze, since E6-R2's in-training VAL fell at the freeze) and had kept it out as post-hoc; no setting of this run comes from those values. The run joins two changes that AM-29 had already registered (items 3(a) and 3(b)), for which AM-29 item 17 gave its reasons from values known when AM-29 was written (QGAP-1; DL-171). Its settings are taken by rule from two of AM-29's candidates, never from a value.

State at amendment (as of the commit).
- Every decision-log row up to DL-277 is known, AM-29's rows DL-273 to DL-277 among them, as is DL-279, committed with this text beside the commit's decision-log row, and everything AM-29's State lists, the TEST results of record among them: E3-R2, this run's parent, is taken with its TEST value (41.72%) known, as it was for AM-29's five candidates from it.
- This text was fixed at 00:06 +08:00 on 2026-11-17 (v3, sha256 259d952edbd0b1156dd8df6a9d6d8d66322a05d8776db451efa8f9305ae169bb, the file with its at-commit marks in place), after AUDIT-AM29A-V3-1 and before the first AM-29 pod launched, and that sha256 was entered in the orchestrator's ledger when it was fixed. After that only these marks were filled, here and in item 10. Its v1 (sha256 f464ac7df6e763cf928056a5634c36cf400973c98906dc9e24a2902aa23e0ecb) was fixed at 20:44 +08:00 on 2026-11-16, and its v2 (sha256 839004615f064aa375562a10e954e3d1dc68ce5b39cdd92e1ef676d4a42fa03d) at 23:01 +08:00 on 2026-11-16; the changes from v1 to v2 are AUDIT-AM29A-TEXT-1's, and that audit read no AM-28 or AM-29 value beyond those listed here. v3 makes one change, in item 4: AUDIT-LAM24-3 may run on Opus 5.5 at max only while the Fable 5.2 limit that DL-279 records stands, since the Fable 5.2 allowance of the account on which the orchestrator runs its audits had run out by about 23:35 +08:00 on 2026-11-16 and, by the API's answer, resets at 18:00 +08:00 on 2026-11-22, after item 4's deadline. The Status line, this State and item 10 record the change, and AUDIT-AM29A-V3-1's fixes are folded in. The change comes from that limit alone: no value of any run beyond those listed here was read for it, by the orchestrator or by AUDIT-AM29A-V3-1.
- AM-28's E6-R1 and E6-R2 ran on 2026-11-16 and are complete: 15 of 15 epochs, finite, with no non-finite step and no step error (their pod captures and their telemetry, sha256 acf58deea1f0f3c0aa367dd4afeff5d3b23560158c5465cd486f48e1e614de90 and 21e83b8a515ab34589952ae691948ed547deaa763c0db0511644ba99e9adbca6). Their in-training fake-quant VAL all-class mIoU (each epoch_end row, given here to six decimals; training-time values that select nothing) was read at about 19:30 +08:00 on 2026-11-16, after AM-29's commit reached the remote:
  - E6-R1, epochs 1 to 15: 0.337755, 0.344322, 0.351044, 0.348098, 0.339545, 0.359272, 0.346739, 0.340925, 0.343785, 0.349796, 0.352878, 0.351719, 0.340996, 0.349722, 0.351075.
  - E6-R2, epochs 1 to 15: 0.352321, 0.363623, 0.366156, 0.366121, 0.368761, 0.365805, 0.371516, 0.359305, 0.366340, 0.371476, 0.356218, 0.356563, 0.357687, 0.358029, 0.353791.
  Read in the same session (the orchestrator's ledger, 19:34 +08:00 on 2026-11-16): in both runs the clipped steps per epoch rose from 8 to 28 in epochs 1 to 10 to 52 to 94 in epochs 11 to 15, after the BN freeze; the runs took 1.88 and 1.87 hours; and, from the telemetry of runs of record, the highest in-training fake-quant VAL and the value at epoch 15 of E6 at seed 42 (0.3556, at epoch 15), at seed 43 (0.3742 at epoch 9; 0.3680) and at seed 44 (0.3322 at epoch 14; 0.3301), and of E6-E2 at seed 42 (0.3758 at epoch 7; 0.3574).
  Their block B had not started when v1 of this text was fixed. Every converted VAL value and every TEST value of either run that has been read when this commit reaches the remote is listed in the commit's decision-log row, which also gives how far their block B and their looks had gone; from the writing of that row until the commit reaches the remote no further value of theirs is read; and this text is not changed for it.
- No AM-29 run, conversion or score existed when this text was fixed. If an AM-29 value is read before this commit reaches the remote, the commit's decision-log row lists it, and this text is not changed for it.
- The code. Lane L-AM24-ADD-3, branch lane/l-am24-add3 from lane/l-am24 at e11073a0c6038fb5abd8a7423aa5d29f55ff0f1a, is to add item N2R2T (this run), by its prompt (lam24_add3_prompt_20261116.md, sha256 942e3e34e2f9a9a6042dec9a880ce5710cb548a817a35fb3fe8ca0b8cd58a23f; its GO was given at 20:38 +08:00 on 2026-11-16): N2R2's path (AM-29 item 3(b)), with L-AM29's SelfTeacher and t_logit_kd copied with their bodies unchanged and run_am29_qat's loop bound to stage e6-r2, all from src/quant/am29.py at 2a94019f4dc11b8c0b543107e026ecb5ecc108c5. What its head holds is what AUDIT-LAM24-3 records (item 4), and nothing here stands in for that audit. It changes nothing that AM-29's eleven pods or their block B run: they use lane/l-am29 at 2a94019f and lane/l-am24 at e11073a0 by their sha.

No test is added to the Holm family. No test, threshold, family member, recipe of record, seed of
record, selection rule of record, teacher of record or result of record changes. AM-28 and AM-29's rules for its other candidates and runs are unchanged.

1. **Labels.** As AM-29 item 1: E6-R2-MT is exploratory and descriptive, outside the Holm family, never a parent and never a value of record. Where AM-29 item 1's labels name "AM-29", its labels name "AM-29 and AM-29a": a result reads "exploratory; registered after TEST (AM-29 and AM-29a); VAL (846 images); seed 42; not evaluated on TEST", and for an artifact with a look of item 7 the last words are "evaluated on TEST once". It is a third run on lane L-AM24: like N2 and E6-R2-M it keeps that lane's labels in its files (amendment AM-24, split val, test_scored false), and its decision-log rows and the record of any look name AM-29 and AM-29a. AM-29 items 3(h) and 3(i) hold for it as for E6-R2-M: it launches without AM-24 item 11(b)'s record, it shows no site's or TF32's share of the gap, and it shows nothing about the registered pipeline. What AM-29's head amends "for these runs and looks only" is amended in the same way for this run and its looks, and for nothing else.

2. **The run: E6-R2-MT** (lane L-AM24 item N2R2T; run ID x-n2r2t-s42). AM-29 item 3(b)'s E6-R2-M exactly, which is AM-28's E6-R2 with AM-24 item 11(e)'s change (the ten sites of AM-24 item 11(b) fake-quantized on their input's grid, and TF32 off for cuDNN and matmul), with its parent check and records-root inputs as AM-29 item 3(i) gives them. To its QAT loss one term is added: AM-29 item 3(a)'s term at T1's values exactly.
   - The term is factor 0.5 × 0.5 × logit_kd_kl(student logits, teacher logits), so a weight of 0.25, at T_LOGIT = 4. The student's logits are the prepared student's head_logits tap, a fake-quant tap. The teacher is a frozen FP32 copy of the same checkpoint, made before the student is prepared: it is never prepared, it holds no observer, no fake-quant module and none of the ten sites, and the site substitution does not reach its forward pass. It is in eval mode, with no gradient, outside the optimizer and outside every epoch checkpoint, and it is fed the student's input batch; building it draws nothing from the global random stream. TF32 is off for the whole process, so for the teacher's forward pass too: that is the one configured difference between this run's teacher and T1's. The mask is losses.downsample_validity(target, the logit grid). The term is not ramped.
   - The rate is 3e-4, the QAT rate of record, with the cosine of record from it.
   - Everything else is E6-R2-M's: parent E3-R2 seed 42's best checkpoint (da70d82fcba6543488d6748691fbe9f56a4bf8c29b1c9d29d92f0d5287291ef4; DL-136), seed 42, the student image of record (b80b645d…), 12 loader workers and the launch profile check (AM-29 item 7), one A40 pod.
   - Why these values: the rule is "E6-R2-M with one thing added, and T1 with one thing added". The rate is not a choice: it is E6-R2-M's own rate, 3e-4, the QAT rate of record, and T2's or T4's rate would add a second difference from E6-R2-M. Of the two factors at that rate (T1's 0.5 and T3's 1.0), the factor is the half weight of E3's term that A3 and E6-KD use (AM-29 item 4: "every distillation weight 0.5× E3's"), and T1 is the first candidate in AM-29's order. The rule was fixed when no AM-29 value existed. No factor or rate is swept, and no second run of this kind is added without a new amendment.
   (a) **What it shows.** With AM-28's E6-R2 (neither change), T1 (the term only) and E6-R2-M (the graph only), E6-R2-MT completes a 2 × 2 at seed 42 (the same parent, recipe and seed). The four are reported together: each run's selected converted VAL; E6-R2-MT's differences from E6-R2-M and from T1; and the interaction contrast, E6-R2-MT − E6-R2-M − T1 + E6-R2. These are descriptive values at one seed, each run's value the highest of its 15 converted epochs (AM-29 item 11), and none is an estimate of an effect. A difference of two runs inside √2·s (1.56 pp; AM-29 item 11) is "not distinguishable from seed noise". The interaction contrast is a sum of four runs: it is read the same way against 2s (2.21 pp; registered here, for this contrast only) and never against √2·s, and AM-29 item 11's "No scale licenses a claim of an effect" holds for it. Neither a difference nor the contrast is read as the effect of the term alone, of the graph alone or of the two together: the graph is one configuration with TF32 off (AM-24 item 11(e)), which in E6-R2-MT covers the teacher's forward pass too, and AM-29 items 3(a) and 3(b) give how T1 and E6-R2-M differ from E6-R2. The four runs come from three code paths (the code of record for E6-R2; lane L-AM29's runner and block B for T1; lane L-AM24's for E6-R2-M and E6-R2-MT), and the table names each run's path. After the runs, AM-29 item 3(b)'s kit step (LAM24-FIX-4) is also made for E6-R2-MT against E6-R2-M, T1 and AM-28's E6-R2, on their train rows' batch_sha256 step by step, and the table gives each pair as "batch-matched" or "recipe-matched, not batch-matched", or as "not compared" where a run's rows hold no batch_sha256; this step delays nothing. If a run of the four has no selected converted VAL on record by AM-29 item 9(c)'s time, every difference that needs it, and the contrast, is not reported, and nothing is put in its place.
   (b) **Its gap per epoch** (AM-29 item 3(h)): its fake-quant VAL in training minus its converted VAL at each of its 15 epochs, beside E6-R2-M's and AM-28's E6-R2's at the same epochs, in AM-29 item 3(h)'s words; "reduced" is said against a named comparator only, where the absolute gap is smaller than that comparator's at all 15 epochs.

3. **A candidate.** E6-R2-MT joins AM-29 item 3's candidates as the eighth. AM-29 item 3's opening sentence reads, for this purpose: "Eight candidates: seven new runs (T1 to T4, E6-R2-M, N2 and E6-R2-MT), each on its own A40 pod at seed 42, …, and D".
   (a) Selection within the run (AM-29 item 3(e)): AM-23's rules file (sha256 e299941524968f143359d154566930819cd064152691395fb3647f4de0d98f3d; DL-146) through lane L-AM24's block B, as for E6-R2-M. Fake-quant VAL never selects.
   (b) Completion (AM-29 item 3(f)): as for E6-R2-M. Block B is complete when x_blockb.json records convert, score, select and finalize, each with exit 0, selection_rules.ok true and a float fake-quant VAL of the selected epoch, by 12:00 on 2026-11-20; block B's exit 3 with [fqoff_stage_not_in_scope] is its expected end.
   (c) Ties go to the earlier in the order T1, T2, T3, T4, E6-R2-M, N2, E6-R2-MT, D. The shown student is written with k and n counted from the records: eight and 120 if all eight are candidates.
   (d) AM-29 item 3(f)'s sentence that AM-28's E6-R1 and E6-R2 are not candidates stands.

4. **Its condition** (as AM-29 item 3(g)). E6-R2-MT launches only if an audit of lane L-AM24 at the head of lane/l-am24-add3 (AUDIT-LAM24-3), on Fable 5.2 or, only while the Fable 5.2 limit that DL-279 records stands, on Opus 5.5 at max, clears its code path (PASS, or PASS WITH CHANGES with every blocking change made and its sha256 checked by the orchestrator), and that audit is entered in a decision-log row before its pod launches. The audit's record holds:
   (i) the run's ten-site list by module, which must equal AM-29 item 3(g)'s list, and its run-time substitution by the name bound, its module and the call it serves, since the run's loop is not the pinned run_qat (DL-251's records rule; DL-275); its launch lists the sites again from its own parent and stops on a different set, as N2's and E6-R2-M's do;
   (ii) a MEASURED check that at factor 0 the run's train rows and states are bitwise those of E6-R2-M's path;
   (iii) a MEASURED check that with the ten sites and the TF32 change both off they are bitwise those of T1's path (lane/l-am29 at 2a94019f);
   (iv) a MEASURED check that its term equals L-AM29's t_logit_kd to the last bit on a fixed batch;
   (v) every existing item of lane L-AM24 unchanged: the diff from e11073a0 changes an existing file only where it adds N2R2T to a list or a branch (read line by line), every pinned file of record is byte-identical, block B's path for N2R2T is N2R2's but for the item's name, and the lane's existing smokes pass unchanged;
   (vi) the teacher: it is built by a deep copy of the FP32 student that E6-R2's own loader returns, before prepare_qat_model is called; a MEASURED check that it holds no observer, no fake-quant module and none of the ten sites, that its logits on a fixed batch are bitwise the same with the ten sites installed on the student and without them, and bitwise those of L-AM29's SelfTeacher from the same weights, and that its parameters are in no optimizer group and in no epoch checkpoint;
   (vii) the full configuration, which checks (ii) and (iii) never run together: a MEASURED check, with the ten sites on, both TF32 flags off and factor 0.5, over at least 20 steps, that all ten sites are active in every student forward and none in the teacher's, that the student's logits are taken at the head's ff_add fake-quant tap, and that each step's logged term equals 0.25 × logit_kd_kl computed apart from that step's tapped logits, the teacher's logits and the mask, to the last bit;
   (viii) the mask: the fixed batches of (iii), (iv) and (vii) hold ignore-labelled pixels that do not fill whole cells of the logit grid, so that losses.downsample_validity is exercised, and the mask given to the term is the one run_am29_qat gives it;
   (ix) the parent: the real-run entry takes the parent through N2R2's own calls (n2r2_parent, then E6-R2's loader: read_tracked_selection, resolve_parent, am23_parent_binding with AM-29 item 3(i)'s records root, commit, record sha256 and row, and load_source), and nothing else loads a checkpoint;
   (x) the refusals, each MEASURED: a real run refuses every value but item 2's (factor 0.5 on E3's λ 0.5, rate 3e-4, seed 42, the parent's sha256, the ten sites on, both TF32 flags off, no ramp, T_LOGIT 4, the clip of record) and every smoke hook;
   (xi) run_meta: it records the item, the run ID, the term's fields (factor, weight, T, ramp, the teacher's checkpoint and state sha256), the copied functions' sources and sha256, the substitution, the TF32 flags and the launch profile.
   The audit's row names the lane's head, and a code change made after the audited head is covered by a diff-only audit entered before launch. The pod kit's key for this run and the block B kit's item for it are covered by the same audit, or by a diff-only audit entered before their use; a kit version that carries them is used for an AM-28 or AM-29 step only after that audit is entered, and until then that step runs from its kit as audited for it (AM-29 item 15). N2's and E6-R2-M's pods and block B stay at lane/l-am24 e11073a0 (DL-275). If the code is not cleared, with its row entered, by 12:00 on 2026-11-18, the run is not run and is entered "not run: the code was not cleared before launch (AM-29a)". This audit never delays another run. Completion decides, never a value.

5. **Pod and launch** (AM-29 items 7 and 9(b)). One A40 pod, in item 7's hours on 2026-11-18 only (08:00 to 17:00 +08:00), after item 4's row. It is launched in the first of those hours in which item 4's row is entered and the budget clause below holds; if pods are short in those hours, every AM-29 pod that AM-29 item 9(b) allows launches before it. Its decision-log row gives the time and the cause of any later launch, and whether or when it launches is never decided by a value. A pod not launched by 17:00 on 2026-11-18 is not run and is entered "not run: the launch time had passed (AM-29a)". A run stopped by an infrastructure cause is relaunched once, identical, as AM-29 item 7 says, within 2026-11-18's hours only and under the same budget clause; otherwise it is entered as not completed. It launches, and is relaunched, only if billed RunPod spend, its planned cost (about USD 2, INFERRED) and the planned cost of every AM-29 pod that AM-29 item 9(b) still allows and that has not launched stay together at or below USD 35 (BUDGET-2); otherwise it is entered "not run: budget (AM-29a)". AM-29 item 7's relaunch rule is unchanged, with faults taken in the order they occur. AM-29 item 7's planned spend becomes about USD 33.7 for 14 pods (INFERRED). Nothing in this item is decided by a value.

6. **The laptop** (AM-29 item 10). Its block B is the last block B: it starts only when every AM-29 run either has its block B complete or is entered as not run, not completed or without a model, and it never takes the laptop while an AM-28 step, Step 1 or an AM-29 block B is able to start. AM-29 item 6's VAL scorings, item 8(b)'s dry runs, the VAL choices' row and the manifest need every candidate's value, so they follow its block B as they follow every candidate's (AM-29 items 3(f), 9(c) and 9(d)): they start when its block B is complete, or as soon as it is entered as not run or not completed, or at AM-29 item 9(c)'s time if it is not complete by then. That is the one wait this amendment can add to an AM-28 or AM-29 step; it moves no time of AM-29 item 9, and the order is never changed because of a value. If its block B is not complete by AM-29 item 9(c)'s time, E6-R2-MT is not a candidate (item 3(b) here), and its VAL result goes only to the defense and the final manuscript (AM-29 item 9(c)).

7. **TEST** (AM-29 item 8). E6-R2-MT gets a TEST look only as the shown student. Then the shown student's all-INT8 look falls on it, and so does AM-29 item 6's mixed-precision look if a group is adopted, each as AM-29 items 6 and 8 give it for any shown student, with no code changed for it (AM-29 item 6). For those looks, and for no other, AM-19 item 1(c), AM-22 item 1(h), AM-24's rule that no exploratory item touches TEST and AM-27 item 8 give way as AM-29 item 8(f) says; for every other model they stand. AM-29 item 8's "at most eight artifacts" is unchanged.
   (a) E6-R2-MT is scored only through AM-29 item 8(a)'s path for N2, E6-R2-M and D (L-AM29's scoring path at the head of lane L-AM29-FIX), which binds it by its run ID, x-n2r2t-s42. Like them it is never scored or labelled as an official artifact of a stage of record, and it never stands in AM-28's E6-R2 slot. The binding is the one further change that AM-29 item 8(a)'s "no other change to the code the path runs" allows. It is made only once this amendment is in force; it only adds x-n2r2t-s42 to the run IDs the path accepts; and a diff-only audit shows that every other line the path runs, every other binding and every TEST guard are as AM-29 item 8(a) fixes them. The head that carries it is the head that AM-29 item 8(a)'s decision-log row names: one head serves D's dry run (AM-29 item 3(d)), every later dry run and every look.
   (b) E6-R2-MT is a candidate only if the head that AM-29 item 8(a)'s decision-log row names carries the binding. If that row was entered before the binding existed, a second row may name a head that differs from the first only by the binding, but only before block B of AM-29's first run starts, and D's dry run (AM-29 item 3(d)) is then made, or made again, through that head before that block B starts. After that the head is not changed for this run, and whether the binding is in it is never decided by a value. If the binding is not in it, E6-R2-MT is reported beside the candidates, is not one and gets no look, as AM-29 item 3(d) rules for D, and if its converted VAL is higher than the shown student's the section says so. No AM-29 dry run, block B or look waits for the binding.
   (c) AM-29 item 8(c)'s manifest lists it in the shown student's place, if it is the shown student, and AM-29 item 8(b)'s dry run holds for it as for any look.
   (d) AM-29 item 8(f): otherwise it gets no TEST look.

8. **Slots** (AM-29 item 12). S29-5 gains E6-R2-MT's row with its comparators and its gaps per epoch, and item 2(a)'s 2 × 2 at seed 42 as one small table under a pre-written caption: "Four runs at seed 42 from one parent (E3-R2). Descriptive values at one seed; the matched graph is one configuration with TF32 off; no difference is read as the effect of the term or of the graph." S29-2 counts it among the candidates, or names it beside them if it is not one. S29-7's "(AM-29)" and the section's label read "AM-29 and AM-29a", and S29-9 gains AM-29a's row in the amendment list and E6-R2-MT's row in the run-record table. Its pre-written lines are AM-29 item 12's. In its "Not run" line the amendment named is AM-29a, and one more reason may fill the bracket, for this run only: "the budget ceiling would have been passed". Its "Not completed" line stays as AM-29 words it. If it is reported beside the candidates under item 7(b): "E6-R2-MT was not a candidate: its scoring path was not cleared in time (AM-29a); its validation result is reported beside the candidates."

9. **Disclosure** (AM-29 item 13; pre-written, passive voice). Its first sentence's "(amendment AM-29)" reads "(amendments AM-29 and AM-29a)". If E6-R2-MT is a candidate, this is added after its third sentence: "One candidate (E6-R2-MT, the matched graph with TF32 off and the parent-teacher term) was added by AM-29a, whose text was fixed after AM-29 had been committed and after the in-training validation values of AM-28's two runs had been read, and before any AM-29 run was launched. AM-29a was committed [before any AM-29 run was launched | after AM-29's runs had been launched and before any of them had been converted or scored][, by which time further values of AM-28's two runs had been read (DL-[n])]. Its settings were taken by rule from two other candidates." The first bracket is filled from the records, by the commit's time against the first AM-29 pod's launch. The second bracket is used only if the commit's decision-log row lists a converted VAL value or a TEST value of AM-28's runs, and [n] is that row. If that row lists an AM-29 value read before the commit, one more sentence is added: "AM-29 values had been read before AM-29a was committed (DL-[n])." If E6-R2-MT was run and is not a candidate, the addition begins "One further run (E6-R2-MT, the matched graph with TF32 off and the parent-teacher term), which was not a candidate, was added by AM-29a, whose text" and goes on as above. If it was not run, nothing is added here, and its slot line says so (item 8). Where E6-R2-MT is a candidate, the disclosure's "the parent of five candidates" reads "the parent of six candidates".

10. **Kits and audit** (AM-29 item 15). This text was audited by AUDIT-AM29A-TEXT-1 (Fable 5.2 at xhigh; PASS WITH CHANGES, 16 Nov 2026), whose fixes are folded in (v2), and its one change from v2 by AUDIT-AM29A-V3-1 (Opus 5.5 at max, diff-only, under DL-279; PASS WITH CHANGES, 17 Nov 2026), whose fixes are folded in, each before its commit (v3, sha256 259d952edbd0b1156dd8df6a9d6d8d66322a05d8776db451efa8f9305ae169bb). The lane is audited by AUDIT-LAM24-3 (item 4); on Opus 5.5 that audit is made by the orchestrator's own model, the model that DL-24 gives the Claude Code sessions that write the lanes' code (DL-279). Each step runs from a kit outside the repository that names its code by commit and sha256, audited before use (DL-24), and is run by Ice De Luna after the orchestrator's GO.

11. **What does not change.** AM-29's other items and the rules for its other runs, its Step 1 and Step 2, its TEST session's other looks, whose scoring path gains one binding and nothing else (item 7(a)), and its deadlines; AM-28; every run, selection, artifact, value, test, threshold and conclusion of record. E6 and E7 of record stay built from E3. Chapters I to III are untouched (DL-20), and Chapter V's conclusions are unchanged.

12. **Why.** In the two runs where it was measured, E6-E2 and E6-KD, about half of the INT8 loss at the selected epoch is the gap between the QAT graph and the converted model (QGAP-1; AM-29 item 17). With distillation during QAT, E6-KD's converted VAL was 0.12 pp above E6's at seed 42 (DL-171: one seed, inside the seed-noise band, no improvement claim; its teacher and its terms are not this run's). The term and the matched graph are aimed at different parts, which is a design reason and not a finding: the term at the fake-quant model, and the graph at how its accuracy carries into the converted model. With AM-28's E6-R2, T1 and E6-R2-M, the run gives the fourth cell of a 2 × 2 at one seed. It claims no effect and no additivity, since one seed can show neither.

## AM-29b — Two block Bs at once, and one-thread scorings up to four at once as the TEST session ran them, on the laptop for AM-29's and AM-29a's runs, in the registered order (amends AM-29 items 2(c), 8 and 10 and AM-29a item 6 only; changes no setting of a block B, a scoring or a look, no run, no selection rule, no registered analysis and no result of record; adds one check on VAL, CONC-1, takes AM-29 item 8(b)'s dry runs and Step 1's reproductions under d4's settings as item 7's check (item 7(d)), and adds no test)

Dated 2026-11-17. Status: DRAFT (OK by Ice De Luna under the group's delegation on 2026-11-17, in the words "parallel go" at 07:40 (+08:00), after his request at 07:38 to reach the choice of the shown student and the TEST session sooner; for item 7, in the words "so lets do the run several one-thread dry runs and looks at once" at 09:03, and, for its part (b), in the words "go" at 10:08; the orchestrator's rulings BLOCKB-PAR-1, BLOCKB-PAR-2, PAR-LOOK-1 and PAR-LOOK-2 (ORCH-8, 17 Nov 2026); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, and only if that is before block B of any AM-29 or AM-29a run has started, by its kit's log. If its commit reaches the remote later, it is void and changes nothing: AM-29 item 10's one-kit-at-a-time order stands. No AM-29 VAL value, in training or converted, is read before this commit reaches the remote. A value of any run that a kit prints or that is read after this text was written and before its commit is listed in the commit's decision-log row. Whether and when this text is committed, whether a block B or Step 1 waits for that commit, whether two block Bs run at once, and whether item 7's scorings run at once are never decided by a value. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after AM-29a's commit.** This text was written after AM-29a's commit reached the remote (master 02962ab9c2b16d526ef3d76a4cd4dfb78d6734aa, 07:21 +08:00 on 2026-11-17), from the committed texts of AM-28, AM-29 and AM-29a. It changes how many block Bs, and how many one-thread scorings of one kit, share the laptop, and nothing in what any of them does.

State at amendment (when this text was written: its v1 at about 07:45, and v3's item 7 at about 09:20 +08:00 on 2026-11-17; the commit's decision-log row lists anything read after 07:45).
- Every decision-log row up to DL-279 is known, and everything that AM-29's and AM-29a's States list.
- AM-28's block B had ended for both E6-R1 and E6-R2, as seen from its files' presence only, and no value of that block B had been read (AM-28's in-training values had been, as DL-278 lists them). AM-28's VAL dry run and TEST looks had not begun. AM-28's steps go on under AM-28 while this text is audited, and nothing in this text depends on their values. By 09:22, when item 7 had been written, AM-28's block B values had been read (at 08:46 +08:00; the commit's row lists them), AM-28's VAL dry run had been given to Ice De Luna to run (08:50) and its result had not been reported; item 7 was written after that, and nothing in it depends on those values.
- AM-29's pods were to launch from 08:00 on 2026-11-17, one at a time, and none had launched. No AM-29 VAL value, in training or converted, had been read, and no AM-29 block B and no group of Step 1 had started. When item 7 was written, no AM-29 VAL value had been printed by a kit or read, and no group of Step 1 had started.
- AM-28's two block Bs, run one at a time, took 2 h 36 min and 2 h 31 min (21:00:32 to 23:36:30 and 23:36:31 to 02:07:14 +08:00 on 16 and 17 Nov, of which scoring took 2 h 26 min and 2 h 23 min; the times MEASURED by the orchestrator as its state files' modification times, with no file opened; that they mark each step's start and end is INFERRED from the files' names). Twelve AM-29 and AM-29a block Bs in a row would take about 31 h (INFERRED). Git on the laptop reported "Delta compression using up to 16 threads" (MEASURED: Ice De Luna's paste of the AM-29a push kit's output, 07:22 +08:00); that the laptop has 16 hardware threads, and that two block Bs can use all of them, is INFERRED from it. A block B uses 8. Two block Bs at once may each run slower than one alone, for example if those threads are 8 cores with two threads each (INFERRED).
- This text was fixed at 10:09 +08:00 on 2026-11-17 (v3, sha256 b59ddf397e8a48104905149872abe442c07f88593a2da760ffece5df73d52570, the file with its at-commit marks in place), after AUDIT-AM29B-TEXT-2, whose fixes are folded in, and that sha256 was entered in the orchestrator's ledger when it was fixed. After that only these marks were filled. Its v1 (sha256 798f1d32574a1273f5867c152bfe665a7ddb900ec3bc8087cb692c171db57a10) was audited by AUDIT-AM29B-TEXT-1, whose eighteen pairs were folded into it word for word to give its v2 (sha256 71a84045f86ddc2f129c8b53e0a83eccafc3be76fa16634f12a0a5f5e7167cbf, fixed at 08:56 +08:00 on 2026-11-17 and never committed); v3 adds item 7, its reasons in item 6, the State's account up to item 7's writing, AUDIT-AM29B-TEXT-2's record in item 5 and the words that name item 7 elsewhere.

1. **The change to AM-29 item 10.** Its heading "(one kit at a time)" reads "(one kit at a time, except that two block Bs may run at once, and one kit's one-thread scorings up to four at once, as AM-29b sets it)". After its sentence that ends "then item 8's session.", it gains: "Block Bs of this amendment's runs and of AM-29a's may run two at a time. Each starts in the order above, a block B starts only when fewer than two are running, and each keeps block B's setting in full (CPU, the student image, 8 threads with OMP_NUM_THREADS=8, and every check of its score rows). Running beside another block B is not a change of that setting: a block B that has run beside another is in block B's setting, and its values are block B values wherever this amendment and AM-29a use them (items 3(e), 3(f), 3(h) and 8(b) among them). No other kit runs on the laptop beside a block B: AM-28's steps, Step 1, item 3(e)'s scale check, item 6's VAL scorings, item 8(b)'s dry runs (item 3(d)'s among them) and item 8's session each run alone, as before; within Step 1, within the dry runs and within the session, one-thread scorings may run at once as AM-29b item 7 sets it." No other word of item 10 changes.
2. **The change to AM-29a item 6.** "Its block B is the last block B: it starts only when every AM-29 run either has its block B complete or is entered as not run, not completed or without a model, and it never takes the laptop while an AM-28 step, Step 1 or an AM-29 block B is able to start" reads "Its block B is the last block B to start: it starts only when every AM-29 run either has its block B started or is entered as not run, not completed or without a model, and fewer than two block Bs are running, and it never takes a place on the laptop while an AM-28 step, Step 1 or an AM-29 block B is able to start". The rest of item 6 is unchanged: AM-29 item 6's VAL scorings, item 8(b)'s dry runs, the VAL choices' row and the manifest still follow the completion of its block B.
3. **The check before the first pair (CONC-1).** Two block Bs run at once only after this check has passed, and its scorings are a check only: they are never a value of record, they select nothing and neither stands for AM-29 item 3(e)'s scale check. Once its kit is audited (item 5), after that scale check has passed and before the next block B starts, with no other kit on the laptop, E6 seed 42's converted artifact of record is scored twice at the same time on VAL, each in block B's setting (the student image, CPU, 8 threads with OMP_NUM_THREADS=8): one through the evaluator that L-AM29's block B calls and one through the evaluator that lane L-AM24's block B calls, so that each lane's scoring runs beside the other's. Each must give 0.33082112669944763 exactly, the converted VAL of record (DL-131) that AM-29 item 3(e)'s scale check must give. Each scoring's wall time is recorded, beside the wall time of AM-29 item 3(e)'s scale check; if a scoring through L-AM29's evaluator takes more than twice that time, block Bs run one at a time, and CONC-1's row says so. A wall time is not a value of any run, and it decides nothing else. The result is entered in a decision-log row before the first pair starts. If either value differs, or the check cannot be made, block Bs run one at a time, and the row says so. Wherever this text says that block Bs run one at a time, items 1 and 2 have no effect on block Bs from then on, and AM-29 item 10 and AM-29a item 6 hold as committed for them; item 1's words on one-thread scorings, and item 7, still hold. CONC-1 is made once; it is not repeated because of its result. A block B that has run beside another is never run again because of that. A block B that stops before it is complete (AM-29 item 3(f); AM-29a item 3(b)) while another runs beside it, for any cause (for example, the laptop's memory running out or a killed process), is entered with its cause in a decision-log row before it starts again: the files of the stopped attempt are kept and listed there by sha256, no value of it is used, any value of it that a kit printed or that was read is listed there, and its scorings are not among AM-29 item 3(f)'s n. Each such block B starts again once, identical, from its first step and as its next attempt, alone, in AM-29 item 10's order and before any block B that has not started; from then on block Bs run one at a time. The restart moves no time of AM-29 item 9.
4. **What stays.** Every setting, check and record of a block B (AM-24 item 10(b); AM-29 items 3(e), 3(f) and 10), the order in which block Bs start, AM-29a item 6's wait for E6-R2-MT's block B, AM-29 item 9's times, and AM-28's steps first and alone. CONC-1 checks that the converted VAL of one artifact, scored through either lane's evaluator, does not change when another scoring runs beside it. It cannot show that the two block Bs of a pair keep their files apart, so the audit of the kit that runs two at once (item 5) records, before that kit is used, that the two write no common file, that neither changes a file that the other reads (its code checkout among them), and that each runs its code at its own head. Item 7 has its own check (item 7(d)).
5. **Audit.** This text was audited before its commit by AUDIT-AM29B-TEXT-1 (Opus 5.5 at max, under DL-279 while the Fable 5.2 limit that it records stands; PASS WITH CHANGES, 17 Nov 2026), whose fixes are folded in (v2), and its change from v2 to v3 by AUDIT-AM29B-TEXT-2 (Opus 5.5 at max under DL-279, diff-only; PASS WITH CHANGES, 17 Nov 2026), whose fixes are folded in (v3). CONC-1's kit, the block B kit that runs two at once and each kit that runs item 7's scorings at once are audited before use (AM-29 item 15; DL-24 as DL-277 and DL-279 amend it).
6. **Why.** The laptop's block B queue sets when the shown student can be chosen (AM-29a item 6) and when item 8's session can start (AM-29 item 10). One at a time, twelve block Bs take about 31 h; two at a time, about 16 h if two run near the speed of one, and less gain, or none, if they slow each other (INFERRED). Two block Bs at 8 threads each ask for the 16 threads that git counts on the laptop (INFERRED; State). One-thread scorings ran at most four at once in the TEST session (DL-245; DL-248), and four at once in the VAL scores made under d4's settings, at 381 to 388 s of wall time for each of the four, 0.450 to 0.459 s per VAL image (DL-236); no rate of one such scoring alone is in DL-235 or DL-236. If each of four runs near its speed alone, four at once would take Step 1's ten one-thread scorings, the dry runs and the session's canvas scorings about a quarter to a third of their time one at a time when they number six to ten, with less gain if they slow each other; the session's upstream scorings, each the only scoring in flight as DL-245 sets them, would take as long as before (INFERRED). No value of any run is the reason, and none was read for it.
7. **One-thread scorings up to four at once, as the TEST session ran them** (AM-29 items 2(c) and 8). The TEST session ran its single runs at most four at a time, each at batch 1 with one thread, with each upstream run as the only single run in flight (DL-245; DL-248), and the VAL scores made under d4's settings ran four at once (DL-236). This item lets three kinds of scoring run so, each kind only beside its own kind. In it, items 2 and 8 and their parts are AM-29's, and items 1 and 5 are this text's.
   (a) AM-29 item 8(b)'s dry runs may run at once with one another, and so may the scorings of item 8's session. At most four processes run in all, and an upstream scoring runs only as the one scoring in flight (DL-245). Each keeps the exact path of its look in its own process (item 8(a): the evaluator, or L-AM29's scoring path where the look's dry run fixes it; the KD image; CPU; batch 1 with one thread; the TEST session's single-run flags and every TEST guard; for a dry run, a root without TEST, item 8(b)). The dry runs start in the order of scoring that item 8(c) sets. In the session, the canvas scorings start first, in the manifest's order, and then the upstream scorings, in the same order and one at a time (DL-245's order). A look is made when both its scorings have a summary (item 8(a)).
   (b) Step 1's scorings under d4's settings (item 2(c)) may run at once with one another, each in its own process with d4's settings: E7's and E7-R2's G0 first, the two at once, then their G1 to G4, at most four at once, only after all three reproductions of item 2(c) have passed. E6 seed 42's scorings in block B's setting run as item 2(c) sets them, G0 first and alone, and none of them runs beside another scoring. This part holds only if this text's commit reaches the remote before Step 1's first scoring under d4's settings has started, by its kit's log; if the commit reaches the remote later, Step 1's scorings run one at a time.
   (c) A scoring that has run beside another of its kind keeps its setting: its value is that dry run's, look's or variant's value wherever AM-29 and AM-29a use it. No scoring of (a) or (b) runs beside a block B, beside a scoring of another kind or beside any other kit (item 1), and a process starts only when fewer than four are running.
   (d) The check. The dry runs made beside others, and E7's and E7-R2's G0 under d4's settings, made at once, are the check that running at once changes no value; the session's canvas scorings run at once only if the dry runs ran at once under (a). A dry run made beside others that does not reproduce its recorded converted VAL exactly is made again, alone, before any row of item 8(b) on it is written, and a decision-log row on it, entered before the manifest is committed, gives both values. The value made alone is its dry run's value under item 8(b); if the two values differ, every scoring of (a) and (b) runs one at a time from then on, and that row says so. A reproduction of Step 1 that misses while beside another is a miss under item 2(c), and when Step 1 restarts after its row, its scorings run one at a time. A look is made only after its own dry run has passed under item 8(b).
   (e) Stops. A scoring of (a) or (b) that stops before its summary is written, while others run beside it, is entered with its cause in a decision-log row. Its files are kept and listed in that row by sha256, no value of it is used, and any value of it that a kit printed or that was read is listed there. The scoring is then made again, alone, after that row and before any scoring of its kind that has not started (a scoring of a look once more only, item 8(d)), and from then on scorings of its kind run one at a time. A scoring of a look whose summary has been written is never repeated, re-scored or replaced (item 8(d)). An interrupted session resumes at the first scoring without a summary, in (a)'s order, and makes each scoring still without one, in that order.
   (f) The manifest and its order of looks, item 8(a)'s guards, item 8(b)'s band, item 8(e)'s rule on what is printed or kept, and item 2's groups, rules and adoption are unchanged. Each kit that runs scorings so is audited before use (item 5). Its audit records that the scorings write no common file, that each reads only its own artifact and the data root named for it, that a scoring starts only when fewer than four run and none while an upstream scoring runs, and that the kit checks, as each scoring ends, that its summary names its own artifact by sha256 and its own protocol. A scoring whose summary fails that check is handled as (e) handles one that stops before its summary is written.

## AM-30 — The phone demo's defense version: E3 in full precision and AM-29's shown student beside E6, each by sha256 under a fixed label, with one manuscript slot for the E3 and E6 pair; and PHONE-LAT 2, one exploratory phone sitting: E3 at the FP32 setting that a registered probe fixes, against E6 in the same sitting, with AM-29's shown student (amends, for the defense version and for slot S30-1 only, AM-24 item 11(n)'s Model clause; for slot S30-1 only, AM-24 item 11(n)'s Reporting clause as AM-26 item 1 words it, and the demo's cut that AM-26 item 1 sets in place of the cut of AM-24 item 12; for slot S30-3 only, AM-26 item 3's list of what may change for the demo after the freeze; for PHONE-LAT 2 only, AM-24 item 11(m)'s Models clause, its Method clause's mkldnn-off rule for E3, its Stop, and AM-24 item 12's launch date, its cut and its rule for later results, and, for that sitting's timing of the shown student only, AM-29 item 1's bar on latency scoring; uses DL-269 (a)'s slot rule; amends no run of record; adds no test and no result of record; changes no registered analysis)

Dated 2026-11-18. Status: DRAFT (OK by Ice De Luna under the group's delegation, in the words "phone-lat 2 go" at 16:34 (+08:00) on 2026-11-16 and, for writing this text now, in his ask at 14:42 on 2026-11-18 to do the demo's parts that wait on no result (DEMO-PLAN-3), and by his GO for this commit; the requests that led to it are his: E3 in the demo (relayed at 23:44 on 2026-11-11), the demo switching between E3, E6 and AM-29's shown student at 20:15 on 2026-11-16, the pair in the manuscript at 20:17 that day, and the start of the demo lane at 20:20 that day; the orchestrator's rulings X3-SCOPE-1, PHONE-LAT-RECIPE-1, PHONE-LAT-STATE-1, PHONE-LAT-READ-1, DEMO-MODEL-1, DEMO-MODEL-2 and DEMO-LABEL-1 (ORCH-7, 8 to 12 Nov 2026), PHONE-LAT2-1, DEMO-3MODEL-1, DEMO-3MODEL-2 and GO-DEMO3-1 (16 Nov 2026), and DEMO-PLAN-2, DEMO-PLAN-3 and the rulings on this text's v1 and v2 (18 Nov 2026); its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote, and only if that is before E3's weights are loaded in any form for the demo or for PHONE-LAT 2, before any model but E6 is run on a demo photo, before any step of item 6 (its probe included), and before 00:00 +08:00 on 2026-11-25 (the demo's freeze, item 8(d)). If its commit reaches the remote later, or one of these conditions fails, it is void: the demo stays as DL-264 and DL-265 record it, with E6 alone; E3's weights are not loaded for it; no slot of item 10 is filled; and PHONE-LAT 2 is not made. A later version then needs a new amendment. Item 4 (the shown slot) needs this text to be fixed, with the sha256 that the State gives for it entered in the orchestrator's ledger, before AM-29's VAL choices' row (AM-29 item 9(d)) reaches master, which is planned for about 09:45 +08:00 on 2026-11-19; if it is not, the shown slot stays empty and item 6 does not time the shown student. Before this text is in force no step of it is made. Whether and when this text is committed is never decided by a value or by a demo output, and no AM-28 or AM-29 step waits for the commit. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after the TEST results and after E6's demo outputs.** AM-24 item 11(n)'s Model clause names one INT8 model ("Model: the INT8 model the demo card names, by sha256, chosen without reading any TEST score"), and AM-24's text changes only by a new amendment (X3-SCOPE-1; DEMO-MODEL-1). This is that amendment for the demo's defense version, and the new amendment that PHONE-LAT2-1 requires before a second phone sitting (AM-24 items 11(m), 12 and 13). It was written after the TEST results of record (DL-249), the qualitative TEST figures (DL-267), the demo's minimal version and build 2 (DL-264; DL-265; DL-268), the first phone sitting (DL-258), AM-28's looks (DL-286; DL-287) and AM-29's Step 1 (DL-293) were known; before E3 or any model but E6 had run on a demo photo; before E3's weights had been loaded in any form for the demo; before any step of PHONE-LAT 2; and before AM-29's shown student was known (State). E3 was asked for after E6's outputs on photos had been seen on the laptop (three captures existed from 23:30 on 2026-11-11; DEMO-MODEL-1), and it is named by rule, as the FP32 checkpoint from which E6 was quantized, at the same seed (DEMO-MODEL-2), with its TEST value known. The shown slot is named by AM-29 item 3(f)'s rule, before that student is known (DEMO-PLAN-3). This text chooses no model and no result by a score, and nothing in it is chosen by a demo output.

State at amendment (as of the commit; this text's v1 was written at about 15:05 +08:00 on 2026-11-18, its v2, which folds the orchestrator's rulings on v1, from about 15:15, and its v3, which folds the rulings on v2, at about 15:20; the commit's decision-log row lists every row and every value read after v3 was written).
- Every decision-log row up to DL-313 is known, and everything that AM-29's, AM-29a's and AM-29b's States list.
- TEST. The TEST results of record (DL-249) are known, among them, on clean TEST at seed 42, E3 40.65% and E6 35.48% (AM-29's State), and so are AM-28's two looks (DL-286; DL-287). Figures 4.2 to 4.6 show the predictions of the teacher, E1, E3 and E6 on nine TEST images chosen by DL-182's rule (AM-27 item 3; DL-267). The group viewed them; no AI session opened them (AM-27 item 6), apart from the one figure that DL-269 (i) records.
- VAL. E3 seed 42 0.36337557435035706 (DL-121); E6 seed 42, converted, 0.33082112669944763 (DL-131).
- The demo. Its minimal version (DL-264) and build 2 (DL-265) serve E6 seed 42 alone (sha256 cf14ae0362d07f6a576405320780622f504f1bccd032335c2968c02e37dbb0bb). E6's outputs on the sixteen admitted photos (DL-260; DL-262) have been seen by the group and by the demo runner, on the laptop and on the phone, and Appendix D shows build 2's results. For set 2 the result shown was chosen by the researchers after they had viewed that set's results (DL-268). No model but E6 has run on a demo photo, and E3's weights have not been loaded in any form for the demo: the DEMO-3 lane used random-weights stand-ins only (its report; DOCUMENTED). The laptop holds E3 seed 42 as a training checkpoint only (DEMO-MODEL-1; MEASURED on 2026-11-11).
- E6's identity. E6's artifact cf14ae03… holds archive/extra/plantseg_int8.json with source_checkpoint_sha256 4baa5bad682995091b66c67fb2d2ce467b3f139e02cc5a5cc62c243fe00f1a0d (E3 seed 42's checkpoint) and qat_checkpoint_sha256 74fd438a… (the QAT checkpoint e15.pt) (MEASURED by the orchestrator on the laptop on 2026-11-18, by 15:12 (+08:00)), so the export's identity check of item 3(b) names E3's checkpoint.
- The first phone sitting (DL-258; AM-24 item 11(m)), on 2026-11-10: five files; medians at the 1-thread setting E6 352.0, E5 350.6, E7 525.7, E3 1166.1 and E1 1164.6 ms, and at the 4-thread setting 235.2, 237.8, 238.7, 2170.9 and 2790.3 ms, with the IQR, p95, CPU/wall and readings (a) to (d) that DL-258 gives. Its FP32 path ran with mkldnn off (PHONE-FIX-1), and its thread setting did not bind (reading (a)). Its records give torch 2.1.0 for aarch64 with mkldnn available (oneDNN v3.1.1), the OpenMP backend and 8 hardware threads (MEASURED by the orchestrator from phonelat_out_20261110T123101Z.tar, E6_T1.json; PHONE-LAT2-1). PHONE-FIX-1's reason is not in the records that the orchestrator may read (PHONE-LAT2-1). Section D.4.5 of Chapter IV and Table E.7 of Appendix E report the sitting under PHONE-LAT-READ-1, with the sentence that no INT8-to-FP32 ratio is drawn.
- AM-29. Step 1 is complete and adopted no group (DL-293), so AM-29 has no Step 2 and no mixed-precision artifact. Block Bs run one at a time (DL-297), and D's dry run passed (DL-298). When this text was fixed, AM-29's VAL choices' row was not on master, and the converted VAL values of two of the eight candidates had been read: D's, 0.3556724190711975 (DL-256), and T1's, 0.35930782556533813 (its block B, read at 13:28 (+08:00) on 2026-11-18); the other six had not been read, so these two named no shown student under AM-29 item 3(f).
- The code. Lane DEMO-3, branch lane/demo3 from lane/demo at 72e3196ec9f0e0db361f0c561cf9a2e371095ced (the commit of DL-265), head e0a003a67eff1c9a1ab6dea9e39a690c79c08b16 (REPOSITORY-PROVEN, the orchestrator's blob-less clone of 2026-11-18): a three-slot model registry, an FP32 export, loader and parity check, the side-by-side switch with E6 always shown, and an extended smoke (16 of 16 passed, by the lane's report; DOCUMENTED). AUDIT-DEMO3-1 (Opus 5.5 at max under DL-279; 17 Nov 2026) found it PASS WITH CHANGES, with one blocking finding (F-1: the parity check's VAL path is not tied to the VAL split) and 22 FIND/REPLACE pairs. DEMO-3b's head, which applies the 22 pairs, is e856eb6dd6838058af0930144a6c167872344311 (REPOSITORY-PROVEN); the lane's smoke on that head ended "SUMMARY 16/16 passed" (the DEMO-3b session's reply, pasted at 15:26 (+08:00) on 2026-11-18, which AUDIT-DEMO3B-1 audited; DOCUMENTED); AUDIT-DEMO3B-1 (Opus 5.5 at max under DL-279; 18 Nov 2026) found it PASS WITH CHANGES, with 0 blocking findings and three pairs, N-1 to N-3.
- No step of PHONE-LAT 2 has been made: no probe, no timing.
- The Fable 5.2 limit that DL-279 records stands; by the API's answer that DL-279 records, it resets at 18:00 +08:00 on 2026-11-22.
- This text was fixed at 16:00 (+08:00) on 2026-11-18 (v4, sha256 f48a5e9dcf7fc26f87255fafc1ca1d6b5b652fa11460cecc5fe079d8f6835e0d, the file with its at-commit marks in place), after AUDIT-AM30-TEXT-1, and that sha256 was entered in the orchestrator's ledger when it was fixed. After that only these marks were filled, here and in item 13.

No test is added to the Holm family. No test, threshold, family member, recipe of record, seed of
record, selection rule of record, teacher of record, model of record or result of record changes.
AM-28, AM-29, AM-29a and AM-29b are unchanged, but for one sentence of AM-29 item 1 for item 6(i)'s timing only.

1. **Labels.** Everything here is exploratory and descriptive: outside the Holm family, never a value of record and never a result. The demo stays a demonstration, never a result (AM-24 item 11(n)); PHONE-LAT 2 and its probe are exploratory, as AM-24 item 11(m)'s sitting is. Their decision-log rows are marked "exploratory (AM-30)". AM-24 item 7's limits on claims, as AM-29 item 11 words them, hold for every sentence about either, with none of the words they bar, and no robustness, latency, size or efficiency claim is made (AM-29 item 11); item 6(g)'s ratio is a descriptive value for two files on one phone and runtime, not a claim. In any text, caption or slide, no difference between two models' outputs on a photo, and no difference between two times, is read as a difference in accuracy or quality.

2. **The defense version: three slots.** For the demo's defense version, and for slot S30-1 (item 10), AM-24 item 11(n)'s Model clause reads: "Models: three slots, each bound by sha256 and shown under the fixed label and description that the demo's code holds, each named by rule, and none by a TEST score or by a demo output: e6, required and always shown; e3 and shown, optional, each shown only beside e6, on the same photo and the same input, and never alone (AM-30 items 2 to 4)." Builds 1 and 2 keep the clause as AM-24 item 11(n) words it.
   (a) **e6**: E6 seed 42's converted INT8 QNNPACK TorchScript artifact of record, sha256 cf14ae0362d07f6a576405320780622f504f1bccd032335c2968c02e37dbb0bb (3,817,477 B), the model that the demo card names by rule (the last stage of the proposed pipeline at the primary seed; DL-264). Label "E6 · INT8 (QAT)", description "the demo model".
   (b) **e3**: the FP32 TorchScript export (item 3) of E3 seed 42's selected checkpoint of record (iteration 76,000; sha256 4baa5bad682995091b66c67fb2d2ce467b3f139e02cc5a5cc62c243fe00f1a0d; DL-121), the checkpoint from which E6 seed 42 was quantized (AM-4a item 5; AM-29 item 5; the State's identity read), bound by the export's own sha256. Label "E3 · FP32", description "the model E6 was quantized from".
   (c) **shown**: AM-29's shown student's selected all-INT8 artifact (item 4), bound by the sha256 that AM-29 item 8(c)'s manifest (reports/derived/am29_look_manifest.json) gives it. Label "AM-29's shown student · INT8", description "the highest of the candidates on VAL (exploratory)".
   The labels and descriptions are the code's fixed strings (lane DEMO-3's registry; AUDIT-DEMO3-1 Q2, MEASURED); no label or description is derived from a score. The demo reads no score to fill a slot: e6 and e3 are named by the rules of (a) and (b), and the shown slot takes whichever student AM-29 item 3(f)'s rule, which selects on VAL, names (item 4).
   (d) **Loading.** The code loads a slot only if its file's sha256 equals the value set for it, compared before the file is deserialized; a slot with no value set is not loaded and its option is hidden; no request loads a file (AUDIT-DEMO3-1 Q2, REPOSITORY-PROVEN). A slot's value is set only as items 2(a), 3 and 4 say, and it is entered in a decision-log row (item 9) before the slot is used. The server loads these three files only, each checked by sha256, on both devices (DEMO-3MODEL-1).
   (e) **The page.** Each panel carries its label, its description, a short sha256, the engine, its overlay, its class list and the heading "Time for this photo (a demonstration, not a measurement)". Build 2's wording (DEMO-LABEL-1 item 6) is kept: the note under the class list, the time heading, "(page to server and back)", the Model box without the role field, and no link to the in-browser page. No accuracy figure, and no other quality number, appears on the page or in any caption. The method is AM-24 item 11(n)'s: laptop first, then the phone, with PHONE-FIX-1's line and the qnnpack engine; each panel shows the predicted disease pixels, the class names, the share of the leaf flagged and the time.
   (f) **What it is and is not.** A demonstration of the system on camera photos, never a result (AM-24 item 11(n)). A photo has no ground truth, so the page shows no accuracy, and the pair view supports no claim about either model. The times on the page are not a measurement and are never quoted, summarized or set against each other (DL-264; DL-265). The class names are the model's output for the marked pixels, not a diagnosis (DEMO-LABEL-1 item 4).

3. **E3's weights: the FP32 export and its parity check** (DEMO-MODEL-2; DEMO-3MODEL-1; GO-DEMO3-1).
   (a) E3's weights are loaded for the demo or for PHONE-LAT 2 only once this text is in force (DEMO-MODEL-1 item 1), and only by the kits of this item and of item 6 (its probe and its sitting), and, as the e3 slot's file, by the demo's server (items 2(d) and 5).
   (b) **The export.** The lane's demo/model/export_fp32_torchscript.py at the head of item 13, on the laptop, from the E3 seed 42 checkpoint file whose sha256 equals 4baa5bad682995091b66c67fb2d2ce467b3f139e02cc5a5cc62c243fe00f1a0d (checked before the file is read), with stage E3 and seed 42, and with E6's artifact of item 2(a) given for its identity check, which reads E6's embedded identity only and does not load E6. It writes to a path outside the repository and refuses to overwrite a file. The export's own round trip on synthetic inputs must pass the limits of (c) before the file is written. The export is made once. It is made again only after a decision-log row states a cause outside its settings (AM-24 item 6(c)), never because of a parity number.
   (c) **The parity check.** The lane's demo/model/parity_fp32.py at the same head compares the export's logits with those of the eager model built from the same checkpoint, on the first 32 VAL images in name order (the lane's command, --n 32), through the demo's own preprocessing. Its rule is the lane's, fixed here before any number of it exists: PASS only if, on every image, the largest absolute logit difference is at most 1e-4 and the canvas argmax agrees on 100% of pixels; otherwise STOP. No limit, image count or image is changed after any number of it is seen (AM-24 item 6).
   (d) **VAL images only.** Before the parity step, the orchestrator checks, in the repository's data configuration, that the directory given to the check holds the VAL split and nothing else (AUDIT-DEMO3-1 F-1), and enters the check in its ledger and in item 9's row before the step. The images are read from a data root without TEST (AM-29 item 8(b)'s form), under which the directory given to the check lies: before the step and before any image is read, the kit runs src/data/isolation.py's assert_trainval_only_root on that root, the check that AM-24 item 2 asks of an exploratory entry point, and stops if it fails; the parity tool is not changed for it (item 3(e)). No mask is read and no accuracy is computed. No VAL image is given to the demo's page, to the phone or to any figure. The parity numbers are a check: they select nothing and are never a value of record.
   (e) **The outcome.** On PASS, e3's sha256 is set to the export's sha256, as the lane's report, with AUDIT-DEMO3-1 F-2's change, sets it, and is entered in item 9's row before the slot is used. On STOP, or if the identity check against E6 refuses the export, the file is not used, the e3 slot stays empty, and the version is built without it. No code is changed for it under this amendment.
   (f) The FP32 export is a demo file: never a model of record, never scored for accuracy on VAL or TEST, never in a manifest of record, and not timed by item 6.

4. **AM-29's shown student in the demo** (DEMO-3MODEL-1; DEMO-PLAN-3).
   (a) The slot is named here by rule, before the shown student is known: it holds AM-29's shown student (AM-29 item 3(f), as AM-29a item 3 amends it), whichever candidate that is, and nothing else. The demo reads no score to name it.
   (b) Its file is the shown student's selected all-INT8 artifact, the artifact that AM-29 item 8(c)'s manifest lists in the shown student's place, by that sha256. No mixed-precision artifact is used: Step 1 adopted no group (DL-293), so none exists.
   (c) Its value is set only after AM-29's records commit (item 7(a)) is on master. The copy given to the demo is checked against the manifest's sha256 before the value is set, and both are entered in item 9's row.
   (d) If AM-29 has no shown student (AM-29 item 3(f)), or no manifest on master names one, the slot stays empty, and the switch offers E3 only (DEMO-3MODEL-1). If the demo's code, as audited (item 13), cannot load the file, for example because its embedded identity is not the one the INT8 loader requires, the slot stays empty. No code is changed for it under this amendment; a change would need its own amendment.
   (e) It is shown only beside E6, never alone, and only at the defense: it does not enter slot S30-1 (DEMO-3MODEL-2), but for item 11's bracketed sentence, which names it.
   (f) Any text, caption or slide that names it writes it as AM-29 item 3(f) does, "the highest of the candidates on VAL (k candidates, n VAL scorings)", with k and n from AM-29's records and the runs that were not candidates named, with any sentence that AM-29 requires of that candidate (AM-29 items 3(d) and 3(i)), and labels it exploratory. The page's fixed description is the code's (item 2(c)).

5. **Photos, runs and what is shown.**
   (a) The input is AM-25's (AM-24 item 11(n)'s Input clause as AM-25 item 1 words it): the sixteen admitted photos (DL-260; DL-262), as the placed copies, checked by sha256 on each device before each server starts. No web image, no dataset image, no VAL image; no dataset mode is built.
   (b) A card, written by the orchestrator before the version's first run and entered by sha256 in item 9's row, fixes: the code by commit; each slot's file by sha256 (e6's as item 2(a) gives it; e3's and shown's as the rows of items 9(c) and 9(d) enter them, which may follow the card); the photos by sha256; the runs on each device, laptop first; in each run, every admitted photo once for each loaded comparison, in the card's order; two captures after each result, whatever it shows; the overlay setting, set before a run's first upload and kept for the run; and the order of the phone's runs and of item 6's steps. A capture at another overlay setting is kept and its setting stated; it is never retaken.
   (c) **What is shown.** The rule of DL-264 and DL-265, unchanged: where results of a set are shown, all of that set are shown, in the card's order (set 1: 13578, 13579, 13582; set 2: the six of DL-262 (b) by file name; set 3: 13573, 13574, 13575, 13576, 13577, 13580, 13583); a figure with room for one result per set shows the first photograph of each set (13578.jpg; 1000003125.jpg; 13573.jpg). No result, photo or capture is chosen or dropped for what a model output (DEMO-LABEL-1 item 4). DL-268's choice for set 2, made after that set's results had been seen, is build 2's only and is not carried over into this version. Captions state each photo's origin as DL-260 and DL-262 give it, never as Ice De Luna's own.
   (d) A run that fails on a fault of the block, the cable or the picker is made once more, whole, and never for what a model output (DL-265's rule). The failed run is kept as evidence and shown nowhere.
   (e) The in-browser page (/ondevice/) is not built, requested or shown (DEMO-LABEL-1 item 7).
   (f) If a device cannot serve a configured slot (for example, its memory runs out), that device's runs are made without that slot, and its row says so. No slot is left out for what a model output.

6. **PHONE-LAT 2: E3 against E6 on the phone, like for like, with AM-29's shown student** (a new item beside AM-24 item 11(m); PHONE-LAT2-1, as DEMO-3MODEL-1 extends it).
   (a) **Files**, each by sha256 and named by rule, never by a value (PHONE-LAT2-1): E6 seed 42, INT8 by QAT (cf14ae0362d07f6a576405320780622f504f1bccd032335c2968c02e37dbb0bb), in the same sitting as E3, as the like-for-like figure needs; E3 seed 42's checkpoint (iteration 76,000; 4baa5bad682995091b66c67fb2d2ce467b3f139e02cc5a5cc62c243fe00f1a0d), built by the repository's src/models/student.py, configs/data.py and configs/model.py at 1f15cdf and loaded as load_student_checkpoint loads it (weights only, 116 classes, strict), as the first sitting built and loaded it (PHONE-LAT-RECIPE-1); and AM-29's shown student's all-INT8 artifact, only if item 4 fills the shown slot. Step 2's mixed-precision artifacts, which PHONE-LAT2-1 names, do not exist (DL-293). No other file is timed; the demo's FP32 export (item 3) is not timed. For this sitting only, AM-24 item 11(m)'s Models clause gains the shown student, and its Stop ("one timing sitting per model") is amended: E6 and E3 get a second sitting and the shown student its first; no file gets a third (a sitting made once more under item 6(f) is this sitting's one repeat). E5, E7 and E1 are not timed again. "No further seeds" stands: every file is at seed 42.
   (b) **The probe** (PHONE-LAT2-1), registered here and made before any timing, on the same phone and runtime, from item 13's kit, each part in its own process: (1) with oneDNN on, a synthetic convolution, which the kit fixes before the probe runs, at the 1- and 4-thread settings, with the CPU and wall time of its timed block recorded, for whether the thread setting binds; (2) E3's single forward pass on item 6(d)'s synthetic tensor with oneDNN on and with oneDNN off, the outputs compared by the largest absolute logit difference and the argmax agreement, with no timing of a thesis model; (3) whether any process crashes or ends with an error. No dataset image is read and no accuracy is computed. The rule, fixed here before any probe output exists: oneDNN passes if, in (1), the CPU/wall of each setting is at most 0.5 above its thread setting; in (2), on the same synthetic input, the largest absolute logit difference between oneDNN on and oneDNN off is at most 1e-3 and the argmax agrees on at least 99.9% of pixels, both values recorded; and, in (3), no process crashes or ends with an error. A crash, or either bound of (2) missed, is a probe failure, and so is a CPU/wall of (1) above its bound: oneDNN then fails. The lane's rule of item 3(c) (1e-4; 100%) holds for the export's parity check only, not for the probe. The probe is made once; it is made again only after a decision-log row states a cause outside the probe (a fault of the kit or of the phone's setup), never because of a number. Its outcome and every number of it are entered in a decision-log row before the sitting starts.
   (c) **E3's setting**, fixed by the probe's outcome before any timing. If oneDNN passes, E3 is timed with oneDNN on (torch.backends.mkldnn.enabled true, torch's default) at both thread settings, and AM-24 item 11(m)'s rule that the FP32 path runs with mkldnn off gives way for E3 in this sitting only. If oneDNN fails, PHONE-LAT 2 is not run; it is entered "not run: oneDNN failed the probe (AM-30)", and the limitation sentence of Section D.4.5 stays.
   (d) **Recipe otherwise** (PHONE-LAT-RECIPE-1, unchanged but for the files, E3's setting and the order, which items 6(a), 6(c) and this item give). The same fixed synthetic tensor (1 × 3 × 512 × 512; torch.randn with generator seed 20261110; sha256 ddce762bd74e394feb095ee7b7f645e98354393c4d0dfa02d822725db7d66b48); no dataset image; no accuracy. One fresh process per file and thread setting; 20 warm-up and 100 timed forward passes; intra-op threads 1 and 4, inter-op 1; mkldnn off in every process but E3's (PHONE-FIX-1); qnnpack selected before an INT8 load. Order: thread setting 1, then 4; within each, E6, then the shown student, then E3; 30 s between processes. Recorded for each process: the median, IQR, p95, minimum and maximum; the CPU and wall time of the timed block; the device's readable state before and after (cpufreq, thermal, battery, load); and the argmax sha256 on the synthetic tensor, as the first sitting's kit records it (DL-258 (c)), as a record only, from which no check is drawn. Both thread settings are reported, whatever they show. Device: the same Huawei nova 5T, in Termux with its proot-distro container and the runtime of DL-258 (torch 2.1.0, aarch64).
   (e) **The phone's state** (PHONE-LAT-STATE-1, unchanged): battery at 50% or more and unplugged, with no USB cable (XFER-QUIET-1); power saving off; performance mode off; airplane mode on; other apps closed, the demo's server among them; the phone flat on a table; Termux in the foreground with "Keep screen on"; termux-wake-lock; 5 minutes idle before the start; no touch until the RESULT line; one screenshot before the start and one of the RESULT line. Any deviation is reported, not hidden.
   (f) **One sitting.** It is made after the probe's row is entered and after the files are on the phone and checked there by sha256, never during a laptop transfer (XFER-QUIET-1) and never during a demo run. A failed process stops the sitting. The sitting is made once more, whole and identical, only after a decision-log row states a cause outside the recipe (AM-24 item 6(a)), and never because of a value. Its target is 2026-11-22 (PHONE-LAT2-1). A probe or sitting not started by 00:00 +08:00 on 2026-11-25 is not made, and PHONE-LAT 2 is entered "not run (AM-30)" with that reason.
   (g) **Reporting** (PHONE-LAT-READ-1's form, extended by PHONE-LAT2-1). Chapter IV may give E6's and E3's medians with their IQR, p95 and CPU/wall at both thread settings, labelled exploratory, in Table E.7 of Appendix E and in one passage of Section D.4.5 (slot S30-2); the shown student's row goes only to the defense and the final manuscript (item 8(c)); each value is given with two readings stated beside them, as the sitting's row gives them, written before any ratio is computed: (a) whether the thread setting bound each process (its CPU/wall at most 0.5 above its thread setting, as in (b)(1)); (b) whether the time changed level within a process, from its per-pass times and the cores' frequencies, as DL-258 (b) reads it, by a criterion that the kit fixes and item 13's audit records before the probe, never by a judgment made after the times are seen. PHONE-LAT-READ-1's bar on a ratio holds until this sitting's row is entered. After that, one ratio may be given, from this sitting only: E3's median over E6's, at each thread setting at which reading (a) finds the setting bound in both processes and reading (b) finds no change of level in either, for these two files on this phone and runtime. No other ratio is given.
   (h) **What it can never claim.** Any accuracy; a ratio between files of different sittings, a ratio for another file, phone, runtime or setting, or a ratio stated as a property of INT8 or FP32 in general; any ranking of the shown student against E6, E5 or E7; any comparison across the two sittings; AM-16 item 7's ARM latency measurement, which stays cut (AM-24 item 11(m)); and anything about deployment.
   (i) For this sitting's timing of the shown student only, AM-29 item 1's "no corrupted-TEST, robustness, latency or efficiency scoring is made for any model here" gives way. For every other model and step of AM-29 it stands, and so does AM-29 item 11's bar on claims.
   (j) Its records are item 9's.

7. **Timing and the laptop.**
   (a) The demo never delays AM-28 or AM-29 (DEMO-3MODEL-1; DEMO-3MODEL-2; DEMO-PLAN-2). Its laptop steps (item 3's export and parity check, item 4's copy of the shown student's file, the builds, the laptop runs and any transfer from the laptop) start only after AM-29's records commit is on master: the commit of AM-29 item 9(e), due by 12:00 on 2026-11-21, which its decision-log row names. If that commit has not reached master by then, the laptop steps wait until it does. If it is not on master before 00:00 +08:00 on 2026-11-25 (the demo's freeze), no laptop step of this amendment runs, and the manuscript keeps the E6-only demo (DL-264; DL-265). The laptop steps run only in a laptop gap: one kit at a time (LS-1), never beside an AM-28 or AM-29 kit, and never while an AM-28 or AM-29 step is able to start (after AM-29a item 6's words, which name an AM-28 step, Step 1 or an AM-29 block B; widened here to every AM-28 or AM-29 step), AM-29 item 9(d)'s held session and a block B that AM-29 item 9(c) lets finish later among them.
   (b) The demo's phone steps follow the laptop's build (AM-24 item 11(n): laptop first, then the phone). No step of item 6, its probe included, starts before AM-29's records commit is on master; its sitting follows its probe's row (item 6(f)).
   (c) The order of these steps is item 13's kits' and the card's (item 5(b)). It is never changed because of a value or a demo output.

8. **Deadlines** (+08:00, by the clock, never by a value or an output; completion decides).
   (a) In force before the first step, and item 4 by AM-29's VAL choices' row (see the head).
   (b) **The pair's manuscript cut** (DEMO-3MODEL-2). The E3 and E6 pair enters the manuscript submitted by 2026-11-23 only if its build on both devices and its decision-log rows of item 9 are on master by 12:00 on Saturday 2026-11-21, the cut of AM-28's and AM-29's slots; slot S30-1 is filled by 22:00 that day. Otherwise the manuscript keeps the E6-only demo (DL-264; DL-265), and the pair goes to the defense. For slot S30-1 only, the demo's cut of AM-26 item 1 (12:00 on 2026-11-16) is moved to that time, and the Reporting clause of AM-24 item 11(n), as AM-26 item 1 words it, gains, after "that AM-26 item 2 admits": "and, in AM-30's slot S30-1 only, the E3 and E6 pair of the defense version that AM-30 admits". DEMO-3MODEL-2 names "AM-26 item 2(a)'s build cut"; it is read here as AM-26 item 1, the clause that sets the demo's cut. AM-26 item 2(a) is unchanged.
   (c) **PHONE-LAT 2's cut.** PHONE-LAT 2 goes to the defense and to the final manuscript. Its E6 and E3 rows enter the manuscript submitted by 2026-11-23 (slot S30-2) only if its row of item 9 is on master by 12:00 on 2026-11-21; S30-2 is filled by 22:00 that day. The shown student's row goes only to the defense and the final manuscript, never to the manuscript submitted by 2026-11-23: the shown student is in the defense version only (DEMO-3MODEL-2). For PHONE-LAT 2 only, the cut of AM-24 item 12 (12:00 on 2026-11-12) is moved to that time, its "An item not launched by the end of 2026-11-11 goes to December" gives way, and its "a later result goes only to the defense backup slides and the MVA track" reads, for PHONE-LAT 2, "a later result goes to the defense, the final manuscript and the MVA track".
   (d) **The defense.** The demo freezes on 2026-11-25 (AM-24 item 11(n)), read here as 00:00 +08:00 on that day: no build of this version is made, no slot's value is set or changed, and no probe or sitting of item 6 starts, after that time. A result whose row reaches master after its cut of (b) or (c) goes to the defense only if its row is on master by 12:00 on 2026-11-26 (the time of AM-29 item 9(e), MVA-TIME-2), and to the MVA track, and, for PHONE-LAT 2, to the final manuscript (item 8(c)); never to the manuscript submitted by 2026-11-23.
   (e) No time here moves an AM-28 or AM-29 time.

9. **Records** (AM-24 item 9; AM-26 item 2(b)). Each is entered in a decision-log row marked "exploratory (AM-30)":
   (a) before the first step: the code's head with its audits (item 13) and the summary line of the lane's smoke on that head, and the card (item 5(b)), by commit and sha256;
   (b) before the parity step: the orchestrator's check of the VAL path (item 3(d));
   (c) before the e3 slot is used: the checkpoint's sha256, the export's file name, size and sha256, the kit, the round trip's line, the data root's check line (item 3(d)), and the parity check's PASS or STOP line with its numbers, N and the images by name;
   (d) before the shown slot is used: the shown student's run ID, the manifest's commit and sha256 for its artifact, and the copy's sha256;
   (e) for each build: the time by the clock, the commit of its code, the sha256 of the file in each loaded slot, and the sha256 of the build context's sums file and of the archive given to the phone;
   (f) for each run: the device, the times, each upload by the sha256 the server printed, each capture by sha256, the overlay setting and every deviation;
   (g) for item 6's probe, before the sitting starts: the kit and its sha256, the synthetic convolution as the kit fixes it, each part's numbers (CPU and wall time; largest absolute logit difference and argmax agreement), any crash or error, and the outcome, oneDNN passed or failed;
   (h) for PHONE-LAT 2, by the end of the day after its sitting: the kit and its sha256, the files by sha256, E3's setting, the device and runtime, the synthetic tensor's sha256, the sitting's start and end, item 6(d)'s values per file and thread setting, the readable state, the argmax sha256 at both settings, the two screenshots by sha256, the results archive's sha256, every deviation, and readings (a) and (b) of item 6(g), written before any ratio is computed; then the ratio, where item 6(g) allows it; as context only, the first sitting's row (DL-258), with the words "a different sitting; the phone's state is not fixed between sittings; no comparison across sittings is drawn";
   (i) each slot fill (DL-269 (a)).
   An item that is not made is entered with its reason (AM-24 item 9).

10. **Slots.** These are slots that DL-269 (a) allows after the freeze, opened here. Every value and every capture comes from a committed record of item 9 through the orchestrator's builder. After the freeze, the demo changes only its paragraph in Chapter IV and its screenshots in Appendix D (AM-26 item 3) and, by slot S30-3 only, Appendix B's amendment list and Table B.6; PHONE-LAT 2 changes only Table E.7 and one passage of Section D.4.5. The edits are given as Ctrl+F FIND/REPLACE tables, in passive voice. Chapters I to III get no change (DL-20); any difference from Chapter III is disclosed in Chapter IV. Each slot is filled by completion alone, by its cut of item 8. A slot that is not filled by then leaves the text of the freeze as it is.
    - **S30-1, the E3 and E6 pair** (DEMO-3MODEL-2). Only if item 8(b) holds for both devices. Chapter IV's paragraph on the demonstration gains item 11's disclosure, and Appendix D gains, for each device, the captures of the first photograph of each set (item 5(c), in the form DL-265 fixed for Appendix D) from the runs with E3 beside E6, both captures of each result shown. A display crop is made only by DL-268 (2)'s rule. Nothing of the shown slot enters the manuscript (item 4(e)) but item 11's bracketed sentence. Pre-written caption: "The defense version of the demonstration on [the laptop | the phone] (amendment AM-30). E6 (INT8) and E3 (FP32, the model from which E6 was quantized) are shown side by side on the same photograph, which was taken for the demonstration by [a family member of a group member | a group member]. No accuracy is shown, since a photograph has no ground truth; the times are a demonstration, not a measurement; the class names are the model's output for the marked pixels, not a diagnosis. The overlay was set at [n]%. The result shown is that of the first photograph of its set, by a rule fixed before any output of this version existed."
    - **S30-2, PHONE-LAT 2.** Only if item 8(c) holds. Table E.7 gains one row for each of E6 and E3 at each thread setting of item 6, marked "AM-30, second sitting", with the medians, IQR, p95 and CPU/wall, below the first sitting's rows, and its note gains: "Rows marked AM-30 are from a second sitting, registered after the TEST results were known, in which E3 was run with oneDNN on after a probe; the two sittings are not compared." Section D.4.5 gains, after its sentence on the first sitting, one pre-written passage: "A second exploratory sitting, registered after the TEST results were known (amendment AM-30), was made on [date] with E6 and E3[, and with one further file between them, which is reported at the defense and in the final manuscript]. E3 was run with oneDNN on, a setting that had been checked before the sitting by a probe; E6 was run as in the first sitting. At the [1 | 4]-thread setting, one 512 × 512 input was processed in about [t] s by E6 and in about [t] s by E3[, a ratio of [r] for these two files on this phone and runtime]. [No ratio is given at the [1 | 4]-thread setting, at which [the thread setting was not found to bind | a change of level was recorded within a process].] No accuracy was measured on the phone." The "At the …" sentence is written once for each thread setting, and the bracket "[, and with one further file between them, …]" only if item 6 timed the shown student. [t] is a median in seconds, rounded to two digits counted from the first non-zero digit, as PHONE-LAT-READ-1's sentence rounds (0.24 s; 1.2 s); [r] is E3's median over E6's at that setting, rounded to two digits counted from the first non-zero digit. No row, value or sentence of the shown student enters slot S30-2. If PHONE-LAT 2 was not run because oneDNN failed the probe, the limitation sentence of Section D.4.5 stays as it is (item 6(c)).
    - **S30-3, outside the slots above.** The amendment list of Appendix B gains AM-30's row, and Table B.6 gains the rows of item 9 that are on master by the cut of item 8(b).

11. **Disclosure** (pre-written for Chapter IV, passive voice; used only if S30-1 is filled). "The defense version of the demonstration was registered after the TEST results of the study were known (amendment AM-30). In it, E6 is shown beside E3, the full-precision model from which E6 was quantized, on the same photograph and input. E3 was added at a group member's request after E6's outputs on photographs of the demonstration had been seen, and it was named by rule, as the parent of E6 at the same seed, with its TEST result known. E6's result is always shown, and no model is shown alone. No accuracy is shown on a photograph, which has no ground truth, and no difference between the two panels is read as a difference in accuracy; the times on the page are a demonstration, not a measurement. The results shown were selected by a rule fixed before any output of this version existed. [The shown student of the section "INT8 follow-ups registered after TEST" is offered beside E6 at the defense only.] The demonstration is not a result, and no conclusion of the study is drawn from it." The bracketed sentence is used only if item 4 has filled the shown slot by item 8(b)'s time. The defense and any record that shows this version carry the same statements.

12. **Who sees what.** AM-27 item 6 applies to every step: no AI session opens a TEST image, a mask, a per-image file, the cache or the identities of S. No AI session opens a VAL image for this amendment: the parity kit prints counts, hashes, file names, the parity's numbers and its PASS or STOP line, and no image. The demo's captures are camera photos, not dataset images; the group and AI sessions may view them, as DL-265 records, and none is chosen for what it shows (item 5(c)). PHONE-LAT 2's probe and sitting read no dataset image, and their kit prints times, states, hashes, the probe's numbers and its RESULT lines.

13. **Kits and audit** (AM-29 item 15's form). This text was audited before its commit by AUDIT-AM30-TEXT-1 (Opus 5.5 at max, under DL-279 while the Fable 5.2 limit that it records stands; PASS WITH CHANGES, with 6 blocking findings, 18 Nov 2026), whose fixes are folded in. The demo's code is lane/demo3 at the head that DEMO-3b gives by applying AUDIT-DEMO3-1's 22 pairs (Opus 5.5 at max under DL-279; PASS WITH CHANGES, 17 Nov 2026), cleared by the diff-only audit AUDIT-DEMO3B-1 (PASS, or PASS WITH CHANGES with every blocking change made and its sha256 checked by the orchestrator); that head and both audits are entered in item 9(a)'s row before the first step. This is the DEMO-1 lane's code (AM-24 item 4). A code change after that head is used only after a diff-only audit of it is entered. Each step (the export and parity kit, item 4's copy of the shown student's file, the builds, each transfer to the phone, the laptop and phone runs, the phone unpack, and PHONE-LAT 2's probe and sitting) runs from a kit or card outside the repository that names its code by commit and sha256, audited before use (DL-24, as DL-277 and DL-279 amend it), and is run by Ice De Luna after the orchestrator's GO. PHONE-LAT 2's kit is phonelat_20261110 (DL-258), changed only to add the probe of item 6(b), to time item 6(a)'s files and to run E3 at the setting of item 6(c); its audit is a diff-only audit against that kit, made and entered before the probe, and it records the probe's synthetic convolution, the thread setting of the probe's part (2) and reading (b)'s criterion (item 6(g)).

14. **What does not change.** AM-24 item 11(n)'s other clauses: its Input as AM-25 item 1 words it, its Method, its Split ("no TEST image, ever") and its Stop (the minimal version by 2026-11-12; the freeze on 2026-11-25); its Model clause for builds 1 and 2. AM-25. AM-26, but for item 1's cut and Reporting clause for slot S30-1 and item 3's list for slot S30-3; its item 2(a) is unchanged. DL-264, DL-265 and DL-268, and what Appendix D shows of build 2. AM-24 item 11(m)'s first sitting, its record (DL-258) and its reporting under PHONE-LAT-READ-1; its mkldnn-off rule for every process but E3's in PHONE-LAT 2. AM-16 item 7's ARM latency measurement, which stays cut. AM-24 item 12 for every other item, and AM-24 item 13. AM-27. AM-28. AM-29, AM-29a and AM-29b, but for AM-29 item 1's one sentence (item 6(i)). Every run, selection, artifact, value, test, threshold and conclusion of record. E3 and E6 of record are not changed, re-selected or re-scored, and the FP32 export is never a model of record. Chapters I to III are untouched (DL-20), and Chapter V is unchanged.

15. **Why.** The demo lets the manuscript and the defense show the interface that the group presents (AM-26 item 4). E3 beside E6 shows, on one photo and one input, the FP32 model and the INT8 model made from it, the step that the study measures on the dataset (DEMO-MODEL-2). A photo has no ground truth, so the pair shows two outputs and supports no claim; the dataset's own comparison stays in the results of record. The shown student is offered at the defense only: it exists only once AM-29's VAL choices' row names it (AM-29 items 3(f) and 9(d)), AM-29's VAL choices and TEST looks land in the days before the manuscript's cut, and its VAL and TEST values already enter the manuscript through AM-29's slots, so a photo adds no evidence there (DEMO-3MODEL-2). PHONE-LAT 2 gives the like-for-like figure that PHONE-LAT2-1 asks for: E3 on the phone's FP32 path with oneDNN on, against E6, in one sitting and at the same thread settings. The first sitting could give no ratio, since its FP32 path ran with mkldnn off and its thread setting did not bind (DL-258 (a)), and the phone's state is not fixed between sittings (DL-258 (b)), so E6 is timed again in the same sitting. The probe checks, before any timing, that the thread setting binds with oneDNN on and that E3's output stays within item 6(b)'s bounds with it, since PHONE-FIX-1's reason is not known. The shown student is timed by rule (PHONE-LAT2-1), and its phone row goes to the defense and the final manuscript only, and, as in the demo, never to the manuscript submitted by 2026-11-23. No value and no demo output is the reason for anything here.

## AM-27a — The qualitative TEST figures redrawn for the final-defense revisions: Figures 4.9 to 4.13 rendered again from the saved arrays of DL-267's run, in the colours and layouts that Items 4 to 6 of the final-defense revisions specify (the amendment that AM-27 item 8 requires for a later use of the saved TEST arrays; amends AM-27 items 3 and 5 for this rendering, and item 6 only to add NOTE lines that carry counts; for this rendering only, amends rulings QUAL-A-1 Q3, Q4 (the key, not the rule), Q8 (the label's words and lines, not the value) and Q10 (its conditions (a) and (e) and the words "shown nowhere" of (f): the use it allows on TEST, the decision-log row it names and where the first figures are shown) and QUAL-AUD-1 N-10 (the opaque layer, not the scaling) and F-08; gives up the colour-blind-safe keys of the first rendering; amends no registered run; adds no test and no result; changes no registered analysis)

Dated 2026-12-01. Status: DRAFT v4 (ORCH-10 under the group's delegation, started by Ice De Luna's "GO REPLAN-1" of 2026-11-30 15:22 +08:00; lane C's audit AUDIT-AM27a of 2026-11-30 and the second audit AUDIT-AM27a-2 of 2026-11-30 and 2026-12-01 folded in; Ice De Luna's OK of this final text: "AM-27a v4 OK, sha256 5bc91eb98452497e17867e72b39cd9b6618f47977ea4b37e3d4bc7ce537277a7" at 13:15 +08:00 on 2026-12-01; its decision-log row is DL-326).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches the remote. Before then no array, image, mask or
  per-image file of DL-267's run is read for a new rendering.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already made or a TEST evaluation.
- **Written after the defense, before any new rendering.** AM-27 item 5 says that "a fault of layout
  is corrected by rendering again from the arrays that the run saved, never by a new selection or a
  new prediction", and ruling QUAL-A-1 Q10 lets a re-render come from a commit that differs from the
  predict commit in scripts/qual_render.py alone. The changes asked for are more than a fault of
  layout (new panels, new colours, a new error-map key), so this amendment registers them; the route
  stays AM-27's: the saved arrays, no new selection, no new prediction.

State at amendment (as of the commit).
- AM-27's one use of TEST was made on 2026-11-13 (DL-267): the nine images of S by DL-182's rule,
  the four models of record at seed 42, 63 tiles within 1e-6 of their records with equal confusion
  counts (largest gap 0.0), eleven figure files, the run's manifest, and the arrays the predict steps
  saved (canvases, masks, predictions, Figure 4.2's original pair), each named by sha256 in its
  predict record, in plantseg_runs/qual1_tday_20261113T124754Z on the laptop. No AI session opened
  any of them, apart from the one figure that DL-269 (i) records (shown to the orchestrator's session
  at 20:49 +08:00 on 2026-11-14, against AM-27 item 6); nothing in this amendment rests on it. The
  group viewed the figures (AM-27 item 6), and the panel saw them at the final defense.
- The figures appear in the final-defense manuscript as Figures 4.9 to 4.13 (AM-27 item 3's
  Figures 4.2 to 4.6; item 3 lets the number change with the manuscript's numbering).
- The final defense was held on 2026-11-26. The panel asked three things of these figures (Items 4
  to 6; CJD and Alarcon): to show the input image, the model's output and the ground truth side by
  side; to show how the segmentation works, or its accuracy, better; and to use warmer, more visible
  colours. The group's answer, chosen after the TEST results were known and after the group had
  viewed the figures of DL-267, is the specification in Items 4 to 6 of
  Revisions_Panel_Suggestions_Final_Defense.docx (sha256
  f8a9da48ae2f3cfabc708d4a9cafad49820f05b4a56dcd3d96e53d78b534f373, as built on 2026-12-01): Figure
  4.9 as six panels; Figure 4.10's columns as input, teacher, E1, E3, E6, ground truth, with each
  prediction's per-image value printed; Figure 4.11's errors in four colours; warm colours over a
  greyscale copy of the image at 60% opacity with a 2-pixel outline; the same colours and greyscale
  in Figures 4.12 and 4.13; the reading order input, outputs, ground truth in every figure.
- Known results: the TEST results of record (DL-249), the exploratory records to DL-325 and AM-29's
  looks. None was made by or for this rendering.

1. **The use.** The five figures are drawn again from the same nine images and the same saved
   arrays of DL-267's run. No model is loaded, no image outside S is read, nothing is selected and
   nothing is predicted: the saved arrays are the predictions of record's run, so no prediction is
   recomputed. The render step reads only what AM-27's render step read: S.json and the select
   record, the four predict records, their checks and values files, and the arrays they name, each
   re-hashed against its record before it is drawn.
2. **The display.** (a) Figure 4.9: one row of six panels on the 50th-percentile image: the input
   photograph as read; the 512 × 512 canvas; E6's predicted mask; that mask over the image; the
   ground-truth mask; E6's agreement map, with E6's per-image disease-only mIoU of record under it.
   E6 is the model that the first rendering traced, that the text under the figure describes and
   whose per-image score chose the image (DL-182 item 2); no model is chosen here.
   (b) Figure 4.10, k = 9 in three parts: input, teacher, E1, E3, E6 and ground truth, the masks over
   the image, each prediction's per-image disease-only mIoU of record under it. (c) Figure 4.11,
   k = 9: input and the error maps of the four models, yellow for a disease pixel given its own
   class, red for one predicted as background, orange for one given another disease and magenta for
   a background pixel predicted as disease (QUAL-A-1 Q4's class-level rule unchanged; its false
   negatives drawn as missed and wrong disease, as Figure 4.13 already drew them). The four colours
   are the warm set that Item 6 names, not a colour-blind-safe set: by the measure of
   scripts/smoke_qual.py (S6) the closest two, yellow and orange, are 10.8 apart, and orange and magenta 14.4, where the first
   rendering's keys were held to 15. The legend and Figure 4.13's named pairs carry the difference.
   Seven class colours lie under 3 CIEDE2000 of one of the four for normal vision (classes 21 and 42
   near the yellow, 43 and 85 near the red, 45 and 66 near the orange, 102 near the magenta; the
   nearest, class 85, is 0.2 from the red); where both kinds of key stand in one legend (Figure 4.9),
   the error keys carry the prefix "(f)". (d) Figure 4.12, k = 3: the clean and
   three corrupted rows; columns input, E1, E3, E6 and ground truth. (e) Figure 4.13, k = 3:
   unchanged except the colours (QUAL-A-1 Q5; QUAL-AUD-1 F-05 and F-07 unchanged). (f) Colours:
   every class keeps one colour in every figure, the colour that Item 6's palette() gives its class
   index (the function that Item 6 gives the demo; the list of 116 is pinned by sha256
   59caa1bdd3cfafcc82b22c4bd8b18fb26cd288d34abb460830eef6fb2f96cf3d); this replaces QUAL-A-1 Q3's
   present-first list for this rendering. The list keeps neighbouring class indices at least 115 RGB
   units apart but not every pair: 101 of the 6,555 pairs lie under 3 CIEDE2000 for normal vision,
   none of them two diseases of one host plant (the smallest there is 6.1), so two classes shown in
   one part may look alike. The step counts the pairs it shows that lie under 30 RGB units, a rough
   count and not a measure of what the eye sees, as information only. Figures 4.11 and 4.13 tell a
   wrong disease from the right one whatever the colours. (g) Over a photograph: the photograph in
   grey (its luminance mapped into [40, 175]); the background class never painted; every other label
   at 60% opacity with a 2-pixel outline in its own colour; the padding in light grey (215), opaque,
   whatever was predicted there. Blended colours therefore appear, in place of the opaque layer that QUAL-AUD-1
   N-10 accepted as built; N-10's scaling (nearest for label maps, the box filter for photographs) is
   unchanged, and the legend shows each colour pure. Mask panels (Figure 4.9 (c) and (e)) are solid on
   black. (h) The only numbers a figure prints are per-image values of record (AM-27 item 4;
   QUAL-A-1 Q8), as percentages with two decimals. The label is shorter for this rendering: Figure
   4.9 (f) prints "Disease-only mIoU: xx.xx%" on up to three lines, and Figure 4.10 prints the
   percentage alone under each prediction, with one line under its legend that names it. This
   replaces Q8's label "Per-image disease-only mIoU: xx.xx%" and its two lines. (i) Black is keyed "Background" only where a mask
   panel shows it (Figure 4.9); over a photograph the key reads "Image in grey: background (not
   painted)". This replaces QUAL-AUD-1 F-08's key for this rendering.
3. **The check, again.** Before anything is drawn: (a) AM-27 item 4's gate as the render step
   applies it (every predict record of the run present and its own; every array re-hashed against
   its record; every tile checked and passed on 2026-11-13); and (b) for each of the 63 tiles, the
   per-image disease-only mIoU recomputed from the saved prediction and the saved mask with the
   evaluator's own function (src.eval.metrics.per_image_miou, 116 classes, classes 1 to 115, ignore
   255, as src.eval.evaluate.evaluate_model calls it) equals the official value of record within
   1e-6. One miss stops the step and nothing is drawn; a second attempt follows only after a
   decision-log row states the cause. Chapter 4 states the outcome.
4. **Code, audit and run.** The code is scripts/qual_render.py alone, changed in one commit on a
   lane branch whose one parent is e79dfacae060cab747a4ad87c1b50a0c29d2634d (AM-27 item 5's audited
   commit). QUAL-A-1 Q10's conditions (c) and (d) hold as written: the render commit differs from the
   audited commit in scripts/qual_render.py alone, checked with git by the kit; the orchestrator reads
   the diff and gives a numbered GO for a render-only block. Condition (b) holds for TEST: the change
   is made on synthetic arrays and viewed on VAL arrays (the dry run below), and on no TEST array.
   Condition (f) holds but for its last two words: the arrays are re-hashed, the TEST gate still
   holds, the output goes to a new folder, and the first figures are kept. Conditions (a) and (e) and
   (f)'s "shown nowhere" give way for this rendering: the use answers the panel's requests, not a
   fault of layout that Ice reports; the decision-log row before the run is this amendment's, which
   --rerender names in place of a row that states a fault; and the first figures, which stand in the
   final-defense manuscript and which the panel saw, are kept as a record and stay in the revised
   manuscript only as item 6 says. As Q10 says, nothing is selected or predicted anew, no
   change follows from what a model output, and the manifest records both commits. The figures go into a new folder (figures_am27a) with
   manifest_figures_am27a.json beside it, and nothing is overwritten. The file's Inputs class, its
   re-render and font functions, its columns and its pair_lines and confused_pairs are AM-27's
   audited text unchanged; wrap, which the pair functions call, differs in one STOP message. Its
   smoke runs outside the repository on synthetic data only (smoke_am27a.py, its sha256 in the
   decision-log row; it reuses scripts/smoke_qual.py's synthetic and wiring runs unchanged, and that
   file's own figure checks name the old figures and do not apply to this commit). The smoke's check
   of the evaluator's own function runs only where torch and src.eval import, so the full smoke is
   run in the image of record before the dry run below. Lane C's audit of 2026-11-30 (AUDIT-AM27a)
   and a second audit of the final file, this text and the kit (AUDIT-AM27a-2) are recorded in the
   decision log before the run (DL-24). Before the run, the render commit renders once, in the image of record, a copy of the
   VAL run of 2026-11-13 that was made from e79dfaca (DL-266's run 4), as a check of the code on real arrays;
   its figures are VAL figures, and the group views them. The run is made once, from the render commit,
   whose scripts/qual_render.py is the file that the second audit read (its git blob stands in the
   decision-log row of the audits), on the laptop that holds DL-267's run folder, in the image of record
   sha256:cb413304e2445e5c8ac3786f7a370f2ed05a07d11843b11687bb9eb23dc32c2b, with the font of DL-267's
   run, by a kit that Ice De Luna runs after the orchestrator's numbered GO. The laptop's clone is a
   new clone at the render commit under QUAL-CLONE-1's four patterns, its guard passed before the
   step, as in DL-267; a clone that an AI session reads uses QUAL-CLONE-1's first three sparse
   patterns. Before the step the kit holds S.json, the select record and the four predict records to
   the sha256 that DL-267 gives them, and the step prints them again.
5. **Who sees what.** As AM-27 item 6, with NOTE lines added (they carry counts only): no AI session
   opens a TEST image, a mask, a per-image file, the cache, the identities of S or a figure of this
   run. The kit prints counts, hashes and PASS, NOTE or STOP lines. The group views the figures and
   places them in the manuscript; a fault the group finds is described in words that say nothing
   about what a model predicted. The run's manifest stays with the TEST session's records, outside
   the repository; the decision-log row of the run gives its sha256 and the sha256 of each figure.
6. **Reporting.** Chapter 4 says that the figures were drawn again after the final defense from the
   same images and predictions, in the colours of Item 6, and that every image again matched its
   recorded value (the revisions' Items 4 to 6). If the run passes by 12:00 +08:00 on 2026-12-02, by
   the clock, all five figures of this rendering replace DL-267's in the revised manuscript, whatever
   they show; none is mixed with the first rendering. If it has not passed by then, the figures of
   DL-267 stay in the revised manuscript unchanged and the revisions say so; nothing is substituted.
   The run may then be made later under this amendment, unchanged, for a later version of the
   manuscript only; if it passes, all five figures of this rendering replace DL-267's in that
   version, whatever they show, and none is mixed with the first rendering.
7. **What does not change.** This rendering runs no model and scores nothing on TEST, and it gives
   no model or artifact a TEST look. AM-19 item 1(c), AM-22 item 1(h), AM-24 item 2 and AM-27 item 8
   stand as AM-28, AM-29 and AM-29a amend them for their own looks. DL-182 stands; its item 5 stands
   as AM-27 item 5 reads it: no image is replaced or cropped and no prediction is made anew; the
   saved predictions are shown again in other colours. AM-27 items 1, 2 and 4, item 6 but for the
   NOTE lines of item 5 here, item 7's reporting rules (the figures are examples chosen by DL-182's
   rule, each image is shown as it came out, the check's outcome is given and no claim rests on a
   figure; its cut of 2026-11-15 is spent) and DL-267's figures as a record stand. The demo's colours are
   DEMO-PAL-1's matter, not this amendment's. Any other later use of TEST still needs its own
   amendment.
8. **Why.** The panel asked for clearer and warmer figures at the final defense, and the group chose
   these changes in answer. They change what a reader sees, not what a model predicted: drawing from
   the saved arrays keeps every prediction and every value of record as it was, and the recheck
   shows it.

## AM-30a — The phone demo's colours for the revised manuscript: Item 6's palette() and new Appendix D screenshots (amends, for the palette and those screenshots only, AM-24 item 11(n)'s Stop and its Reporting clause as AM-26 item 1 words it, the demo's cut that AM-26 item 1 sets in place of the cut of AM-24 item 12, AM-26 item 3 and AM-30 items 8(d) (as item 4(e) reads it), 10 and 14, with DL-265's sentence on a later version read with them; opens one slot under DL-269 (a); amends no registered run; adds no test and no result; changes no registered analysis)

Dated 2026-12-01. Status: DRAFT v3 (ORCH-10 under the group's delegation; DEMO-PAL-1, approved by Ice De Luna at 15:22 +08:00 on 2026-11-30 in the words "DEMO-PAL-1 OK"; AUDIT-AM27a-2's finding K2-MAJ-2 and the orchestrator's ruling AUD-AM27A-3 (option A), which require this amendment before the demo is rebuilt; AUDIT-DPAL1 and the orchestrator's ruling AUD-DPAL1-1 on the kits (ORCH-10, 1 Dec 2026); the audit of this text, AUDIT-AM30a-1 (PASS WITH CHANGES; its 41 fixes applied under the orchestrator's ruling AUD-AM30A-1-1, ORCH-10, 1 Dec 2026); Ice De Luna's OK of this final text: "AM-30a v3 OK 5e3ab2f0" at 16:41 +08:00 on 2026-12-01, on the text of sha256 5e3ab2f0fd7a89367522ab9497b53b0c0eacdd1b8c761d1c628dfab3468826e6; its decision-log row is DL-332, which gives that sha256 and the committed text's).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the
  results known when it is written. A dated bracket note only points to a later record or records an
  outcome.
- **In force** from the time its commit reaches master on the remote, and only if that is before 12:00 +08:00
  on 2026-12-03 (ruling AUD-DPAL1-1), by the clock, never by a demo output, and before any step of
  item 1 is made (a step: the push of item 1(a), the build of item 1(b) or the copy of item 1(c); the
  kits, ctx_PAL1 and the kits' simulations, prepared before this text, are not steps). Step 1's GO is
  given only after the orchestrator has found this text's commit on master and entered the time at
  which it reached master in its ledger and in item 5's row. If its commit reaches master
  later, or a step of item 1 was made before, it is void: no step of it is made, Appendix D
  keeps build 2's captures, the revisions' Item 6 is answered by Figures 4.9 to 4.13 as AM-27a item 6 leaves them, and
  Item 6's rows on the demo are left out of the revised manuscript; a later version then needs a new
  amendment. Before this text is in force no step of it is made. Whether and when this text is
  committed is never decided by a demo output. Approval gates nothing here.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule
  only through a new amendment, which lists the results known when it is written. It never reopens a
  run already launched or a TEST evaluation.
- **Written after the final defense and before any output of this version.** This text was written
  after the final defense (2026-11-26), after the panel's revisions were set (Item 6 of
  Revisions_Panel_Suggestions_Final_Defense.docx, sha256
  f8a9da48ae2f3cfabc708d4a9cafad49820f05b4a56dcd3d96e53d78b534f373), after AM-27a's commit
  (DL-326 to DL-329) and after AUDIT-DPAL1 had read the kits; and before the
  commit of item 1(a), before any build of the version it allows and before that version had run on
  any photograph. The outputs of build 2 on the three photographs of item 2 are known (DL-265;
  DL-268), and so are Item 6's palette() and its 116 colours (AM-27a item 2(f)). The version runs
  build 2's model, preprocessing and engine, so a result of it is meant to differ from build 2's on the
  same photograph only in the colours in which the classes are drawn, in the Overlay setting that a
  capture shows and in its time; item 3(b) checks the class names and shares against build 2's. It chooses no model,
  no setting and no result; the demo has no result (AM-24 item 11(n)).

State at amendment (as of the commit; the commit's decision-log row lists every row and record read
after this text was written).
- The demo. Its minimal version (DL-264) and build 2 (DL-265) serve E6 seed 42 alone (INT8, QNNPACK
  TorchScript, sha256 cf14ae0362d07f6a576405320780622f504f1bccd032335c2968c02e37dbb0bb). Build 2's code
  is lane/demo at 72e3196ec9f0e0db361f0c561cf9a2e371095ced. Appendix D shows build 2's results:
  Figures D.1 to D.3 on the laptop and D.4 to D.6 on the phone, of 13578.jpg (set 1), 1000003127.jpg
  (set 2, chosen by the researchers after that set's results had been seen; DL-268 (1)) and 13573.jpg
  (set 3), with the display crop of DL-268 (2). AM-30's defense version and its records (DL-314 to
  DL-325) are as recorded; slot S30-1 was not filled (ruling DEMO-APPX-1a;
  DL-331 of this text's commit). The demo froze on 2026-11-25 (AM-24 item 11(n); AM-30 item 8(d)).
- AM-27a is in force (DL-326 to DL-329). Its rendering of Figures 4.9 to 4.13 in Item 6's colours was
  run on 2026-12-01 (DL-330, the row of AM-27a item 5), as of the commit.
- The revisions' Item 6 (Alarcon) asks for the same colours in the demo: palette() of demo/common.py
  replaced, the demo rebuilt from build 2, the six results of Figures D.1 to D.6 taken again on the
  same two devices with the same photographs, four FIND/REPLACE rows and a new last row of Table D.1,
  with [COMMIT], [DATE], [VALUE] and [FIGURES] to fill.
- The kits (DEMO-PAL-1; thesis_prompts/demopal1_20261201, outside the repository): a commit kit, a
  laptop kit and a phone kit with a README. AUDIT-DPAL1 passed them after fixes, with 35 patch items
  (ruling AUD-DPAL1-1). None has run; the laptop holds ctx_PAL1, made from build 2's context with demo/common.py
  replaced, from which nothing has been built.

1. **The version allowed (PAL1).** One later version of the demo, for display only: build 2 with the
   function palette() of demo/common.py replaced by the revisions' Item 6's palette(), whose 116
   colours are the list that AM-27a item 2(f) pins (sha256
   59caa1bdd3cfafcc82b22c4bd8b18fb26cd288d34abb460830eef6fb2f96cf3d), and nothing else changed.
   (a) Code: one commit on a new branch lane/demo-pal1, whose one parent is
       72e3196ec9f0e0db361f0c561cf9a2e371095ced, changing demo/common.py alone (the file's sha256
       8075ad7c…, git blob 8b1192b1…; the commit's tree 0c9e65d3…), with no trailer. The branch is
       pushed once and never forced; lane/demo and master are not touched.
   (b) Laptop: a Docker image built from build 2's 46 context files with demo/common.py replaced (the
       context's sums file has sha256 fc7560e6…, which differs from build 2's in that one line), whose
       installed packages equal those of build 2's image
       (sha256:c93feb7641f6461e2903428384323d96cf5c8825b0fc285c4c37421594a90307) by pip freeze,
       compared byte for byte; the lane's smoke passes 8 of 8 before the server starts. After a stop for
       the packages, the image is the one that item 3(a) makes from build 2's image.
   (c) Phone (the Huawei nova 5T, the server in Termux): a new folder copied from build 2's folder on
       the phone, whose 46 files are checked before the copy, with demo/common.py replaced and the 46
       files checked again; build 2's folder is left as it is.
   (d) Model, preprocessing, engine and page: build 2's (E6 as above; the page of DL-265). Each server
       prints the model's sha256 and the engine before any upload and loads no other model. Only the
       colours in which the classes are drawn change.
   (e) The kits: DEMO-PAL-1's commit kit, laptop kit and phone kit with their README, as AUDIT-DPAL1's
       Appendix A patches them and as this text's audit fixes them. Their sha256, and those of the
       sums files that they check, are entered in this text's decision-log row; the orchestrator reads
       them diff-only against AUDIT-DPAL1's Appendix A and this text's audit before step 1's GO (DL-24,
       as DL-277 and DL-279 amend it); each is run by Ice De Luna after the orchestrator's numbered GO
       on its sha256, one laptop kit at a time (LS-1); and no other kit makes a step of this text, but
       under item 3(a).
2. **Photographs, runs and captures, fixed now.**
   (a) The photographs are those that Figures D.1 to D.6 show now: 13578.jpg, 1000003127.jpg and
       13573.jpg, as the placed copies that DL-265 records (AM-25; the sums file of the sixteen, sha256
       b3741841e1660357eba45f9365cd2d2df1f060642502d4be49a9b40a6b7d3e55), checked by sha256 on each
       device before its server starts. 1000003127.jpg is DL-268 (1)'s choice, made after build 2's
       results of set 2 had been seen. It is kept, so that each figure shows the photograph it showed;
       no new choice is made, and Appendix D's sentence on that choice stands.
   (b) The runs: the laptop first (Figures D.1 to D.3), then the phone (Figures D.4 to D.6), as AM-24
       item 11(n)'s Method asks. If the laptop has no passing run after item 3(a), no phone run is made
       and item 5's fallback applies; otherwise the phone's run is started by the end of the day after
       the laptop's passing run, by the clock, whatever the laptop's results show, and a run not started
       by then is entered as not made, with its reason, and item 5's fallback applies. On each device the three photographs are uploaded in that order, each
       once, and each upload is identified by the sha256 that the server prints. A run fails when its
       kit ends with a FAIL line, as it does on a repeated file, a file that is not one of the three or a
       fourth upload. An upload out of that order is a deviation: the run stands, and each capture is
       matched to its photograph by the sha256 that the server printed and by time (DEMO-ORDER-1).
   (c) The overlay: the Overlay slider is left at the page's 60% and is not touched. A capture at
       another setting is kept and its setting stated; it is never retaken (AM-30 item 5(b)).
   (d) The captures: two after each result, whatever it shows: A, the photograph with its result and
       the Overlay row; B, the rest of the page down to its footer (DL-265's form; the kits say how
       each is taken on each device). A missed capture is never mended by a new upload. If more than
       two captures follow a result, the first two by time are A and B, and the others are kept as
       evidence and shown nowhere.
3. **Failures, the check and what is shown.**
   (a) A run that fails on a fault of the block, the cable or the picker is made once more, whole,
       by a kit under a new name that differs from the failed one only in its names and in the fix of
       that fault, read diff-only by the orchestrator before its GO, whose sha256 is entered in item 5's
       row, and never for what the model output (DL-265's rule; AM-30 item 5(d)). A missed capture, or a
       capture that fails (b), is not such a fault and is never mended by a repeat. The failed run is
       kept as evidence and shown nowhere. A kit that stops before its first upload makes no run
       (DL-265 (4)): it is run again where its guards allow, or once replaced as above; a stop because
       the packages differ from build 2's (item 1(b)) is answered once, by a kit under a new name that
       makes the image FROM build 2's image, by its id, with demo/common.py replaced by the file of item
       1(a) and nothing else, read diff-only by the orchestrator before its GO; before its server starts,
       its files under /app are checked against build 2's image's by sha256 (equal but for
       demo/common.py) and its pip freeze against build 2's (equal). If that kit stops too, PAL1 is not
       built on that device, and item 3(c) applies.
   (b) Before any text is changed, and whatever the results show, the orchestrator views the twelve
       captures beside the runs' outputs and records for each, as met or not met: that A shows the whole
       photograph with its result and the Overlay row with its value; that B reaches the footer, and that
       the swatches of its class list (the page's pure colours; A shows them blended with the photograph)
       lie in Item 6's warm band only (hues from 300° to 55°: no green, cyan or blue); that the class
       names and shares in B equal those of build 2's capture of the same photograph on the same device
       (DL-265), as the check that the outputs are build 2's; and that the server printed the card's
       sha256 and the engine qnnpack before its first upload. It also records the Overlay value that A
       shows. A criterion not met is entered with its capture, and nothing is mended for it.
   (c) PAL1's captures replace build 2's in all six figures or in none, whatever they show. If, after (a), a result has no
       capture A or B, or a capture fails (b), Appendix D keeps build 2's six figures and item 5's
       fallback applies. No capture is chosen among, retaken or edited, and a display crop is made
       only by DL-268 (2)'s rule, panels (a) of Figures D.1 to D.3 taking it if, and only if, they take it
       in the manuscript as it stands at this text's commit.
   (d) Item 6's brackets are filled from item 5's row on master: [COMMIT], the commit of item 1(a);
       [DATE], in the new row of Table D.1 the day of that commit and elsewhere the day of the runs
       (each day, if two); [VALUE] and [FIGURES], the Overlay value that each capture A shows, with its
       figures, one "[VALUE]% in Figures [FIGURES]" for each value, joined by "and to", as in the
       sentence that the row replaces.
4. **The clauses amended, for PAL1 and its captures only.**
   (a) AM-24 item 11(n)'s Stop: the freeze of 2026-11-25 (read as 00:00 +08:00 on that day; AM-30
       item 8(d)) stands for every version of the demo but PAL1. PAL1 is built and run after it, once
       on each device but as item 3(a) allows, and only while this text is in force.
   (b) The demo's cut that AM-26 item 1 sets (12:00 +08:00 on 2026-11-16) is, for PAL1's captures,
       the submission of the manuscript revised after the final defense; item 5 governs.
   (c) AM-24 item 11(n)'s Reporting clause, as AM-26 item 1 words it and AM-30 item 8(b) extends it,
       gains, after "the E3 and E6 pair of the defense version that AM-30 admits": "and, in the
       manuscript revised after the final defense only, AM-30a's version PAL1, whose captures replace
       build 2's in Figures D.1 to D.6 as AM-30a items 3(c) and 5 allow".
   (d) AM-26 item 3's list, and AM-30 item 10's, of what may change for the demo after the freeze
       gain, in the manuscript revised after the final defense only, the rows of the revisions' Item 6 as the file
       revisions_item6_rev_20261201f.json gives them, with the correction of this text's audit (sha256
       4e9fb1acfa208c426f8be7807f63c2d6a782a85398974877583a9f4983c03c10, entered before Ice De Luna's
       OK; no other wording is used):
       one in Chapter IV's paragraph on the demonstration; three in Appendix D, on the overlay, on
       retakes and on departures; a new last row of Table D.1; and the captures of Figures D.1 to D.6.
       They are given as Ctrl+F FIND/REPLACE rows in passive voice, with their brackets filled by item
       3(d). These rows, the captures and Appendix B's rows below are a slot that DL-269 (a) allows
       after the numbers freeze, opened here (S30a-1): it is filled by completion alone, through the
       orchestrator's builder, from item 5's row on master, and the fill is entered in the decision log
       (DL-269 (a); AM-30 item 9(i)'s form). If PAL1's captures replace build 2's, Appendix B's amendment list gains AM-30a's row and Table
       B.6 gains item 5's row, in the form that AM-30 item 10 sets for slot S30-3; otherwise
       Appendix B is not changed for the demo. Nothing else of the manuscript changes for the demo, and nothing waits for it.
   (e) AM-30 item 8(d): its reading of the demo's freeze (00:00 +08:00 on 2026-11-25) holds for PAL1
       as (a) gives it, and no build of the defense version is made after that time, as written; PAL1 is
       not a build of that version. AM-30 item 14 reads, for PAL1 only: the Stop of
       AM-24 item 11(n) as (a) gives it; "AM-26, but for item 1's cut and Reporting clause for slot
       S30-1 and item 3's list for slot S30-3" with ", and for PAL1 as AM-30a amends them" added; and
       "what Appendix D shows of build 2" with ", until PAL1's captures replace it under AM-30a" added.
       DL-264, DL-265 and DL-268 stand as the records they are. DL-265's sentence "a later version goes
       only to the defense and MVA" restates AM-24 item 11(n)'s Reporting clause and is read with (c).
5. **Records** (AM-24 item 9; AM-26 item 2(b), which applies to PAL1 as written). PAL1's captures
   enter the revised manuscript only if a decision-log row, marked "exploratory (AM-30a)", entered by the end of the day after the last
   run (AM-24 item 9) whatever the captures show and committed to master before that manuscript is
   submitted, by the clock, never by a demo output, gives: the time by the clock at which this text's commit reached master, from its kit's
   record, and the orchestrator's GO of each step; the commit of item 1(a), with the commit kit's record
   by sha256; for each device, the time by the clock at which PAL1 was built there, the photographs'
   check by sha256, the laptop image's id and its pip
   freeze comparison, the check of the phone folder's 46 files, and the model's sha256 and engine as
   each server printed them; for each run, the device, the times, each upload by the sha256 that the
   server printed, each capture by sha256, the Overlay value of each capture A, and every deviation;
   the outcome of item 3(b); every failed run of item 3(a) with its reason; the kits and the sums files that they check by sha256; and each kit's output files and the
   capture map by sha256. If
   no such row is on master by those times, or item 3(c) keeps build 2's figures, Appendix D keeps build 2's
   captures, Item 6's rows on the demo are left out, and Item 6 is answered by Figures 4.9 to 4.13
   as AM-27a item 6 leaves them. An item that is not made is entered with its reason (AM-24 item 9).
6. **What does not change.** AM-24 item 11(n)'s other clauses: its Model clause (PAL1 serves build
   2's E6), its Input as AM-25 item 1 words it, its Method and its Split ("no TEST image, ever").
   AM-25. AM-26, but for item 1's cut and Reporting clause and item 3's list, for PAL1; its item 2 is
   unchanged. AM-30, its defense version, its slots and its records (DL-314 to DL-325), but for items
   8(d), 10 and 14 as item 4 reads them for PAL1; AM-30 item 5(c)'s rule for that version stands.
   DL-264, DL-265 and DL-268 as records, and the 64 screenshots that DL-265 records. AM-27 and AM-27a;
   the figures and the demo share Item 6's colours only. PAL1 and its captures serve the manuscript
   revised after the final defense only; any other use, the MVA track's included, needs a new amendment. Every run, selection, artifact, value, test,
   threshold and conclusion of record; E6 and E3 of record are not changed, re-selected or re-scored.
   The demo shows no accuracy on a photograph and is never a result; its times are a demonstration,
   not a measurement; its class names are the model's output, not a diagnosis. Chapters I to III are
   untouched (DL-20), and Chapter V is unchanged. DL-269 (a)'s numbers freeze stands, but for the slot
   that item 4(d) opens, and AM-24 item 12 stands but for the demo's cut, as AM-26 item 1 and item 4(b)
   read it.
7. **Why.** At the final defense the panel asked for warmer, more visible colours in the demo and for
   Appendix D's results to be taken again with them (Item 6; Alarcon), as it asked for the figures,
   which AM-27a redraws. The change is of display only: the same model on the same photographs is
   expected to give the same predictions (item 3(b) checks the class names and shares), and only the colours in which they are drawn change, so the manuscript's
   figures and its demo use one set of colours. The committed text allows no rebuild after the freeze
   and no later version in the manuscript unless an amendment names the clauses (AUDIT-AM27a-2,
   K2-MAJ-2); this is that amendment.

## AM-32 — For the MVA 2027 paper only: latency and peak memory on one Raspberry Pi 4 with each process pinned to fixed cores (oneDNN off), the eight SE gates kept in FP32 at seeds 43 and 44 on VAL, and the first images of S from AM-27a's Figure 4.10(a) (amends, for these items only: AM-24 item 8, and item 11(m)'s Models, Method, May-show, Stop and Slot clauses, for Item A; AM-29 item 1's bar on latency and efficiency scoring, and AM-29 item 11's bar on a latency, size or efficiency claim and on setting a mixed-precision model beside an INT8 model's efficiency, for G2's seed-42 file in Item A and for Item B's reporting (items 2(a), 2(g) and 3(d)); AM-29 item 2(e)'s "no other seed is swept", and AM-24 item 5's bar on re-scoring a model of record through a group as AM-29 item 2(g) reads it, for E6 at seeds 42 (item 3(e)), 43 and 44 through G0 and G2 on VAL (items 3(a) and 3(e)); and AM-27 item 7 and AM-27a item 7, for Item C, as the amendment that AM-27 item 8 and AM-27a item 7 require for a later use of TEST's figures; amends no registered run, TEST evaluation, test, result or conclusion; adds no test)

Dated 2026-12-05. Status: DRAFT (Ice De Luna's OK under the group's delegation, 2026-12-17 21:55 +08:00, in the words "licence member: Ainsley De Luna; AM-32 v7a OK 1663da75", on the text of sha256 1663da75644c4cad10c32bcd6fec6d8dc55dfe1b3e8b3fce56f523c446551977; the orchestrator's rulings MVA-REVIEW-1 (a) to (c), MVA-REVIEW-1b and PRO-DEC-1 (ORCH-10, 1 Dec 2026); Ice De Luna's approval of MVA-D811-1's decisions D1 to D17 and of PLAN-AMEND-PI-1, 2026-12-05 19:03 +08:00; Ice De Luna's approvals of PLAN-AMEND-PI-2 (ORCH-12), 2026-12-11 18:23 +08:00, and of PLAN-AMEND-PI-3 (ORCH-12), 2026-12-13 13:29 +08:00; Ice De Luna's approval of PLAN-AMEND-REVIVE-1 (ORCH-12), 2026-12-17 21:09 +08:00; its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the results known when it is written. A dated bracket note only points to a later record or records an outcome.
- **In force** from the time its commit reaches the remote, and only if that is before any step of Items A to C (a kit's laptop self-test included) and before 20:00 +08:00 on 2026-12-22. If its commit reaches the remote later, it is void and no item is made, and no later version is written (PLAN-AMEND-REVIVE-1). This text first set 20:00 +08:00 on 2026-12-15; that time passed with the text not committed and no value of Items A to C in existence, and PLAN-AMEND-REVIVE-1 (Ice De Luna's approval, 2026-12-17 21:09 +08:00) set 2026-12-22 and moved Items B and C's cut to 2026-12-27 (item 6), before this text's commit.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule only through a new amendment, which lists the results known when it is written. It never reopens a run already launched or a TEST evaluation.
- **Written after the results.** This text was written after the TEST results of record, every registered result, AM-29's Step 1 and looks, DL-258's phone sitting, PHONE-LAT 2's failed probe, AM-27a's redrawn figures and AM-27b's run not being made were known, and before any step of Items A to C existed. Its items were chosen after those results were known, on an outside model's review of MVA draft v1.1 and the orchestrator's ruling MVA-REVIEW-1; Item C's source and licence rules (MVA-D811-1's D12 and D13, written on 2026-12-01) were approved on 2026-12-05, after AM-27b's run was known not to be made.

State at amendment (as of the commit; the commit's decision-log row lists every row and every value read after this text was fixed).
- Every decision-log row up to DL-334 at 2e8d369e083c0eb0d81ce86cab9bb7f50d5ad543 (K4's merge commit on master) is known, and everything that the States of AM-27a, AM-29, AM-29a, AM-29b, AM-30 and AM-30a list.
- TEST. The TEST results of record (DL-249) and AM-28's and AM-29's looks are known. AM-27's Figures (DL-267) and AM-27a's redrawn Figures 4.9 to 4.13 (DL-330, each by sha256) show the predictions of the teacher, E1, E3 and E6 on the nine images of S; the group has viewed both sets, and AM-27a's are in the revised thesis manuscript. No AI session has opened a figure of AM-27a's run (DL-330). Two figures of AM-27's run reached an orchestrator's chat against AM-27 item 6: on 2026-11-14 one figure of the manuscript, a TEST image of S with its per-image scores (DL-269 (i)); and on 2026-12-01 the defended Figure 4.9, DL-267's fig4_2.png, which shows the 50th-percentile pick (AM-27 item 3(a)), the second image of Item C, and which ORCH-10, the orchestrator that drafted this text, saw (DL-333). Nothing in Item C rests on either: its source follows a dated rule (item 4(a)), its images follow DL-182, and its columns follow AUDIT-AM32-TEXT-1's F-03, written before that screenshot, in MVA-D57-1's order (Q6). So Item C's tiles are known to the group in content. AM-27b, which would have redrawn the same figures in other class colours, was not committed to master and its TEST run was not made: its text was never in force, and its cut, 12:00 +08:00 on 2026-12-03, passed with no TEST run made (DL-334). AM-27a's figures are therefore the thesis's figures of record.
- VAL. E6's converted VAL of record: seed 42 0.33082112669944763 (DL-131), seed 43 0.3489743173122406 (DL-143), seed 44 0.319689005613327 (DL-145). DL-293's groups at seed 42, among them G2 0.3531908094882965, +0.022369682788848877 over G0, with INT8 shares of parameters and of MACs 0.4825 and 0.9938; G2 is followed up at seeds 43 and 44 because of that value. No G2 value at seed 43 or 44 exists, and no G2 file exists (item 2(a)).
- Devices. DL-258's phone sitting, its values and its readings (a) to (d) are known: its FP32 path did not bind the thread setting, and its 1-thread INT8 processes changed level. PHONE-LAT 2's probe failed (oneDNN; exits 139, 139 and 139), and PHONE-LAT 2 was not made (DL-324; DL-325). The device of Item A is one Raspberry Pi 4 Model B 8 GB, lent by a classmate, chosen before any number from it existed (MVA-D811-1 sec. 3.3; Ice De Luna's approval of D3, 2026-12-05 19:03 +08:00): native 64-bit Linux, readable temperature, clocks and throttle state, no container; torch 2.1.0's QNNPACK runs the same ARM64 kernels on its Cortex-A72 as on the phone's Cortex-A76, with no runtime feature check (PyTorch v2.1.0 source, MVA-D811-1 sec. 3.3). Its set-up facts, read by PI-SETUP-1 with no model copied or loaded and nothing timed (PI-SETUP-1 installs the runtime and is not a step of Item A), are entered after this text's commit by a decision-log row of their own (the set-up row), before 12:00 +08:00 on 2026-12-23 and before any step of Item A (PLAN-AMEND-PI-3). PLAN-AMEND-PI-1 had set 12:00 +08:00 on 2026-12-11; that time passed with PI-SETUP-1 not run, no set-up fact entered and no number from the device known, and PLAN-AMEND-PI-2 (Ice De Luna's approval, 2026-12-11 18:23 +08:00) replaced it, together with its fallback to the phone, with 12:00 +08:00 on 2026-12-16; PLAN-AMEND-PI-3 (Ice De Luna's approval, 2026-12-13 13:29 +08:00, still with no set-up fact and no number from the device known) replaced that with 12:00 +08:00 on 2026-12-23 and gave Item A its own cut (item 6), both before this text's commit. The set-up row gives PI-SETUP-1's time, its log's sha256 and its values: board and revision, OS release, kernel, Python, the torch wheel's sha256, quantized engines, cpuinfo_max_freq of cpu0 to cpu3, governor, temperature and get_throttled at idle, cooling and power supply fitted. If the set-up row is not on master by 12:00 +08:00 on 2026-12-23, or the Pi's loan ends before Item A's sittings end, Item A is entered "not completed by AM-32's cut" and is not reported; no other device replaces the Pi. No step of Item A exists.
- The paper. MVA draft v1.1 reports G2 at seed 42 (+2.24 pp; Sec. 3.6, Table 3) and latency from the x86 proxy only (Sec. 3.8; Sec. 4).

1. **Why, and what stays.** Written on 2026-12-01 and revised on 2026-12-05, after the TEST results, the defense (2026-11-26)
   and every registered result, for the MVA 2027 paper (deadline 2027-01-14 23:59 JST) only. An outside model's review of
   v1.1 named on-device latency as the paper's largest gap, and MVA-REVIEW-1 accepted it, with Items B and C. Two earlier
   tries did not give a usable FP32 reference: DL-258's phone sitting (AM-24 item 11(m)), whose FP32 files ignored the
   thread setting (about six cores at both settings) and whose 1-thread INT8 runs changed speed during the timed passes;
   and PHONE-LAT 2 (AM-30 item 6), not run because oneDNN failed its probe (three crashes, exit 139). This amendment keeps
   oneDNN off (PHONE-FIX-1), binds the threads by pinning each process to fixed cores, and moves the measurement to a
   board whose temperature, clocks and throttling can be read. It changes no registered run, TEST evaluation, test, result
   or conclusion; DL-258's sitting stays out of the paper (AUD-MVA-1, R1); DL-293's "no group adopted" stands; the thesis
   manuscript does not wait for, and does not report, these items. Nothing here is scored on TEST. Unchanged: AM-24 but as
   the heading says (its item 12 already sends a later result to the MVA track); AM-27 but item 7, and AM-27a but item 7,
   for Item C (AM-27a item 5's records stand); AM-28; AM-29 but the clauses that the heading names; AM-29a; AM-29b; AM-30, whose item 6(a)
   ("no file gets a third" sitting) governs PHONE-LAT 2 alone, which was not made (DL-325); AM-30a; DL-182; DL-258's record; and AM-16 item 7's ARM latency measurement, which stays cut. The descriptive runs
   registered before TEST by AM-16, AM-17 and AM-18 (the 160k controls; A, F and G; R1 and R2 and their students; α 50;
   the calibration lists; the duplicate-free TEST set) were scored in the TEST session of record and may be reported in the
   paper with their TEST values, labelled "registered before TEST; descriptive; seed 42"; AM-24 item 8 does not govern
   them, and this amendment changes nothing about them.

2. **Item A, PI-LAT 1: the latency and peak memory of four files on one Raspberry Pi 4.**
   (a) **Files**, each by its sha256, checked on the device before the probe and again by each process before it loads the
       file: E6 seed 42, INT8 by QAT, QNNPACK (cf14ae0362d07f6a576405320780622f504f1bccd032335c2968c02e37dbb0bb; DL-258); E3
       seed 42, FP32 (4baa5bad682995091b66c67fb2d2ce467b3f139e02cc5a5cc62c243fe00f1a0d, iteration 76,000), built and loaded
       as AM-30 item 6(a) and PHONE-LAT-RECIPE-1 state; E1 seed 42, FP32
       (cf0879f7007dfacbd0d510085ff28a4b47ee845ddb8fd599611d74109e1d6a03; DL-99; DL-258), as the check that the weights do
       not change the time; and G2's seed-42 file (E6 seed 42 with DL-293's group G2 in FP32), which item 3(e) makes, only
       if it passes item 3(e)'s checks. No record holds a G2 file: DL-293 gives a state_dict sha256 for G0 alone, and the
       group code at d4123c1d (src/quant/am29_islands.py) builds each variant in memory and writes none. For G2's seed-42
       file only, AM-29 item 1's bar on latency and efficiency scoring and AM-29 item 11's bar on setting a mixed-precision
       model beside an INT8 model's efficiency give way, for the timing here and the reporting of item 2(g); for every other
       model of AM-29 they stand. No other file is timed. Every file is at seed 42. The files are copied to the device from
       the laptop after this text is in force and before the probe.
   (b) **Device and runtime**: one Raspberry Pi 4 Model B 8 GB (4 x Cortex-A72), as the set-up row (State, Devices) gives it; its
       board and revision from /proc/cpuinfo, OS release and kernel entered with the probe's row; Raspberry Pi OS (64-bit)
       Lite, Bookworm-based, on the group's own microSD card (the lender's card is never written); Python 3.11.x; the
       torch 2.1.0 cp311 manylinux2014_aarch64 wheel, its sha256 equal to PyPI's; torchvision 0.16.0, as in DL-258's runtime, where the student code at 1f15cdf needs it (needed: the worker builds E3 and E1 with it; ITEMA-R1), the cp311 manylinux2014_aarch64 wheel with sha256 9ed5f21e5a56e466667c6f9f6f93dba2a75e29921108bd70043eaf8e9ba0a7cc, equal to PyPI's; numpy below 2.0 at the version of the environment of
       record (1.26.4, DL-87; installed from its cp311 aarch64 wheel with sha256 7ab55401287bfec946ced39700c053796e7cc0e3acbef09993a9ad2adba6ca6e, equal to PyPI's); mkldnn off in every process (PHONE-FIX-1); qnnpack selected
       before each INT8 or mixed-precision load; a heatsink, a fan and the official 5.1 V 3 A supply fitted for every step.
   (c) **Threads, bound by pinning.** Before torch is imported, each process sets OMP_NUM_THREADS and OPENBLAS_NUM_THREADS
       to the thread setting and then its CPU affinity (os.sched_setaffinity(0, the cores)); after the import it calls
       torch.set_num_threads with the setting and torch.set_num_interop_threads(1). The cores are fixed by rule, not by a
       time or a value: the device's cores sorted by cpuinfo_max_freq, highest first, ties to the higher index; the 1-thread
       setting takes the first core of that list, the 4-thread setting the first four. On four equal cores this gives cpu3,
       and cpu0 to cpu3; the 4-thread set is then every core, so there pinning binds nothing and only the thread count of
       item 2(d)(4) can show the setting bound (item 2(g)). The list is computed once, before the probe, entered with each core's identifier and maximum
       frequency in the probe's row, and used unchanged by every process of the probe and of the sittings; if a core's
       cpuinfo_max_freq cannot be read or a listed core is offline, the probe fails. Each process records
       torch.__config__.parallel_info() and the BLAS line of torch.__config__.show(), and reads its affinity back after
       setting it, before the warm-up and after the timed block; a read-back other than the set cores is a failed process.
   (d) **The probe**, registered here and made once before any timing, each part in its own pinned process: (1) a
       synthetic convolution, fixed by the audited kit before the probe runs (item 5(b)), 10 warm-up and 50 timed passes at
       the 1- and 4-thread settings, with the CPU and wall time of the timed block; (2) E3 on (f)'s tensor, 2 warm-up and 5
       timed passes at each setting, with the CPU and wall time of the timed block, as records only: these times are never
       reported, never compared with a sitting and used for nothing but this rule; (3) whether any process crashes or ends
       with an error, or reads back an affinity other than the one set (item 2(c)); (4) in (1) and (2), the number of the
       process's threads whose CPU time (/proc/self/task/*/stat) grew during the timed block by more than 5% of the block's
       CPU time. The rule, fixed before any probe output exists: the probe passes if, in (1) and (2), the CPU/wall of each
       setting is at most 0.5 above its thread setting, (3) holds, and the number of (4) is one at the 1-thread setting (at
       the 4-thread setting it is recorded). If it fails, PI-LAT 1 is not run and is entered "not run: the probe failed
       (AM-32)", and the paper keeps "latency on a target device is not measured". The probe is made again only after a
       decision-log row states a cause outside the probe (a fault of the kit or of the device's setup), never because of a
       number (AM-30 item 6(b)'s rule), and then with the same kit, cores and rule; a change to any of them needs a new
       amendment.
   (e) **The same output as the scored file.** Before any timing, each file's output on three synthetic 1 x 3 x 512 x 512
       tensors (torch.randn from torch.Generator seeds 20261201, 20261202 and 20261203; their sha256s entered in the probe's
       row) is computed on the device and on the laptop, both in torch 2.1.0 with mkldnn off and one thread, and with the
       qnnpack engine selected before an INT8 or mixed-precision load, as the INT8 scorings of record used it (DL-18;
       DL-267); each side prints its engine and the dtype of the model's quantized input. FP32 files pass if the largest
       absolute logit difference is at most 1e-3 and the argmax agrees on at least 99.9% of pixels. INT8 and
       mixed-precision files pass if the argmax agrees on at least 99.9% of the pixels whose top-two margin on the laptop
       exceeds two steps of the output's quantization scale and on at least 99% of all pixels (DL-27's bound for ARM
       outputs against the outputs of record), and at least 99.9% of output values differ by at most one step; the largest
       difference is recorded. The scale is that of the quantized tensor that the model's last DeQuantStub reads, which the
       kit records. A file that fails is not timed and is entered "not timed: output check failed (AM-32)".
   (f) **Recipe**: DL-258's synthetic tensor (1 x 3 x 512 x 512; torch.randn from generator seed 20261110; sha256
       ddce762bd74e394feb095ee7b7f645e98354393c4d0dfa02d822725db7d66b48); in each process 20 warm-up and 100 timed forward
       passes, each pass timed and kept; the CPU and wall time of the timed block; the process's peak resident memory
       (VmHWM) read after the import, after the load and at the end; the number of item 2(d)(4) for the timed block; the pinned cores' scaling_cur_freq, and vcgencmd
       measure_temp, measure_clock arm and get_throttled, read before the warm-up and after the timed block; each file and
       setting in a fresh process; 120 s idle between processes. Order (file and thread setting), written here so that no
       Python version decides it: sitting 1 E1-1, E6-1, E3-4, E1-4, E3-1, G2-1, G2-4, E6-4; sitting 2 E3-4, E6-4, G2-1,
       E1-4, E1-1, E3-1, G2-4, E6-1; sitting 3 E3-4, G2-4, E3-1, E6-4, G2-1, E6-1, E1-1, E1-4 (three shuffles, each of a
       fresh copy of the list E6-1, E6-4, E3-1, E3-4, E1-1, E1-4, G2-1, G2-4, by one random.Random(32), in turn); a file
       that is not timed (items 2(a) and 2(e)) is left out, and the rest keep their order. The device's state at the start
       of every sitting: rebooted, with get_throttled reading 0x0 (if it does not, the sitting does not start; the supply and cable
       are checked, the board is rebooted once more, both readings are entered, and a sitting starts only at 0x0); the performance governor set on every core and read back;
       headless (no desktop session); the systemd timers that start scheduled jobs (apt-daily, apt-daily-upgrade, man-db
       and any other that PI-SETUP-1 lists) stopped and read back as inactive; no other user process running; at least
       5 minutes idle after the reboot before the first process; /proc/loadavg, and each network interface's received
       and sent byte counts, read before and after each process; the kit started over SSH and run detached, and no file copied to or from the device
       during a sitting. A reading that cannot be made is a reported deviation, never a reason to drop or repeat a sitting.
       Three sittings on one day (+08:00), each started at least 30 minutes after the previous one ended, none started
       before 08:00 or after 20:00; a sitting not started by 20:00 is not made and is entered with that reason. A failed
       process (a crash, an error, or an affinity read back other than the one set) stops its sitting; the sitting is made
       once more, whole and identical, only after a decision-log row states a cause outside the recipe (AM-24 item 6(a)),
       never because of a value, and at most once. Never during a laptop transfer (XFER-QUIET-1); no dataset image, ever;
       no accuracy from the device.
   (g) **Readings and reporting** (amends AM-24 item 8 for this result only, and, for these four files only, AM-24 item
       11(m)'s Stop: three sittings under this item, besides DL-258's, and no more; its Models clause, which gains G2's
       seed-42 file; its May-show clause, which gains peak resident memory and gives the board's latency in place of the phone's; and its Method and Slot clauses, whose device is the Raspberry Pi 4 of item 2(b), not the phone, with item 2(f)'s state in place of the phone's). Three readings are made of each process,
       by rules fixed here: (a) bound, if its CPU/wall is at most 0.5 above its thread setting, its affinity read back
       unchanged (item 2(c)), and the number of item 2(d)(4) is one at the 1-thread setting and at most four at the
       4-thread setting; (b) a change of level, if the medians of its timed passes 1 to 50 and 51 to 100 differ by more
       than 10% of the smaller; (c) throttled, if get_throttled read before the warm-up or after the timed block shows any bit
       from 0 to 3 (under-voltage, frequency capped, throttled, soft temperature limit), or the read after the timed block
       shows any bit from 16 to 19; these four bits stay set until the next reboot, so after one such event every later
       process of the sitting reads throttled. For each file and setting, whatever they show: each sitting's median, IQR, p95, CPU/wall, readings and peak
       memory (VmHWM at the end, with its growth from after the import), and the median of the sittings' medians (of two
       sittings, their mean), labelled "registered after TEST (AM-32); exploratory; synthetic input; one Raspberry Pi 4
       Model B (Cortex-A72), torch 2.1.0 on Raspberry Pi OS (64-bit); FP32 with oneDNN off, not the board's fastest FP32
       path (PHONE-FIX-1); peak memory of the process, Python and torch included". Two ratios only, each of the medians of
       the sittings' medians, at a thread setting at which both files are bound, show no change of level and are not
       throttled in every sitting: E3 over E6, and G2's seed-42 file over E6. E1 beside E3 is read descriptively, as the
       check that the weights do not change the time; no rule depends on it. No other ratio is given. Never claimed: any
       accuracy; a ratio between this item and DL-258's sitting or the x86 proxy (DL-257), or for another file, device,
       runtime or setting; a ratio stated as a property of INT8, mixed precision or FP32 in general, or as INT8's speed-up
       over the board's fastest FP32; anything about a smartphone or about deployment; AM-16 item 7's ARM latency
       measurement, which stays cut. DL-258's sitting stays out of the paper (AUD-MVA-1, R1), and PHONE-LAT-READ-1 stands
       for it. If Item A is made, the paper reports it as here, whatever it shows; if it is not made or not completed, the
       paper keeps "latency on a target device is not measured" and gives the reason in one sentence. No sitting is
       repeated because of a number.

3. **Item B, the eight SE gates in FP32 at seeds 43 and 44 (VAL only).**
   (a) **What.** DL-293's group G2 (the eight squeeze-and-excitation gates kept in FP32 within DeQuantStub/QuantStub, the
       modules that DL-274 names; all else INT8, QNNPACK; re-entry on the quantization parameters that each seed's
       checkpoint stores, as AM-29 item 2(b) states for seed 42), converted from E6's selected QAT checkpoints of record:
       seed 43, epoch 13, sha256 33e88a879f7e81f382af6c046b78a70341b439c1ad7977195ef300411f2cb13a (DL-143); seed 44, epoch
       13, sha256 61cb09d58a7b8db961295d8ac718cfb0ce50d8588e7e1184e5f8194d8d581a35 (DL-145). Each is checked by sha256
       before it is loaded; a seed whose checkpoint is not found with that sha256 is entered "not run: checkpoint not kept
       (AM-32)". Comparator: G0 (all INT8) at the same seed, scored in the same session, first and alone, G2 only after it
       passes; G0 must reproduce E6's converted VAL of record exactly, unrounded (seed 43 0.3489743173122406, DL-143; seed
       44 0.319689005613327, DL-145), and its state_dict companion of record by sha256 where the TEST-day manifest records
       one, otherwise by the equality of every tensor and quantization parameter with the converted artifact of record
       (seed 43 0b0a6bada81e4eb29b48514efa5272c400569c035942b0f97145af25e414ac35, DL-143; seed 44
       ee7e22da92dfb4f27fbf4a8b93388beb5aabe857c7ac23195ff68f5a68c2d2ff, DL-145), as AM-29 item 2(c) checks seed 42's. A
       miss stops that seed and is entered with its cause; the seed restarts only after a decision-log row states the cause
       and the reproduction passes; no value made before it passes counts. For G0 and G2 of E6 at seeds 43 and 44, on VAL
       only, AM-29 item 2(e)'s "no other seed is swept" and AM-24 item 5's bar on re-scoring a model of record through a
       group, as AM-29 item 2(g) reads it, give way. AM-24 item 6 applies: one scoring per seed and group, and nothing is
       changed after a VAL value is seen. No group is adopted, and G2 stays not eligible (AM-29 item 2(d)).
   (b) **Kit**: Step 1's kit (am29_step1_20261117_v4.sh, f7f0784b…) at lane/l-am29-fix d4123c1d (DL-281),
       changed only in the seed, the checkpoint, the groups (G0 and G2) and item 3(e)'s rebuild and export at seed 42, and
       audited before use (item 5(b)). The lane script's model table holds E6 at seed 42 only (scripts/am29_islands.py at
       d4123c1d); the entries for E6 seed 43 and seed 44, epoch 13, with (a)'s sha256s, are added by the kit's own wrapper
       at run time and never in the repository, and the export of item 3(e) is the kit's own code; both are named by the
       kit's sha256 and audited with it.
   (c) **Split and setting**: VAL (846 images) only, with Step 1's scoring path in block B's setting (AM-29 item 10: CPU,
       the student image b80b645d…, 8 threads with OMP_NUM_THREADS=8), every score row checked for 8 threads, a clean code
       identity and the image digest; no TEST, ever (AM-24 items 2 and 8).
   (d) **Reading and reporting** (AM-29 item 11's form). Both seeds are reported, whatever they show, beside seed 42's
       DL-293 values: each seed's G0 and G2, unrounded, and G2 minus G0; the three per-seed differences beside their mean,
       and the mean of seeds 43 and 44 also given alone, since G2 is followed up because of its seed-42 value (this
       amendment's State). The mean of three is read against s·√(2/3) = 0.90 pp and the mean of two against s = 1.10 pp
       (AM-29 item 11; DL-99), as context only: no scale licenses a claim of an effect, and a difference between two
       conversions of the same weights holds for those weights only. Wording follows AM-29 item 11: "consistent with" or
       "not supported by"; never "significantly", "outperforms", "confirms", "recovers" or "best"; no generalization to
       TEST or deployment; no share of the INT8 loss is said to be recovered. Beside every G2 value, in the same table or
       sentence, its cost is given: G2 keeps 1,512,280 of the 2,922,192 convolution parameters in FP32 (INT8 shares of
       parameters and of MACs 0.4825 and 0.9938, DL-293; recorded again at seeds 43 and 44 by the same counter); the
       parameter bytes of G2's seed-42 file by the counter of record (theoretical_weight_bytes, beside E6's 3,109,896,
       DL-257) and its file's bytes (beside E6's 3,817,477, DL-257); and, if Item A gives them, that file's latency and peak
       memory. Label: "mixed precision (AM-29 S29-8); exploratory; registered after TEST (AM-29 for seed 42; AM-32 for seeds
       43 and 44); VAL (846 images); seeds 42 to 44; not evaluated on TEST". Such a model is never called INT8, and it is
       never presented as keeping INT8's size.
   (e) **G2's seed-42 file, for Item A.** The kit of (b) rebuilds G2 from E6 seed 42's selected QAT checkpoint of record
       (epoch_ckpts/e15.pt, sha256 74fd438a9e953ce84117a61454b879940b0a6a8f357e7705c22a86ab0ed847a5), after G0 reproduces
       0.33082112669944763 and its state_dict companion (34b0e9077debedf1826a760ee18ad940f7a5f4a8c41817019a93aaa7f280eaa2)
       as AM-29 item 2(c) requires; AM-24 item 5 gives way for this rebuild as AM-29 item 2(g) words it for Step 1. G2 must
       reproduce DL-293's VAL 0.3531908094882965 exactly, unrounded, and its shares 0.4825 and 0.9938. It is then exported
       as TorchScript with the qnnpack engine, by code that the kit names by commit and sha256, and the export's outputs on
       item 2(e)'s three tensors must equal the in-memory model's exactly on the laptop. Its sha256, parameter bytes and
       file bytes are entered in the decision log before it is copied to the device. If any check misses, the file is not
       made, Item A runs without it, and this is entered with its cause.

4. **Item C, the first images of S in the paper.**
   (a) **Source, fixed by rule.** The source is the thesis's figure of record for AM-27 item 3(b): AM-27a's Figure 4.10(a)
       (fig4_10a.png, sha256 310538351b6a316482617fd84b3611e68e05634b800eea41687e043fc898f843; DL-330), which holds the
       first three images of S (DL-182's order: its 10th, 50th and 90th percentile picks), clean only, in the columns input,
       teacher, E1, E3, E6 and ground truth. The choice follows MVA-D811-1's rule, written on 2026-12-01 before AM-27b's run
       could exist: AM-27b's rendering if its TEST run passed by 12:00 +08:00 on 2026-12-03, otherwise AM-27a's. AM-27b's
       run was not made (this amendment's State), so the source is AM-27a's file, whatever it shows. The sha256 of
       AM-27a's figures is on master in its run's decision-log row (DL-330); the files are kept on the laptop. Before any
       tile is cut, a member of the group checks the file's sha256 against DL-330 and, in the run's manifest
       (manifest_figures_am27a.json, 069370b46fd0f526dc2cebd542dfb24672d9e1aba0c4d7ea8ebbe954688a19df, DL-330), that its
       three rows are S's positions 1 to 3 in DL-182's order; if either check misses, there is no Figure 2.
   (b) **The figure, fixed here before it is assembled for the paper.** Only if (c)'s check finds all three images
       allowed, and only if the paper's body, measured once by lane MVA-1's method as the last step before assembly and before
       item 6's cut for Item C, on v1.2's text as it then stands (an item of A or B not yet entered stands in its fallback text of
       item 6), with an empty box of the figure's size (one column wide; three rows of four tiles and the
       legend, at the file's aspect) in Figure 2's place, is at or below 4.00 pages after steps 1 to 4 of the fixed cut order, each applied
       in turn only while the body exceeds 4.00 pages (n-5's
       duplicate clause; the broad-loss clause; Table 3's rows 2 to 5 merged into one row; the controls table as two
       sentences), the paper shows one figure; otherwise it shows no qualitative figure, and nothing is substituted. The
       figure: the three images in the columns input, E3, E6 and ground truth, in that order (AM-27a's reading order). The
       teacher and E1 are not shown, and no row, column or condition is added, dropped or chosen later, whatever the page
       allows; the columns are those of the paper's question (the distilled FP32 student and its INT8 conversion), and the
       group has already viewed every column of these images (this amendment's State). The tiles are cut whole at tile
       boundaries from the file named in (a), with the per-image values that the figure prints, joined without resampling and scaled by one factor by the
       page layout only; the part's legend and the line under it are cut whole and placed below the tiles, unchanged;
       never cropped within a tile, replaced, re-predicted, rendered again or redrawn (DL-182 (5)). No new TEST use:
       nothing is evaluated, predicted or rendered again.
   (c) **Licences, by a rule fixed before any lookup.** After this text is in force and before any assembly, one member of
       the group, Ainsley De Luna, never an AI session, looks up each of the three images by file name in
       PlantSeg v7's Metadata.csv (the dataset of record, DL-80) and enters, for images 1 to 3, the licence field's text as written (any personal name or web address in it replaced by "[removed]")
       and "allowed" or "not allowed"; the row records no file name, URL or creator (AM-27 item 6). Allowed: the image's
       own licence is CC0, a public-domain mark or CC BY (any version), and a source is listed for the credit line. Not
       allowed: anything with NC, ND or SA; "all rights reserved"; unknown, blank or unlisted; a licence field that names no
       licence or more than one; a file name that matches no row or more than one row. The call follows from the field
       as written by this rule alone. The lookup is made once; a later row may only correct a copying error, quoting the
       field. If one image is not allowed, there is no Figure 2 and nothing is substituted. The ground-truth
       column prints PlantSeg's masks (CC BY-NC 4.0, Zenodo v7): the review copy credits them "masks: PlantSeg [ref],
       CC BY-NC 4.0"; after acceptance, a member of the group asks PlantSeg's authors for written permission for the
       camera-ready, and without that permission on record before the copyright form is signed, the camera-ready drops the
       ground-truth column and says why. The credit line (creator if listed, source, licence, "greyscaled, scaled and
       overlaid") is written by the group into the submission and camera-ready files only; every AI session's copy carries
       "[credit line placed by the group]".
   (d) **Who handles it and what the paper says.** AM-27 item 6 applies: the figure is assembled and placed in the paper by
       a member of the group; no AI session opens it, a tile, a mask or the identities of S. Every copy of the paper that an AI session
       receives (a file, a page, a print or a screenshot), and every page measure of item 4(b), carries in Figure 2's
       place an empty box of the figure's size marked "[Figure 2 placed by the group]", as the credit line is handled
       (item 4(c)); an AI audit of the paper reads its caption only, and the caption prints no per-image value, class
       name or file name. The figure and its tiles stay on the laptop and are never committed to a repository or put
       in a bundle. A fault the group finds is described in words that say nothing about what a model predicted
       (AM-27a item 5). AM-27 item 7 and AM-27a item 7 are amended for this use only: the paper shows the figure as
       examples chosen by DL-182's rule and says so, states that each image is shown as it came out and gives the outcome
       of AM-27a's check, and states that no claim rests on the figure.

5. **Records, kits and who sees what.**
   (a) **Records** (AM-24 item 9). Each item's kit, probe, checks, sittings and scorings, Item C's licence row, its page measure
       with each cut step applied, and the figure's sha256 are entered in the decision log by the end of the day after, marked "exploratory (AM-32)", with
       every sha256; each entry names its comparator and the comparator's value; an item not run is entered with its
       reason. The probe's row is entered before the first sitting.
   (b) **Kits and audit** (AM-29 item 15's form; DL-24, as DL-277 and DL-279 amend it). Each item runs from a kit outside
       the repository that names its code by commit and sha256, audited before use, with its sha256 and audit entered in a
       decision-log row before its first step (for Item A, before the probe), and is run by Ice De Luna after the
       orchestrator's GO. The audit of Item A's kit records the probe's synthetic convolution and checks that the kit
       computes items 2(c) to 2(g) as written here. A change after an audit is used only after a diff-only audit of it is
       entered.
   (c) **Who sees what.** AM-27 item 6 and AM-29 item 14 apply to every step: no AI session opens a TEST image, a mask, a
       per-image file, the cache, the identities of S, PlantSeg's Metadata.csv or a figure of AM-27 or AM-27a; no VAL image
       is opened for this amendment; kits print counts, hashes, dataset-level values and PASS or STOP lines only.

6. **Cut.** 12:00 +08:00 on 2026-12-27 for Items B and C (PLAN-AMEND-REVIVE-1; first 2026-12-20), and 12:00 +08:00 on 2026-12-30 for Item A (PLAN-AMEND-PI-3), by the clock, never by a result. An item not finished by then is
   entered "not completed by AM-32's cut" and is not reported; the paper then keeps v1.1's text for it (Item A: "latency on a target device is not measured"; Item B: G2 at seed 42 only, as Table 3 gives it; Item C: no qualitative figure). Order: Item B on the laptop after this text is in force (AM-27a's run and its records are on master, DL-330), item 3(e) first; Item A after item 3(e)'s record (the file made, or entered as not made) and after the set-up row (State, Devices) is on master; Item C after (c)'s licence row.

## AM-32a — For AM-32's Item A only: two dates, the lender's power supply behind a full-load check, and the lender's microSD card with written consent (amends AM-32's State, Devices, on the set-up row's date and on PI-SETUP-1's reading; AM-32 item 2(b) on the card and the supply; AM-32 item 2(g) by one addition to its label; and AM-32 item 6 on Item A's cut; amends no registered run, TEST evaluation, test, result or conclusion; adds no test)

Dated 2026-12-22. Status: DRAFT (Ice De Luna's OK of this text, 2026-12-22 13:35 +08:00, in the words 'AM-32a v2 OK 3653de85. PI-SETUP-1 has not been run, no number was read from the Pi, and the reasons under "Why the dates are missed" are as written.', on the text of sha256 3653de85f04ae01db8183ad8b07fc88964ac0aef35d089501cc92bc224a5717f; his approval of the plan, PLAN-AMEND-PI-4 (ORCH-13), 2026-12-22 12:23 +08:00, in the words "OK AM-32a, but still waiting for the consent of SD card too"; its decision-log row is the row of its commit).
- **Fixed text.** From its commit this text is changed only by a new amendment, which lists the results known when it is written. A dated bracket note only points to a later record or records an outcome.
- **In force** from the time its commit reaches the remote, and only if that is before 12:00 +08:00 on 2026-12-23, before PI-SETUP-1 is run, before the group writes to the lender's card and before any step of Item A. If its commit reaches the remote later, or one of these was done before, it is void and AM-32 stands as committed.
- **A rejection** is entered verbatim in the decision log on the day it arrives. It changes a rule only through a new amendment, which lists the results known when it is written.
- **Written after the results.** This text was written after everything that AM-32's State lists, after Item B's values (DL-337: G2 minus G0 on VAL +2.24, +1.74 and +1.17 pp at seeds 42, 43 and 44) and after Item C's outcome (DL-338: no figure) were known, and before any number from Item A's device was known.

State at amendment (as of the commit; the commit's decision-log row lists every row read after this text was fixed).
- Every decision-log row up to DL-338 at dcf92577ffe4d83c4c4494d42fdda9df0f671009 is known. AM-32 is in force (DL-335; the push returned at 21:58:35 +08:00 on 2026-12-17, DL-336).
- Item A. PI-SETUP-1 has not been run, no file of Item A has been copied to the device, no step of Item A has been made, and the group and the orchestrator know no temperature, clock, throttle state, time or other number read from the device. What is known of it is that its supply has an inline switch (reported by ORCH-12) and what photographs sent by Ice De Luna on 2026-12-22 show: a frosted case with a fan wired to the board's pin header, blue blocks read as heatsinks, and the lender's supply, whose label reads "AC/DC ADAPTOR, MODEL:0530, INPUT:100-240VAC 50/60Hz, OUTPUT:5V 3A, MADE IN CHINA", with no maker's name: it is not the official 5.1 V 3 A supply that AM-32 item 2(b) asks for.
- Why the dates are missed. The board has been with the group since 2026-12-10 and PI-SETUP-1 was not run in that time; that is the group's delay, not a fault of the device. On 2026-12-22 the group had no microSD card of its own, was outside Manila, and found the official supply sold out at the sellers it checked; it also prefers not to buy parts that the lender already has.
- The moves of these dates. The set-up facts were first due at 12:00 +08:00 on 2026-12-11, then 2026-12-16 (PLAN-AMEND-PI-2), then 2026-12-23 (PLAN-AMEND-PI-3); item 1 is the third move, and the first made after AM-32 was committed. Item A's cut was first 12:00 +08:00 on 2026-12-20, then 2026-12-30 (PLAN-AMEND-PI-3); item 1 is the second move.

1. **The dates.** In AM-32's State (Devices), "before 12:00 +08:00 on 2026-12-23" for the set-up row, and the sentence that begins "If the set-up row is not on master by 12:00 +08:00 on 2026-12-23", read 12:00 +08:00 on 2026-12-28. In AM-32 item 6, Item A's cut, 12:00 +08:00 on 2026-12-30, reads 12:00 +08:00 on 2027-01-04. What follows from missing either date is AM-32's and is unchanged: Item A is entered "not completed by AM-32's cut" and is not reported, and no other device replaces the Pi. No later amendment moves either date.

2. **The microSD card.** AM-32 item 2(b)'s "on the group's own microSD card (the lender's card is never written)" reads "on the group's own microSD card, or on the lender's card if the condition of AM-32a item 2 is met". The condition: before the group writes to the card, the lender agrees in writing that everything on it is erased and that it comes back empty.
   (a) The set-up row gives which card is used and, for the lender's, the date and time of the consent and the sha256 of its screenshot, which stays on the laptop; no name, account or contact of the lender is entered.
   (b) The group opens no file of the lender's. If the lender wants something kept, the lender copies it, or the group makes one unread copy of the whole card for the lender, before the card is written.
   (c) Before the lender's card is erased for its return, every log of Item A and one image of the whole card are copied to the laptop and checked by sha256, and both are entered in the decision log. The image is never committed to a repository.
   (d) Without that consent the card is the group's own, as AM-32 has it.

3. **The power supply.** AM-32 item 2(b)'s "the official 5.1 V 3 A supply fitted for every step" reads "the supply that AM-32a item 3 gives fitted for every step"; the heatsink and the fan stand.
   (a) **Which supply.** The official Raspberry Pi 5.1 V 3 A USB-C supply, if the group has one at Item A's first step on the device (the copying of its files, AM-32 item 2(a)); otherwise the lender's supply (this amendment's State), and only if it has passed (b). The supply fitted at that step is the one used for every later step of Item A, any repeat of the probe or of a sitting included, and it is named in the probe's row.
   (b) **The full-load check, PI-SUPPLY-CHECK-1**, of the lender's supply: pi_supply_check_1.sh, sha256 289f4322b7d604e9aeb4f844753d88604c2b1607f6c93be94c5ab062f6731b18, run after PI-SETUP-1 and before Item A's first step on the device, within 30 minutes of a reboot, with the supply, cable, inline switch, case, fan and attached devices that the sittings will have. Five cycles of 60 s idle and 240 s of a synthetic float32 matrix product, one process pinned to each of the four cores; get_throttled, temperature and ARM clock are read at the start, every 10 s and at the end. It loads no model, no image and no file of Item A, and records no speed. It is not a step of Item A.
   (c) **The rule**, fixed before any reading exists. The supply passes only if the script's RESULT line is PASS: the check ran to its end and every reading is 0x0. If any reading shows bit 0 or bit 16 (under-voltage), or the board restarts or loses power before the check's RESULT line, whatever the cause is said to be, the supply fails, is used for no step of Item A and is not checked again. If a reading shows another bit and never bit 0 or 16, the cause is taken to be heat: the cooling is corrected, a decision-log row says how, and the check is made once more, whole. A check that otherwise ends INCOMPLETE is made once more, whole, after a decision-log row states the cause. The check is made at most twice in all, whatever the reasons, and a second result other than PASS fails the supply.
   (d) Every run of the check is entered with its log's sha256 and its result, in the set-up row or in a row of its own, before Item A's first step on the device. Its temperatures and clocks are records of the set-up and are not reported in the paper.
   (e) If the lender's supply fails and the group has no official supply in time, Item A is not completed (item 1).
   (f) A pass changes nothing in AM-32 items 2(f) and 2(g): a sitting still starts only at 0x0, a process that reads throttled is still read as throttled, and no sitting is repeated and no supply is changed because of a number.

4. **PI-SETUP-1** is run unchanged (pi_setup_1_v4.sh, sha256 52e0cd0c7c08e8eff61c3865b6d4d6e0395f7ae95610739108707d6c9ddfd6ae) and its four questions are answered as the facts are. When an answer is not "y" it prints one STOP line, the same for all four questions: "a cooling, power or card answer is not y". That line does not bar the set-up row if, and only if, the log's heatsink and fan lines read y and its official_psu and own_microsd lines each read y or n; the row gives the four answers and the STOP as printed. Any other STOP line is corrected and PI-SETUP-1 is run again, until a run prints no other STOP line, before the set-up row is entered; every run is entered, and the row's values are the last run's. If a get_throttled reading of PI-SETUP-1 shows bit 0 or bit 16 with the lender's supply fitted, that supply fails as item 3(c) says.

5. **Reporting and records.** If the lender's supply is used, AM-32 item 2(g)'s label gains, after "torch 2.1.0 on Raspberry Pi OS (64-bit)", the words ", powered by a third-party 5 V 3 A supply that passed a full-load check (AM-32a)". Item A's kits are finalized to AM-32 as this text amends it; the diff-only audit of AM-32 item 5(b) covers that, and their gate also asks for this text's decision-log row on master. AM-32 item 5(a) applies to this text's checks and records.

6. **What does not change.** Everything else in AM-32: Item A's files, runtime, threads and pinning, probe, output check, recipe, readings, ratios and claims; Items B and C and their records (DL-336 to DL-338); and the rule that a number never causes a repeat, a stop or a change. Nothing here was chosen from a number read from the device, because none was known.

## AM-33 — Extra tests for the MVA 2027 paper: the gates' INT8 weights, a control, and a faster FP32 path on the Raspberry Pi 4 (VAL and synthetic input only; exploratory) (amends, for these tests only, the rules that item 5 names; amends no registered run, TEST evaluation, test, result or conclusion; adds no test to the registered family)

Dated 2026-12-26. Status: in force from the time its commit reaches the remote, and only if that is before the time that item 7 sets; otherwise it is void. Ice De Luna's OK of this text, under the group's delegation: 2026-12-26 21:12 +08:00, in the words "AM-33 v3 OK 45900894", on the text of sha256 4590089464259613cc27f838d5aa079f20619989882b81e085c3af3d5d8a0d25, from which only this paragraph differs; his approval of the set of tests, the same day, in the words "lets start now". Audit of the text and its kits: AUDIT-AM33-1 (26 Dec 2026, report sha256 ebf1dd121eb2605911f80fedc12c96cdb5dcf4e2e095ab8a43bc7d46c4ac5e96): PASS WITH FIXES; its fixes are in this text and in the kits.

Purpose. An independent review (REVIEW-MVA-TESTS-1, 26 Dec 2026) named three weaknesses of the paper: the finding on the squeeze-and-excitation (SE) gates has no control; the INT8 speed-up of DL-344 is measured against an FP32 path that is not the board's fastest; and G2 gives up about half of INT8's saving in size. This amendment adds the tests that answer them, and nothing else.

State when written. Every TEST result, DL-293, DL-337 and DL-344 are known: E6's G2 minus G0 on VAL is +2.24, +1.74 and +1.17 pp at seeds 42 to 44, E7's +0.29 pp and E7-R2's +2.01 pp; on the board E3 over E6 is 3.127 at 1 thread. No VAL value of G2-lite or C1 exists, none of T1 with a group in FP32, and no latency of E3 in XNNPACK, T1, E7 or G2-lite on the board. Known by estimate only: E3 in XNNPACK at 4 threads may be about as fast as E6. XNN-CHECK-1 (26 Dec, no timing, no duration printed or kept; log sha256 e86a7427a3e9f4f06ee8c710c100c6da837eb7656eb0522550f01e3c2ac8baf7) showed that E3's 65 convolutions run in XNNPACK on the board and that its outputs agree with E3's of DL-343 (argmax 1.0, largest difference 2.1e-05). G2-lite and C1 were built off the board on a network with random weights, to see that they can be built; no trained weight and no image was used; the kits of both tests were rehearsed the same way, on stand-in networks and made-up images. There, on an x86 machine with as many threads as cores, the audit found and the orchestrator repeated that idle OpenMP threads slow E3 in XNNPACK (757 against 288 ms, and 726 against 266 ms, without and with the setting of item 3(d)); no such value exists from the board. DL-344 was measured without that setting, so its 4-thread times are not set beside this test's.

1. **Scope.** Exploratory; registered after TEST. No TEST image, mask or value is read, made or re-made. No training. The list of models and versions closes when this text reaches master: nothing is added later, whatever the results show. AM-29 item 1's isolation rules and AM-32 item 5(c) (who sees what) apply.

2. **Test 1: versions of the gates (VAL, 846 images, on the laptop).**
   (a) Models: E6's selected QAT checkpoints of record at seeds 42 (74fd438a…), 43 (33e88a87…) and 44 (61cb09d5…), as AM-32 items 3(a) and 3(e) give them, and T1's (seed 42, epoch 15, 28d35c28c600adff9c294e31414439d230c568d9f64ee561568c15652b6856a6, DL-303).
   (b) Versions. G0 and G2 as AM-29 item 2(b) and DL-274 define them. **G2-lite**: G2, with the weights of each gate's two convolutions replaced by G0's own per-channel INT8 weights, stored as INT8 and dequantized in each forward pass; its arithmetic is FP32 and its bias is G0's. **C1**, the control: the expansion convolution (features.N.block.0.0, with its fused ReLU where it has one) and the projection convolution (features.N.block.3.0) of the same eight blocks in FP32, each between a dequantize and a quantize at that convolution's stored scale and zero point; the gates and all else stay INT8. C1 keeps 1,068,560 of the 2,922,192 convolution parameters in FP32 (G2: 1,512,280) and most of the multiplications (G2: 0.6%); it is chosen by structure, before any value, and no other control is tried.
   (c) What is scored: at each E6 seed G0, G2, G2-lite and C1; for T1 G0, G2 and G2-lite. G0 first and alone; it must equal its record exactly (0.33082112669944763, 0.3489743173122406, 0.319689005613327; T1 0.35930782556533813, DL-303), and E6's G2 must equal its own (0.3531908094882965, 0.36636218428611755, 0.33135247230529785, DL-337); if not, that seed stops. Eight values are new. With DL-293's twelve and DL-337's two, 22 versions with a group in FP32 will have been scored on VAL, and the paper says so.
   (d) Readings, fixed here, on the mean over E6's three seeds and on the scale AM-32 item 3(d) uses (0.90 pp), as context and never as a claim of an effect. G2-lite "keeps G2's difference" if G2-lite minus G0 is positive at every seed and its mean is at least 0.90 pp. The wording that ties the difference to the gates is allowed only if G2 exceeds C1 at every seed and the mean of G2 minus C1 is at least 0.90 pp; if C1's mean equals or exceeds G2's, the paper withdraws that wording; anything between is "not separated". "Not separated" does not allow the wording. If a seed stops, no reading is made and the wording is not used. A pass says only that FP32 weights and arithmetic in the blocks' other 1 × 1 convolutions do not give G2's difference. "Keeps" stands with G2-lite minus G2 beside it. T1's values are reported and decide nothing.
   (e) A paired bootstrap over the 846 images, at each E6 seed: 10,000 resamples, NumPy's default generator from seed 20261226, the same resample for every version, the evaluator's own mIoU rule on the resampled counts; percentile 95% intervals of G2 minus G0, G2-lite minus G0, C1 minus G0 and G2 minus C1. Descriptive, no p-value; it speaks of these images and these weights, not of seeds. The per-image counts stay in the kit's folder, are opened by no AI session and are never printed.
   (f) Files: a TorchScript file (qnnpack) of G2-lite for E6 seed 42, with its bytes and parameter bytes beside E6's and G2's. If it exceeds 4.0 MB (4,000,000 bytes), "keeps INT8's file size" is not said.

3. **Test 2: latency and peak memory on the Raspberry Pi 4 (synthetic input).**
   (a) Files, seed 42: **E3X**, E3 in XNNPACK (the file of XNN-CHECK-1, sha256 3bfe337a4a248ffde3de2436e4650837a1451967ffa9a6550e64e8250e19b157: batch norms folded in eager mode, traced, optimize_for_mobile without its own batch-norm fold, which off the board changed the network's outputs); E3 as in Item A, at 1 thread only; E6; G2 (60d59f52…); G2-lite (item 2(f)); T1 (1c5934b65e9bfcab90a0f15f8382a99b6aed8dc07d75faf287b2cc234adb8f7b); E7 (its artifact of record, calibration list 42, f7e28721612ed2d32700115a10a9f13e12136b1b6adbe40046a4c8bf364e0dc2).
   (b) Before any timing, every file but E3X passes AM-32 item 2(e)'s output check against its own outputs on the laptop (E3, E6 and G2 once more), and E3X passes it against E3's outputs there, under the FP32 bound; a file that fails is not timed and is reported so. E3X alone is probed, as AM-32 items 2(d)(2) to 2(d)(4) probe E3; if it fails, it is not timed and the sittings go on without it.
   (c) The recipe, the board's state, the supply, the card and the rules on a failed process, on repeats and on the day are AM-32 item 2(f)'s and AM-32a's, with the device's state of ITEMA-R20 and DL-342. Three sittings on one day, orders fixed here (X = E3X, L = G2-lite; the digit is the thread count): sitting 1 X-1, E3-1, E7-4, X-4, G2-1, T1-1, L-4, G2-4, L-1, E6-4, E7-1, E6-1, T1-4; sitting 2 E7-4, T1-4, X-1, L-4, G2-1, E6-4, E6-1, X-4, L-1, E3-1, G2-4, T1-1, E7-1; sitting 3 T1-4, E3-1, E7-4, G2-4, E7-1, G2-1, E6-1, X-1, X-4, E6-4, T1-1, L-4, L-1 (three shuffles, each of a fresh copy of the list X-1, X-4, E6-1, E6-4, L-1, L-4, G2-1, G2-4, T1-1, T1-4, E7-1, E7-4, E3-1, by one random.Random(33), in turn). A file not timed is left out and the rest keep their order.
   (d) Readings are AM-32 item 2(g)'s (a) to (c), with one change made before any time of E3X exists: at the 4-thread setting "bound" asks only for CPU/wall at most 0.5 above the setting and for the affinity unchanged; the number of threads above 5% is printed beside each 4-thread value and decides nothing there. Four cores always meet the rest, so such a value is "on all four cores", never "four threads". Every probed or timed process sets OMP_WAIT_POLICY=PASSIVE before torch is imported, so that idle OpenMP threads leave the cores to XNNPACK's. At 1 thread nothing changes. Reason: off the board, E3X kept seven threads busy at 4 threads (PyTorch runs XNNPACK's and OpenMP's threads side by side), and the affinity already limits it to four cores. DL-344's missing 4-thread ratio stays missing.
   (e) Reported whatever they show: every sitting's values as in DL-344, and the ratios, each at 1 and 4 threads and only of this day's medians, E3X, G2, G2-lite, T1 and E7 over E6, and E3 over E3X at 1 thread. Wherever the paper gives DL-344's 3.127, it gives E3X over E6 beside it, and no INT8 speed-up stands in the abstract without E3X's. The comparison is "the faster of the two FP32 paths we ran against our INT8 path, both in torch 2.1.0", never FP32 against INT8 in general. If E3 over E3X at 1 thread is not above 1, E3X is only "a second FP32 path". A ratio needs two complete sittings or more; with fewer, test 2 is "not completed by AM-33's cut". If E3X over E6 at 1 thread is not given, for any reason, 3.127 leaves the abstract and stands only with "against an FP32 path that is not the board's fastest". AM-32 item 2(g)'s "Never claimed" list stands but for the three clauses this item replaces (a ratio for another file; the ratio as INT8's speed-up over the board's fastest FP32, for which the sentence above is the only wording; and "No other ratio is given"), and so does its label, with "AM-33" and with each file's engine.

4. **Wording in the paper.** That tools keep SE gates in floating point by default (NNCF) is cited as known practice, and G2 is not offered as a new idea. G2's differences on E7 and on E7-R2 are given together or not at all. AM-32 item 3(d)'s wording holds for every version here ("consistent with" or "not supported by"; never "recovers"); each value stands with its size and, if timed, its latency. A version with a group in FP32 arithmetic is "mixed precision", G2-lite included, and never "INT8".

5. **What gives way.** For this amendment only: AM-32 item 2(g)'s "three sittings … and no more", the three clauses that item 3(e) replaces and, at 4 threads, its reading (a)'s count of threads; AM-32 item 2(a)'s "No other file is timed"; AM-29's rules that no latency is measured for its runs (T1); and AM-29 items 2(e) and 2(g) on sweeping further seeds and re-scoring models of record. Also: AM-32 item 2(g)'s "Two ratios only" (its condition stands for every ratio); AM-32 item 3(d)'s "never presented as keeping INT8's size", for G2-lite under item 2(f); AM-32 item 3(a)'s one scoring per seed and group, for item 2(c); AM-29 items 1 and 11's bars on latency, size and efficiency, for T1, G2 and G2-lite; AM-29 items 2(b) and 2(e) on the groups, for G2-lite and C1; AM-24 item 5, as AM-29 item 2(g) reads it; and, for test 2, the clauses of AM-24 items 8 and 11(m) that AM-32's heading names.

6. **Records, kits, audit.** AM-32 items 5(a) and 5(b) apply. One audit covers this text and its kits before use. Each step is run by Ice De Luna after the orchestrator's GO.

7. **Cut.** This text is on master by 23:59 +08:00 on 2026-12-28, or nothing here is run. From its commit it changes only by a new amendment, which lists the results known then. Values first made here are labelled with AM-33. Tests 1 and 2 end by 23:59 +08:00 on 2026-12-31, by the clock and never by a result; what is not finished by then is entered "not completed by AM-33's cut" and is not reported. If time is short T1 is left out first, of test 2 and then of test 1, by a decision-log row before any value of it exists; E6 at three seeds in test 1 and E3X and E6 in test 2 are never left out alone.

## Status of PREREGISTRATION §10 items after these amendments

| Item | Status |
|---|---|
| U1 | mechanism completed by AM-2; the value is still selected by the sweep |
| U2 | AM-3 |
| U3 | withdrawn by AM-7 (AM-7a pre-commits the fallback value) |
| U4 | unchanged (AM-4 fixes only its future scoring) [Superseded by AM-4a item 3: the pilot is two full E5 seed-42 runs, clipped at 1.0 and 5.0, scored on converted-model VAL mIoU.] [AM-21 item 3, 2026-10-07: a pilot run that becomes non-finite (state, logged loss or pre-clip gradient norm) is rejected; the registered rule's "numerically unstable" is not applied.] |
| U5 | AM-1 |
| U6 | unchanged |
| U7 | unchanged (D22 deferred) |
| U8 | stale; hardware is logged at run time |
| U9 | superseded by M4 (B61) |
