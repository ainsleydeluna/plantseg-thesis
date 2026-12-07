# plantseg-thesis

Knowledge distillation and INT8 quantization for plant lesion segmentation on PlantSeg.

Undergraduate thesis, BS Computer Science, University of Santo Tomas (2026–2027)
Patrick Joseph C. Agalabia, Ainsley P. De Luna, John Vincent A. Del Mundo, Zachary Martin D. Reyes
Adviser: Asst. Prof. Cherry Rose R. Estabillo

## About

Small segmentation models that fit on low-cost devices tend to struggle with plant lesions, so this project measures what each compression step adds or costs on PlantSeg (7,774 field images, 115 diseases). A SegNeXt-B teacher (27.6M parameters) is distilled into a MobileNetV3-Large + LR-ASPP student (2.93M parameters). Seven configurations, E1 to E7, separate the effects of logit knowledge distillation, channel-wise distillation (CWD), and INT8 post-training quantization (PTQ) and quantization-aware training (QAT).

## Results

Clean TEST split, 1,561 images, seed 42, all-class mIoU.

| Model | Recipe | Precision | mIoU | Parameter storage |
|---|---|---|---|---|
| Teacher | SegNeXt-B | FP32 | 39.92% | 105.36 MB |
| E1 | Student, no KD | FP32 | 37.48% | 11.19 MB |
| E2 | E1 + logit KD | FP32 | 39.06% | 11.19 MB |
| E3 | E2 + CWD | FP32 | 40.65% | 11.19 MB |
| E4 | PTQ of E1 | INT8 | 34.46% | 2.97 MB |
| E5 | QAT of E1 | INT8 | 35.42% | 2.97 MB |
| E6 | QAT of E3 | INT8 | 35.48% | 2.97 MB |
| E7 | PTQ of E3 | INT8 | 36.37% | 2.97 MB |

Seeds 43 and 44 were also trained. Their results are descriptive only and are not part of the tests. Statistics come from [`reports/tday_results/stats_report/report.json`](reports/tday_results/stats_report/report.json), and sizes from [`reports/derived/efficiency_table.json`](reports/derived/efficiency_table.json).

### Statistical tests

We ran eight pre-registered comparisons at seed 42 (one-tailed Wilcoxon signed-rank tests on per-image mIoU, Holm-corrected). Two were significant. Adding CWD to logit KD (E2 vs E3) was significant (Holm p = 0.013) and was the only one large enough to count as a meaningful effect under our pre-registered rule. QAT vs PTQ on the distilled student (E7 vs E6) was also significant (Holm p = 0.002), but the effect was below our threshold and pointed the other way at the dataset level. Logit KD alone (E1 vs E2) was not significant (raw p = 0.677). The full table is in the thesis and in the statistics report.

### INT8

E6 did not pass the pre-registered non-inferiority check against E3 (margin 2.0 pp). It scored 5.17 pp lower, and the lower bound of the one-sided 95% BCa interval was −7.14 pp. Parameter storage went from 11.19 MB to 2.97 MB. The parameter count (2,933,688) and compute (2.04 GMACs) stay the same.

### Context: the published PlantSeg benchmark

The PlantSeg paper (Wei et al., 2026) reports 10.22% mIoU for a MobileNetV3 baseline. Scored the same way, our undistilled student E1 reached 36.39%. This gap is not from distillation, since E1 uses no teacher. The training set-ups differ (pretrained backbone, learning rate, loss, schedule), and the paper does not give its MobileNetV3 configuration, so the two numbers are context, not a like-for-like comparison.

## Repository layout

```
src/models/     student network
src/data/       PlantSeg loading and preprocessing
src/training/   E1 and distillation training
src/distill/    distillation helpers
src/quant/      PTQ, QAT, INT8 conversion
src/eval/       evaluation and efficiency profiling
src/stats/      statistical tests
src/tman/       TEST-day manifest
scripts/        entry points
configs/        locked configurations
reports/        run records and result files
docs/           pre-registration, amendments, decision log
```

## Reproducing E1 (seed 42)

The PlantSeg dataset is obtained separately. The environment is in `requirements-e1.txt`; the full stack is in `requirements.lock` and the `Dockerfile`.

```bash
export PLANTSEG_DATA_ROOT=/path/to/plantseg
python scripts/preflight_e1.py
python src/training/train_e1.py --real-run --confirm-real-run \
  --init imagenet --ckpt-dir /path/to/e1_ckpts --seed 42 --log-every 50
python scripts/evaluate_model.py --stage E1 --precision fp32 --split val \
  --checkpoint /path/to/e1_ckpts/<best checkpoint>.pt --out-dir /path/to/eval_e1
```

See [`reports/e1_launch_runbook_v2.md`](reports/e1_launch_runbook_v2.md) for the full steps.

## Pre-registration and records

- [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md): the original plan, frozen 5 Sep 2026
- [`docs/PREREGISTRATION_AMENDMENTS.md`](docs/PREREGISTRATION_AMENDMENTS.md): dated changes to it
- [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md): decisions, runs and results
- [`docs/STATISTICAL_ANALYSIS_CONTRACT.md`](docs/STATISTICAL_ANALYSIS_CONTRACT.md): the planned tests

## Limitations

- The tests use one seed (42).
- The teacher was trained on a shortened schedule (40,000 iterations, checkpoint at 24,000), and its accuracy is close to the students'.
- On the x86 CPU used for measurement, the INT8 models were slower than FP32: a median of 542.8–551.8 ms per image, against 158.5–176.8 ms.
