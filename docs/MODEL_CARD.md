# Model card: XGBoost 1.3.0 (served model)

Trained 2026-12-30. This is the model in `backend/models/` that the GUI and CLI use.
Numbers below come from `model_artifacts/XGBoost_1.3.0/XGBoost_1.3.0_model_card_metrics.json`,
produced by the script described under "Reproduce".

## Summary

| | |
|---|---|
| Task | Sleep-state scoring of rat EEG/EMG, one label per 10 s epoch: Wake, Non REM, REM |
| Algorithm | XGBoost classifier (`tree_method=hist`), 9 features |
| Normalization | `robust_mad`: per recording, (value − median) / MAD for every feature. No baseline epoch, no user input |
| Feature code version | 1.0.0 (`sleep_features/config.py`) |
| Training data | 9 animals, one 24 h baseline day each, 73,256 human-scored epochs |
| Predictions served | Unfiltered. The rule-based transition filter is a GUI toggle only |
| Companion files | `XGBoost_1.3.0_ood.pkl` (Mahalanobis out-of-distribution detector, used for the recording-level reliability warning) |

## Intended use and limits

For 24 h baseline recordings from the lab's rig at 1000 Hz, stereo WAV with EEG on
channel 1 and EMG on channel 2. Every scored file should be reviewed in the GUI;
REM is the state the model most often misses. Recordings that trigger a reliability
warning (noisy signal, weak EMG contrast, or far from the training distribution)
need closer review. The model has not been evaluated on drug or sleep-deprivation
days, other species, other electrode placements, or other sampling rates.

## Training data

Feature store `feature_store/features_2026-12-30_11-03-34.csv` (not in git; rebuild
with the command under "Reproduce"). Labels are the human-corrected score files in
`training_data/Filtered Scores 2/`. ZZ01 is excluded via `labels.json` (weak-theta
electrode). 3,795 epochs labelled `Unscored` were dropped before training.

| Animal | Day | Scored epochs |
|---|---|---|
| ZZ05 | BL | 8,067 |
| ZZ16 | BLSel24hr | 7,963 |
| ZZ18 | BLSel24hr | 8,231 |
| ZZ19 | BLSel24hr | 7,735 |
| ZZ25 | BLSel | 8,356 |
| ZZ27 | BLSel | 7,910 |
| ZZ29 | BLSel | 8,505 |
| ZZ30 | BLSel | 8,148 |
| ZZ32 | BLSel | 8,341 |

Label distribution: Wake 38,918 (53%), Non REM 28,334 (39%), REM 6,004 (8%).

## Features and hyperparameters

Features (importance from the final model): `EMG_std` 0.37, `EMG_ptp` 0.23,
`EEG_quantile_80` 0.10, `theta_over_delta` 0.10, `theta_rel` 0.07, `EEG_ss` 0.05,
`EEG_ptp` 0.04, `EMG_events` 0.02, `delta_rel` 0.02. Definitions in
`docs/MODEL.md` and `sleep_features/features.py`.

Hyperparameters, chosen by randomized search (50 draws, 5-fold grouped time-series
CV on the training portion, weighted F1): `n_estimators` 200, `max_depth` 5,
`learning_rate` 0.1, `subsample` 0.8, `colsample_bytree` 0.8, `gamma` 0.2,
`reg_alpha` 0.1, `reg_lambda` 0. The final model is refit on all 73,256 epochs
with these settings.

## Evaluation

Two evaluations, both on unfiltered predictions (what the app shows by default).

**Leave-one-animal-out (LOO)** is the honest estimate for a new animal: train on 8
animals with the hyperparameters above, score the 9th, repeat, pool all 73,256
predictions.

**Held-out time split** is what `train.py` prints: the last 25% of each animal's
day (18,317 epochs) scored by a model trained on the first 75%. It is optimistic
because the model has seen the same animal, and the last quarter of a day is
Wake-heavy (74% Wake), so REM support is small (643 epochs).

### Overall

| Metric | LOO (9 animals, pooled) | Held-out time split |
|---|---|---|
| Accuracy | 0.887 | 0.939 |
| Balanced accuracy | 0.845 | 0.843 |
| Cohen's kappa | 0.798 | 0.848 |
| F1 (weighted) | 0.887 | 0.939 |
| F1 (macro) | 0.857 | 0.864 |
| Accuracy at state transitions | not computed | 0.785 |

### Per class

| Class | LOO precision | LOO recall | LOO F1 | Held-out precision | Held-out recall | Held-out F1 |
|---|---|---|---|---|---|---|
| Wake | 0.915 | 0.910 | 0.912 | 0.971 | 0.960 | 0.965 |
| Non REM | 0.859 | 0.888 | 0.873 | 0.852 | 0.916 | 0.883 |
| REM | 0.840 | 0.737 | 0.785 | 0.859 | 0.655 | 0.743 |

### LOO confusion matrix (rows = human label, columns = model)

| | Wake | Non REM | REM |
|---|---|---|---|
| **Wake** | 35,399 | 3,227 | 292 |
| **Non REM** | 2,630 | 25,152 | 552 |
| **REM** | 660 | 917 | 4,427 |

### Per animal (LOO)

| Animal | Accuracy | Kappa | REM precision | REM recall | Non REM precision | Non REM recall | Wake precision | Wake recall |
|---|---|---|---|---|---|---|---|---|
| ZZ05 | 0.801 | 0.655 | 0.87 | 0.63 | 0.85 | 0.74 | 0.75 | 0.90 |
| ZZ16 | 0.889 | 0.799 | 0.89 | 0.77 | 0.83 | 0.91 | 0.93 | 0.89 |
| ZZ18 | 0.876 | 0.774 | 0.82 | 0.76 | 0.78 | 0.93 | 0.96 | 0.86 |
| ZZ19 | 0.817 | 0.683 | 0.59 | 0.86 | 0.73 | 0.88 | 0.96 | 0.77 |
| ZZ25 | 0.957 | 0.923 | 0.86 | 0.92 | 0.94 | 0.95 | 0.98 | 0.97 |
| ZZ27 | 0.852 | 0.730 | 0.79 | 0.48 | 0.92 | 0.78 | 0.82 | 0.97 |
| ZZ29 | 0.918 | 0.855 | 0.97 | 0.72 | 0.91 | 0.90 | 0.92 | 0.97 |
| ZZ30 | 0.927 | 0.869 | 0.92 | 0.81 | 0.86 | 0.97 | 0.98 | 0.91 |
| ZZ32 | 0.937 | 0.887 | 0.97 | 0.77 | 0.92 | 0.94 | 0.95 | 0.96 |

Reading this: the model is excellent on animals with clean EMG atonia (ZZ25, ZZ30,
ZZ32) and weakest on ZZ05 and ZZ27, both of which have unusual EMG contrast and
trigger the "weak EMG contrast" reliability warning in the app. ZZ27's labels were
also flagged for re-review (`docs/MODEL.md`, backlog). ZZ19 over-calls REM
(precision 0.59) rather than missing it.

### Comparison with the previous served model

XGBoost 1.2.4 (January 2025) reported kappa 0.84 and REM recall 0.76, but on a
within-animal time split over 5 animals with baseline-epoch normalization and the
rule filter applied, so the numbers are not comparable. On the matching held-out
split, 1.3.0 gives kappa 0.85. What 1.3.0 changes in practice: no baseline epoch
to pick, 9 animals instead of 5, the training pipeline is reproducible from this
repo, and the reliability warnings have a detector fit on the same features.

## Reliability warnings

Scoring any file also produces a recording-level report (`sleep_features/reliability.py`):

- Signal QC failures > 1% of epochs (those epochs are returned as `Unscored`).
- EMG dynamic range (5th / 50th percentile of per-epoch EMG std) > 0.6.
- Epochs beyond the 99.9th percentile Mahalanobis distance of the training
  features > 10% (`XGBoost_1.3.0_ood.pkl`).

On the training animals the OOD rate is below 1% (ZZ25: 0.9%). The bundled
`sample_data/sample_signal.wav` trips both the EMG and OOD warnings: its EMG channel
has almost no dynamic range (p05/p50 = 0.97), so it is a useful demo of the warning
banner but not a representative recording.

## Reproduce

From the repo root with the venv active and `training_data/` in place:

```bash
python -m sleep_features build --input "training_data/Filtered Scores 2" --out feature_store --normalization robust_mad --feature-set v1
# edit model/model_config.json: feature_store_table -> the new CSV, bump model_version
python -m model.train --config model/model_config.json
python -m model.evaluate --model model_artifacts/XGBoost_1.3.0/XGBoost_1.3.0.pkl --no-filter
```

The LOO numbers come from refitting with the saved `best_params` on each
leave-one-animal-out fold; `docs/guides/EVALUATE_MODEL.md` shows how. Promote a
model by copying its `.pkl` and `_ood.pkl` into `backend/models/`
(`docs/guides/RETRAIN_MODEL.md`).
