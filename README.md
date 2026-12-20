# Project 05 — Predict Failure Before the Engine Dies

**NASA C-MAPSS Turbofan FD001 · Remaining Useful Life (RUL) · Random Forest (scikit-learn)**
Hafiz Muhammad Hamza Khalid (FA-2023-BSCS-283) · 19 December 2026

> 100 jet engines run until they break. 100 more stop early. Guess how many cycles each one has left.
> Predictive maintenance is where ML saves real money: fix the engine *before* it fails, not after.

## Result (real run, 100 unseen test engines)

| Metric | This model | Naive baseline |
|---|---|---|
| **RMSE** | **18.3 cycles** | 43.1 cycles |
| MAE | 13.2 cycles | — |
| Within ±20 cycles | **75%** (75/100 engines) | — |

Naive baseline = always guess the training average RUL (86.8 cycles). The model cuts the typical error by more than half.

## What the project is

Each engine is watched by 21 sensors every cycle (one take-off/landing cycle). In training we have
100 engines run **to failure**, so we know the exact death cycle. In testing we have 100 *different*
engines stopped **before** failure. From only the **newest sensor reading** of each test engine, the model
predicts its **Remaining Useful Life** — how many cycles are left.

- Train: 20,631 cycles, 100 engines, life 128–362 cycles (mean 206.3)
- Test: 13,096 cycles, 100 engines, true RUL 7–145 cycles (mean 75.5)
- FD001 = one operating condition (sea level), one fault mode (high-pressure compressor degradation)

## How it works

1. **Target (RUL):** `RUL = max_cycle − current_cycle`, clipped at 125. Early in life sensors are flat and
   healthy, so "125 or more = still healthy" stops the model chasing noise. Standard C-MAPSS practice.
2. **Sensors:** 6 of 21 sensors never change in FD001 (s1, s5, s10, s16, s18, s19) and are dropped
   (`std > 1e-3`). 15 pass; s6 has only 2 unique values and ~0 importance, leaving **14 useful sensors**.
3. **Model:** `RandomForestRegressor(300, min_samples_leaf=5, random_state=0)` trained on every train cycle.
4. **Prediction:** one prediction per test engine, from its **last (newest) reading only**.
5. **Score:** `RMSE = sqrt(mean((predicted − true)²))` in cycles. Lower is better; big misses count extra.

The signal: sensor 4 (temperature) sits near 1400 for most of life, then climbs in roughly the last
100 cycles. Sensor 11 is the single most useful sensor (~61% of model importance), then s9 and s4.

## How it is made

```bash
python turbofan.py          # 10-line core + honest checks, prints RMSE / MAE / % within ±20
python build_project.py     # regenerates metrics.json, predictions.csv and all figures
# Notebook: Predict_Failure_RUL.ipynb  (run all cells)
```

Core code (from the poster):

```python
tr["RUL"] = (tr.groupby("unit").cycle.transform("max") - tr.cycle).clip(upper=125)
S = [c for c in cols[5:] if tr[c].std() > 1e-3]          # useful sensors
rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=0)
rf.fit(tr[S], tr.RUL)
pred = rf.predict(te.groupby("unit").last()[S])          # newest reading
print("RMSE", np.sqrt(np.mean((pred - true) ** 2)))
```

## Files

- `turbofan.py` — runnable model (core + checks), writes `predictions.csv`
- `Predict_Failure_RUL.ipynb` — full notebook: data → drift plot → RUL → model → plots → failures
- `build_project.py` — regenerates every figure and metric from the raw data
- `figures/sensor_drift.png` — sensor 4 drifting before failure (100 engines + median)
- `figures/prediction_vs_truth.png` — prediction vs truth with ±20 band (100 unseen engines)
- `figures/feature_importance.png` — which sensors matter (s11 dominates, s6 ≈ 0)
- `figures/residuals.png` — error distribution
- `predictions.csv` — per-engine true RUL, predicted RUL and error (100 rows)
- `metrics.json` — machine-readable results
- `Project_05_Predict_Failure_Report.pdf` — written report with all figures and viva notes
- `data/` — `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`

## Honest limits

- One newest reading cannot see the *trend*. The worst misses (e.g. engine 79: true 63, predicted 116) are
  engines that still look healthy close to failure. A window of recent cycles (rolling mean/slope) or a
  sequence model (LSTM / 1D-CNN) is the natural next step.
- The 125 clip means healthy engines (true RUL > 110) are systematically under-predicted — by design.
- RMSE treats early and late errors equally. For real maintenance, late predictions (predicting more life
  than is true) are more dangerous; NASA's asymmetric PHM score punishes those harder.

## Data source

NASA Prognostics Center of Excellence, C-MAPSS Turbofan Engine Degradation Simulation Data Set, FD001.
Saxena, Goebel, Simon & Eklund (2008), *Damage Propagation Modeling for Aircraft Engine Run-to-Failure
Simulation*, PHM08. Files downloaded from the GitHub mirror `NicolasDeHorta/CMAPSSData`
(NASA PCoE distribution). U.S. government work — cite NASA Ames PCoE.

## v2 — All ML methods (19 Dec 2026)

Same engines, same test protocol, every standard method. Full tables in
`regression_comparison.csv`, `classification_comparison.csv`, `multiclass_comparison.csv`, `metrics_all.json`.

### Regression (predict RUL in cycles) — 14 methods
Best: **Bagging RMSE 17.98** (MAE 12.84, 76% within ±20), tied at 17.98 with Extra Trees and MLP.
Random Forest 18.26, Stacking 18.49, Gradient Boosting 18.72, KNN 18.79, SVR 19.49,
Decision Tree 21.01, Linear/Ridge/Lasso/ElasticNet ≈21.9, AdaBoost 22.72 (worst — outlier-sensitive).
Naive baseline 43.07.

### Classification (fail within 30 cycles? 25/100 test engines) — 12 methods
Best by F1: **Naive Bayes F1 0.885** (Accuracy 0.94, Precision 0.852, Recall 0.92, ROC-AUC 0.988),
then SVM 0.868, Logistic Regression 0.846, Random Forest 0.826 (AUC 0.984, Recall 0.76 at 0.5 threshold),
Extra Trees/Bagging 0.818, Decision Tree 0.808, MLP 0.800, KNN/AdaBoost/Stacking 0.773, Gradient Boosting 0.744.
Rank by Recall/F1/AUC, not accuracy — missing a failing engine costs more than a false alarm.

### Three health states (Critical ≤20 / Warning 21–50 / Healthy >50; test 16/17/67)
MLP best (Accuracy 0.89, macro-F1 0.833), Random Forest 0.824, SVM 0.823, Logistic Regression 0.818, Gradient Boosting 0.799.

### Unsupervised
PCA: PC1 64.3% + PC2 15.0% = 79.2% of variance. K-Means (k=3, no labels): clusters with mean true RUL
154.6 / 104.6 / 21.5 cycles, silhouette 0.266 — a near-failure group found without labels.

### v2 files
- `build_all_methods.py` — runs every method, writes all CSVs/figures/metrics
- `Predict_Failure_All_ML_Methods.ipynb` — v2 notebook (all methods, executed)
- `Project_05_Predict_Failure_All_Methods_Report.pdf` — v2 report (10 pages)
- Figures: `regression_comparison.png`, `classification_comparison.png`, `roc_curves.png`,
  `confusion_matrix.png`, `best_regressor.png`, `pca_rul.png`
