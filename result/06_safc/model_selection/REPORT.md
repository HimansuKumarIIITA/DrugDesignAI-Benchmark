# SAFC transfer-head benchmark

## Decision

Promote **ExtraTrees** to the candidate primary transfer head. Keep the DNN as
a fallback until the ExtraTrees ensemble has passed a labeled external test.

ExtraTrees improved every principal out-of-fold metric and beat the DNN in all
five scaffold folds. The paired ligand-bootstrap confidence intervals exclude
zero for ROC-AUC, PR-AUC, and balanced accuracy.

## Protocol

- Dataset: 2,570 ligands (2,272 active, 298 inactive)
- Inputs: all 128 mean-aggregated SAFC features
- Evaluation: 5-fold scaffold cross-validation, seed 42
- Imbalance handling: 15 repeated positive-undersampling fits per fold
- Sampling target: 1 positive to 1 negative
- Fold score: arithmetic mean across repeat models
- DNN: focal loss, gamma 2.0, 100 epochs
- Tree ensembles: 500 trees per repeat

## OOF results

| Model | ROC-AUC | PR-AUC | Balanced accuracy | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| ExtraTrees | 0.9563 | 0.9937 | 0.8734 | 0.8758 | 0.9230 |
| RBF-SVM | 0.9510 | 0.9932 | 0.8622 | 0.8591 | 0.9187 |
| HistGradientBoosting | 0.9509 | 0.9929 | 0.8611 | 0.8490 | 0.9226 |
| Logistic regression | 0.9269 | 0.9889 | 0.8454 | 0.8255 | 0.9166 |
| Random forest | 0.9254 | 0.9892 | 0.8293 | 0.8188 | 0.9013 |
| Regularized random forest | 0.9231 | 0.9887 | 0.8311 | 0.8356 | 0.8945 |
| DNN | 0.8974 | 0.9851 | 0.8130 | 0.7752 | 0.9050 |

## ExtraTrees versus DNN

| Metric | OOF delta | Paired bootstrap 95% CI |
|---|---:|---:|
| ROC-AUC | +0.0586 | [+0.0479, +0.0704] |
| PR-AUC | +0.0087 | [+0.0066, +0.0108] |
| Balanced accuracy | +0.0605 | [+0.0408, +0.0806] |

ExtraTrees ROC-AUC exceeded the DNN in every fold: 0.9704 vs 0.9198, 0.9166
vs 0.8545, 0.9829 vs 0.9207, 0.9112 vs 0.8698, and 0.9801 vs 0.9347.

## Qualification

Only the internal labeled dataset is retained in this archive. Scaffold CV is
more stringent than a random split, but it is not a substitute for a truly
external labeled test set. The ExtraTrees ensemble should therefore become the
candidate primary model now; irreversible retirement of the DNN should wait
for external validation and inference calibration checks.

The top-1% and top-5% enrichment factors saturate for every model because the
dataset is 88.4% active. Those metrics are not discriminating here and were not
used for model selection.
