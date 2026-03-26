# SLA Breach Modeling Report

## Dataset
- Source rows (events): 141,712
- Incident-level rows used for modeling: 24,918
- Incident-level SLA breach rate: 0.3658

### Breach rate by priority
- 2 - High: 0.9711
- 1 - Critical: 0.8054
- 3 - Moderate: 0.3613
- 4 - Low: 0.1471

## Model comparison (holdout test)

| model                      |   accuracy |   balanced_accuracy |   precision |   recall |       f1 |   roc_auc |   pr_auc |   tn |   fp |   fn |   tp |
|:---------------------------|-----------:|--------------------:|------------:|---------:|---------:|----------:|---------:|-----:|-----:|-----:|-----:|
| RandomForestTuned          |   0.770064 |            0.76962  |    0.659444 | 0.767965 | 0.709579 |  0.856534 | 0.781548 | 2438 |  723 |  423 | 1400 |
| XGBoostTuned               |   0.765249 |            0.767681 |    0.649839 | 0.776742 | 0.707646 |  0.857766 | 0.782598 | 2398 |  763 |  407 | 1416 |
| LogisticRegressionBalanced |   0.730136 |            0.726533 |    0.61263  | 0.71311  | 0.659062 |  0.815605 | 0.717732 | 2339 |  822 |  523 | 1300 |
| DummyMostFrequent          |   0.63423  |            0.5      |    0        | 0        | 0        |  0.5      | 0.36577  | 3161 |    0 | 1823 |    0 |

## Best model summary
- Best model: RandomForestTuned
- CV F1 mean: 0.7134
- CV F1 std: 0.0036
- Bootstrap F1 95% CI: 0.6928 to 0.7252
- Bootstrap ROC-AUC 95% CI: 0.8463 to 0.8664

## Statistical tests
- McNemar (best model vs logistic baseline) p-value: 3.669e-13
- Chi-square (priority vs breach) p-value: 4.128e-173
- Cramer's V (priority vs breach): 0.1792
