# Reducing-Human-Error-and-Enhancing-SLA-Compliance-in-SaaS-with-Automated-Support-Workflows


## dataset used

- **UCI Incident Management Process Enriched Event Log** (Dataset ID 498)
- Source: `https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log`
- Scale: **141,712 event records** across **24,918 incidents**
- Key outcome field: `made_sla` (incident exceeded target SLA or not)

## Project structure

- `scripts/run_incident_modeling.py`  
  End-to-end training and evaluation pipeline.
- `docs/architecture.md`  
  Predictive automation architecture and deployment flow.
- `docs/chapter3_methodology_revised.md`  
  Revised Methodology chapter text.
- `docs/chapter4_results_discussion_revised.md`  
  Revised Results & Discussion chapter text.
- `docs/chapter5_conclusion_recommendations_revised.md`  
  Revised Conclusion & Recommendations chapter text.
- `outputs/metrics/`  
  Generated metrics, statistical tests, and summary reports.
- `outputs/figures/`  
  ROC curve and feature-importance visuals.

## Reproducibility

1. Install dependencies:

   ```bash
   python3 -m pip install --user --break-system-packages -r requirements.txt
   ```

2. Run the pipeline:

   ```bash
   python3 scripts/run_incident_modeling.py
   ```

3. Review outputs:
   - `outputs/metrics/modeling_report.md`
   - `outputs/metrics/model_comparison.csv`
   - `outputs/metrics/significance_tests.json`
   - `outputs/figures/roc_curves.png`

## Methodology improvements implemented

- Stratified train/test split
- Cross-validation (5-fold on best model)
- Class-imbalance handling (`class_weight` and `scale_pos_weight`)
- Expanded metrics (F1, ROC-AUC, PR-AUC, balanced accuracy, confusion matrix)
- Hyperparameter tuning (`RandomizedSearchCV`)
- Statistical significance tests (McNemar, chi-square + Cramer's V)
- Explainability (permutation importance + tree feature importances)
