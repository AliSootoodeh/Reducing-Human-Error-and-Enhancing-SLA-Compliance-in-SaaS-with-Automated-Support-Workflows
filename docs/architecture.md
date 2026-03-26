## Technical Architecture for Predictive SLA Automation

```text
                 +-----------------------------+
                 |   UCI Incident Event Log    |
                 |   (CSV, 141,712 events)     |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | Data Ingestion & Validation |
                 | - schema check              |
                 | - type casting              |
                 | - null handling             |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | Incident-level Feature View |
                 | - aggregate by incident id  |
                 | - derive time features      |
                 | - label: breached_sla       |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | Modeling Pipeline           |
                 | - preprocess (impute/OHE)   |
                 | - class-imbalance handling  |
                 | - CV + tuning (RF, XGB)     |
                 +------+----------------------+
                        |
                        v
          +-----------------------------+     +--------------------------+
          | Evaluation                  |     | Explainability           |
          | - Accuracy/F1/ROC-AUC/PR-AUC|    | - permutation importance |
          | - confusion matrix          |     | - tree feature importance|
          | - significance tests        |     +--------------------------+
          +-------------+---------------+
                        |
                        v
                 +-----------------------------+
                 | Operational Output Layer    |
                 | - risk score per incident   |
                 | - high-risk alert queue     |
                 | - escalation recommendations|
                 +-----------------------------+
```

### Deployment scenario

1. Run the training pipeline on a scheduled cadence (e.g., weekly/monthly).
2. Store the best model artifact and preprocessing pipeline.
3. Score newly opened incidents in near real-time.
4. Trigger alerts for high-risk incidents in the ticketing dashboard.
5. Monitor drift and model quality, then retrain as needed.

