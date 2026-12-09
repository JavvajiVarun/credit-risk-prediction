# Cost-Sensitive & Fairness-Aware Credit Risk Prediction
 
![Pipeline Results](complete_results.png)
 
## What this project does
Predicts loan defaults and chooses the approval threshold by **expected loss** instead of the default 0.5 cutoff, then audits recall across age groups.
 
The pipeline is built for the Give Me Some Credit schema (Kaggle). The results below come from the built-in **synthetic dataset (10,000 borrowers, same schema)**, because the real dataset has no loan amounts, which the expected-loss step needs.
 
## Pipeline
1. Data loading (real `cs-training.csv` if present, otherwise synthetic data)
2. Preprocessing: outliers capped at the 99th percentile, `TotalLatePayments` feature, age groups for fairness analysis
3. Random Forest (200 trees, max depth 8) in a scikit-learn pipeline with median imputation, trained with class and group sample weights
4. Expected-loss threshold sweep (0.01 to 0.99)
5. Fairness audit: recall (TPR) by age group, with a global threshold and with per-group thresholds
6. Visualization
 
## Results (synthetic data, 2,000-row test set, 16.9% default rate)
 
| Measure | Threshold 0.50 | Expected-loss threshold 0.28 |
|---|---|---|
| ROC-AUC | 0.716 | 0.716 |
| Default recall | 60.7% | 90.8% |
| Precision | 29.5% | 21.3% |
| Expected loss (simulated, ₹) | 23.23M | 18.72M (−19%) |
 
Fairness: the recall gap across age groups was 12.2 points with one global threshold and **16.0 points** with per-group thresholds. Per-group thresholds optimised for loss did not improve fairness; equal recall would need to be the explicit objective.
 
## Assumptions and limitations
- **Loan amounts are simulated** from income, open credit lines and real estate loans. Expected-loss figures illustrate the method, not a real portfolio.
- Costs: a missed default costs loan amount × 90% LGD; a declined good customer costs 10% of the loan.
- Thresholds are tuned on the test set. A separate validation set would give an unbiased estimate (planned fix).
- Random train/test split; out-of-time validation would be more realistic for credit.
- Age-based thresholds are for analysis only. Treating applicants differently by age is restricted in US lending (ECOA).
 
## How to run
```bash
pip install scikit-learn matplotlib seaborn pandas numpy
mkdir -p outputs
python complete_pipeline.py
```
 
## Dataset
Optional real data: download `cs-training.csv` from
https://www.kaggle.com/competitions/GiveMeSomeCredit/data and place it in `./data/`.
Note: the real file has no `LoanAmount` column, so the expected-loss step currently needs simulated loan amounts.
 
