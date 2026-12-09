# Cost-Sensitive & Fairness-Aware Credit Risk Prediction
 
![Pipeline Results](complete_results.png)
 
## What this project does
Predicts loan defaults, chooses the approval threshold by **expected loss** instead of the default 0.5 cutoff, and then applies an **equal-recall fairness fix** so defaulters are caught at a similar rate in every age group.
 
The pipeline is built for the Give Me Some Credit schema (Kaggle). The results below come from the built-in **synthetic dataset (10,000 borrowers, same schema, 16.9% default rate)**, because the real dataset has no loan amounts, which the expected-loss step needs.
 
## Pipeline
1. Data loading (real `cs-training.csv` if present, otherwise synthetic data)
2. Preprocessing: outliers capped at the 99th percentile, `TotalLatePayments` feature, age groups for fairness analysis
3. Split: 60% train / 20% validation / 20% test. **All thresholds are tuned on validation; the test set is used only for reporting.**
4. Random Forest (200 trees, max depth 8) in a scikit-learn pipeline with median imputation, trained with class and group sample weights
5. Expected-loss threshold sweep (0.01 to 0.99) on the validation set
6. Fairness fix: a threshold per age group chosen so every group reaches the same recall (equal opportunity)
7. Visualization
 
## Results (test set, 2,000 borrowers)
 
| Measure | Threshold 0.50 | Expected-loss threshold 0.20 | + Equal-recall fairness fix |
|---|---|---|---|
| ROC-AUC | 0.732 | 0.732 | 0.732 |
| Default recall | 63.6% | 95.0% | 96.4% |
| Precision | 30.7% | 20.0% | 19.6% |
| Expected loss (simulated, ₹) | 21.86M | 19.14M (−12.4%) | 19.01M |
 
### Fairness: recall by age group
 
| Age group | Global threshold 0.20 | Equal-recall thresholds |
|---|---|---|
| Elder (60+) | 91.5% | 94.9% |
| Middle (30–45) | 94.8% | 95.9% |
| Senior (45–60) | 94.1% | 96.5% |
| Young (<30) | 97.9% | 97.9% |
| **Gap (best − worst)** | **6.4 pts** | **3.0 pts** |
 
The equal-recall fix **halved the recall gap (6.4 → 3.0 points)** with no increase in expected loss on the test set.
 
An earlier version chose each group's threshold to minimise loss instead. That *widened* the gap, because fairness was a side effect rather than the objective. Making equal recall the explicit target fixed it.
 
## Assumptions and limitations
- **Loan amounts are simulated** from income, open credit lines and real estate loans. Expected-loss figures illustrate the method, not a real portfolio.
- Costs: a missed default costs loan amount × 90% LGD; a declined good customer costs 10% of the loan.
- The threshold is tuned on validation, so the test-set loss curve's minimum can sit at a different point (here ~0.35) — that's expected sampling variation.
- Random split; out-of-time validation would be more realistic for credit.
- Equal recall improves fairness for one metric only; precision and approval rates still differ by group.
- **Age-based thresholds are for analysis only.** Treating applicants differently by age is restricted in US lending (ECOA). In practice, disparities would be measured and addressed with compliance.
 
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
 
