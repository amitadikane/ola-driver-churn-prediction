# Ola Driver Churn Prediction — Ensemble Learning

**Business Case Study | EDA · Feature Engineering · Random Forest · Gradient Boosting**

Predict which drivers are likely to leave Ola so the retention team can act early.  
Built on monthly driver-level data (2019–2020): demographics, tenure, ratings, income and business value.

---

## Business Problem

Ola faces high driver attrition. Acquiring a new driver costs more than retaining an existing one, and churn also hurts service consistency and morale.

**Goal:** Build a model that flags drivers at risk of leaving, prioritising **recall** (catch leavers before they go) while keeping precision high enough that incentive budgets are not wasted.

---

## Dataset

| Item | Detail |
|------|--------|
| Source | Ola driver monthly snapshots (Scaler case study) |
| Period | Jan 2019 – Dec 2020 |
| Rows | ~19,100 monthly records |
| Drivers | 2,381 unique |
| Target | Left vs Active (from `LastWorkingDate`) |

**Key fields:** Age, Gender, City, Education, Income, Joining Designation, Grade, Total Business Value, Quarterly Rating, tenure-related dates.

---

## Approach

1. **Data quality & prep** — Date parsing, missing-value analysis, KNN imputation for Age/Gender  
2. **EDA** — Churn rates by rating, income growth, city, designation; rating-drop impact on next-month business value  
3. **Feature engineering** — Rating change flags, income growth flag, tenure, last rating, aggregated business value (leakage-aware)  
4. **Models** — Random Forest (Bagging) and Gradient Boosting; comparison with leakage check  
5. **Evaluation** — ROC-AUC for model choice; precision–recall trade-off for operating threshold  
6. **Business recommendations** — Early-warning list, act on rating drops, income-progression path

---

## Key Insights

- **Rating level and direction dominate retention.** 82% of drivers with latest rating 1 left vs ~9% at rating 4. Drivers whose rating *improved* left far less often (23%) than those whose rating did not (76%).
- **Income growth is rare and highly protective.** Only ~1.8% of drivers ever saw income rise; among them churn was ~7% vs ~69% for the rest.
- **A rating drop coincides with disengagement.** Next-month business value averages ~336K after a drop vs ~686K otherwise.
- **City, gender and education are weak levers** compared with behaviour and earnings progression.
- **Primary metric for Ola:** **Recall** on the “will leave” class (missed leaver costs a driver + replacement). Precision is the guardrail for incentive spend.

**Final model (Gradient Boosting, default threshold):** ~93% recall at ~0.90 precision (see notebook for full metrics and curves).

---

## Tech Stack

- **Python** — Pandas, NumPy, SciPy  
- **ML** — Scikit-learn (KNNImputer, RandomForestClassifier, GradientBoostingClassifier, GridSearchCV)  
- **Viz** — Matplotlib, Seaborn  
- **Notebook** — Jupyter

---

## 📓 Notebook & Full Report

- **Jupyter Notebook**: [./notebooks/](./notebooks/loantap_analysis.ipynb)
- **PDF Report**: [./reports/](./reports/loantap_analysis.pdf)

---

**Author:** Amit Narendra Adikane  
**GitHub:** [amitadikane](https://github.com/amitadikane)  
**LinkedIn:** [amit-adikane](https://www.linkedin.com/in/amit-adikane-4060a91b1/)
