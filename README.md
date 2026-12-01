# Synent Technologies Internship — Data Science Track

## Task 2: Customer Segmentation using K-Means Clustering

**Author:** MD. Saif Siam

---

## Problem Statement

A shopping mall has data on 200 customers. The mall wants to understand its
customers better: which customers behave in the same way, and how should the
mall treat each group differently?

Instead of sending the same offer to everyone, the mall can group customers
by their **Annual Income** and **Spending Score**, and then send each group
the offer that fits them best.

## Dataset Details

- **Source:** Kaggle — Mall Customer Segmentation dataset
- **File:** `mall_customers.csv`
- **Rows:** 200 customers
- **Columns:**

| Column | Meaning |
|---|---|
| CustomerID | Customer number (1–200) |
| Gender | Male / Female (112 Female, 88 Male) |
| Age | Customer age (18–70, mean 38.9) |
| Annual Income (k$) | Yearly income in thousands of dollars (15–137, mean 60.6) |
| Spending Score (1-100) | How much the customer likes to spend (1–99, mean 50.2) |

- **Data quality:** No missing values, no duplicate rows — no cleaning was needed.

## Approach

1. **Load and check the data** — shape, first rows, column types, missing values, duplicates.
2. **Preprocessing and feature scaling** — clustered on Annual Income and
   Spending Score only. Both columns were scaled with `StandardScaler`
   (mean 0, standard deviation 1), so the bigger income numbers do not
   dominate the smaller spending-score numbers just because of the units.
3. **Elbow Method** — fitted K-Means for k = 1 to 10 and plotted WCSS
   (inertia) against k. The curve bends clearly at k = 5.
4. **Silhouette score** — checked k = 2 to 10. The highest score is also
   at k = 5 (0.5547), which confirms the elbow result.
5. **Final K-Means** — k = 5, `k-means++` init, `random_state=42`, run on the
   scaled features. Each customer got a cluster label.
6. **Visualization** — scatter plot of income vs spending score, coloured by
   cluster, with centroids marked.
7. **Profiling and naming** — each cluster described by size, mean age, mean
   income and mean spending score, then given a business-friendly name.

## Results

**Optimal number of clusters: k = 5**
- Elbow point of the WCSS curve: k = 5 (WCSS falls 108.92 → 65.57 from k = 4 to k = 5, then flattens: 55.06 at k = 6)
- Best silhouette score: **0.5547 at k = 5** (k = 6 is lower at 0.5399)

### Cluster profiles

| Cluster | Segment Name | Customers | Mean Age | Mean Income (k$) | Mean Spending Score |
|---|---|---|---|---|---|
| 0 | Average Customers | 81 | 42.7 | 55.3 | 49.5 |
| 1 | Premium Customers | 39 | 32.7 | 86.5 | 82.1 |
| 2 | Young Big Spenders | 22 | 25.3 | 25.7 | 79.4 |
| 3 | Careful Rich Customers | 35 | 41.1 | 88.2 | 17.1 |
| 4 | Careful Low Spenders | 23 | 45.2 | 26.3 | 20.9 |

- **Premium Customers (39):** high income and high spending — the mall's best customers.
- **Young Big Spenders (22):** low income but high spending, youngest group (mean age 25.3).
- **Careful Rich Customers (35):** highest income (88.2 k$) but very low spending (17.1).
- **Careful Low Spenders (23):** low income and low spending, oldest group (mean age 45.2).
- **Average Customers (81):** the biggest group — 4 out of 10 customers sit in the middle on both income and spending.

## Business Recommendations

- **Premium Customers:** VIP sales, early access to new collections, a loyalty card with real rewards. Keep them happy — they spend the most.
- **Young Big Spenders:** trendy offers, student discounts and "buy now, pay later" deals on fashion and gadgets. They can grow into Premium Customers as their income rises.
- **Careful Rich Customers:** do not push cheap discounts. Show quality, premium brands and personal shopping help — one good experience can turn them into big spenders.
- **Careful Low Spenders:** clear value offers — bundle deals, "buy 2 get 1 free", and everyday essentials at fair prices.
- **Average Customers:** regular seasonal offers, festival sales and a simple points programme to keep the biggest group coming back.

## How to Run

```bash
# 1. Create the environment (first time only)
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn matplotlib seaborn nbformat jupyter ipykernel

# 2. Register the kernel (first time only)
.venv/bin/python -m ipykernel install --user --name synent --display-name "Python 3 (synent)"

# 3. Run the notebook (it is already executed and saved with outputs)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace customer_segmentation.ipynb

# Or open it interactively:
.venv/bin/jupyter notebook customer_segmentation.ipynb
```

## Files

| File | What it is |
|---|---|
| `customer_segmentation.ipynb` | The full analysis — code, charts and explanations (executed, with outputs) |
| `mall_customers.csv` | The dataset (200 customers, Kaggle Mall Customer Segmentation) |
| `charts/elbow.png` | Elbow Method chart (WCSS vs k) |
| `charts/clusters.png` | Cluster scatter plot (income vs spending score, centroids marked) |
| `README.md` | This file |
