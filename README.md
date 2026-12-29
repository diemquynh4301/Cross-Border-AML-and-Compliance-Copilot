# Cross-Border AML & Compliance Copilot

[Open the analysis notebook](main.ipynb) · [Run locally](#run-locally) · [Explore the review queue](#explore-the-review-queue)

How many suspicious transactions can an analyst find with a fixed review budget? This project ranks transactions for anti-money laundering (AML) review using LightGBM and explains individual alerts with TreeSHAP. The notebook covers 5,078,345 synthetic transactions across 15 currencies.

**Reviewing the top 0.5% of test transactions captured 81.01% of labeled positives.** At the same workload of 4,320 reviews, the 33-feature model found 1,305 positives, compared with 1,208 for the 18-feature baseline.

The dataset records currencies and bank identifiers but lacks geographic information. The analysis can identify currency conversions. It cannot establish whether a payment crossed a national border.

## Model results

The notebook compares two ways to set the review workload. A **fixed threshold** flags every transaction above a score cutoff. A **fixed budget** takes the highest-ranked transactions up to a review limit.

### Fixed threshold

For each model, the notebook chooses the highest threshold that reaches at least 80% recall on validation data. It then applies that threshold unchanged to the 863,900 test transactions. Actual test recall can differ from the target.

| Test metric | LightGBM baseline | LightGBM with additional history |
|---|---:|---:|
| Input features | 18 | 33 |
| Score threshold | 0.214696 | 0.271670 |
| Average precision | 0.5825 | 0.7157 |
| Precision | 6.15% | 18.63% |
| Recall | 86.84% | 87.71% |
| Alerts | 22,763 | 7,583 |
| False positives | 21,364 | 6,170 |
| Missed positives | 212 | 198 |

The extended model generated **15,194 fewer false alerts** and detected 14 additional positives. Even so, about four out of five alerts were false positives.

### Fixed budget

Each row uses the same 33-feature model. The review budget determines how many of the highest-scoring transactions enter the queue.

| Share reviewed | Reviews | Positives found | False alerts | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 0.5% | 4,320 | 1,305 | 3,015 | 30.21% | 81.01% |
| 1% | 8,639 | 1,429 | 7,210 | 16.54% | 88.70% |
| 2% | 17,278 | 1,466 | 15,812 | 8.48% | 91.00% |
| 5% | 43,195 | 1,504 | 41,691 | 3.48% | 93.36% |

Increasing the budget from 0.5% to 1% required 4,319 additional reviews to find 124 more positives. These figures describe the test period. They do not establish an operational review target.

## Run locally

Download **HI-Small_Trans.csv** from [IBM Transactions for Anti Money Laundering on Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). Extract the CSV and place it beside `main.ipynb`. The repository excludes the dataset. The notebook reads the file using a relative path.

From the repository root, create a Python environment and start JupyterLab. These commands use a macOS or Linux shell and Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy "pandas>=2,<3" matplotlib seaborn "scikit-learn>=1.2,<2" "lightgbm>=4,<5"
jupyter lab main.ipynb
```

If LightGBM reports a missing `libomp.dylib` on macOS, install the OpenMP runtime with `brew install libomp` and restart the kernel.

Select the environment's Python kernel and run the cells in order. Later sections reuse features, fitted models, and validation thresholds from earlier cells. The full run keeps millions of rows in memory and trains several models. To inspect the saved results without retraining, open Sections 8–14 directly.

## Data and evaluation

The target is `Is Laundering`. Only 5,177 transactions (0.102%) carry a positive label. The notebook splits transactions chronologically and reports average precision, recall, and alert counts to make performance on this rare class visible.

| Split | September 2022 | Transactions | Positives |
|---|---|---:|---:|
| Train | 1–7 | 3,731,672 | 3,027 |
| Validation | 8 | 482,773 | 539 |
| Test | 9–18 | 863,900 | 1,611 |

- **Currency normalization.** Estimate median exchange rates against USD using training transactions. Preserve the original amounts and currencies.
- **Account history.** Identify accounts by bank and account ID. Count only transactions before the current minute. Earlier activity carries forward across split boundaries.
- **Network features.** Track distinct senders and receivers, prior transfers between each pair, reverse payments, and 24-hour flows.
- **Class imbalance.** Compare seven weighting strategies and three undersampling ratios. Sample training rows only after computing historical features. Keep validation and test distributions intact.
- **Model selection.** Rank candidates by validation precision at a minimum of 80% recall, breaking ties with average precision. The best configuration retained the full training set and added 15 behavioral features.

## Explore the review queue

After running Section 14, inspect the highest-ranked alert or pass another row index from `review_queue` to `review_note`.

```python
flagged = review_queue.loc[review_queue["review"]]
print(review_note(flagged.index[0]))
```

The notebook generates a local, template-based note with the timestamp, payment format, converted amount, score, validation percentile, and up to three features that increased the score. It uses LightGBM's built-in TreeSHAP and requires no external LLM or API key. Scores are uncalibrated. A high score prioritizes a transaction for investigation and does not establish wrongdoing.

## Notebook guide

| Sections | Topics |
|---|---|
| 1–4 | Data quality, exploratory analysis, exchange rates, and historical features |
| 5–7 | Logistic regression, LightGBM, and recall thresholds |
| 8–11 | Error analysis, class imbalance, additional features, and tuning |
| 12–14 | Model comparison, review budgets, TreeSHAP, and analyst notes |

## Limitations and next checks

- **High-volume senders.** Both models missed all 65 validation positives from senders with more than 100 outgoing transactions in the previous 24 hours. Investigate this group separately.
- **Currency coverage.** All 72,170 cross-currency transactions carry label 0. Recall for that group is undefined. Validate on data with positive cross-currency cases.
- **Generalization.** Validation covers one day, and the same test period was inspected across experiments. Confirm the results on a fresh time period before considering operational use.
