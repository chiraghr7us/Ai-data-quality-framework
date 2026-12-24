# AI-Powered Data Quality & Observability Framework

Automated data quality monitoring and NLP-based ticket classification — built with **Python, scikit-learn, PyTorch/Transformers, the Claude API, and Power BI**, validated on both a local environment and **Databricks**.

![Architecture](architecture_diagram_ai.png)

## Problem

Data pipelines fail silently — a renamed column, a stalled load, a burst of missing values. This project builds a lightweight observability framework that catches these failures automatically (schema validation, completeness, freshness, category drift), scores pipeline trustworthiness on a composite 0-100 scale, and pairs it with an NLP model that automatically classifies incoming support tickets by category.

The schema, null and freshness checks were validated against **data deliberately corrupted to trigger them** — not just written and assumed to work.

## Key Results

| Metric | Result |
|---|---|
| NLP classification (final model: fine-tuned DistilBERT) | **0.876 weighted F1** |
| NLP baseline (TF-IDF + Logistic Regression) | 0.863 weighted F1 |
| LLM comparison (Claude Haiku 5.5, separate 1,000-ticket test) | Best LLM version **0.678** vs. **0.870** for DistilBERT on the same tickets |
| Pipelines validated in batch | **120** (mean trust score 76.9, 81/120 failing ≥1 check) |
| Cross-environment validation | Re-run on a real **Databricks** cluster |
| Quality checks | Schema, nulls and freshness validated on clean and corrupted data and run on all 120 pipelines; drift check tried on one sample only |

![Dashboard](powerbi.png)

## Is an LLM better than the trained models?

I tested Claude Haiku 5.5 against my two trained models on the same 1,000 held-out tickets.

![Accuracy by method](llm_comparison.png)

| Method | Weighted F1 (95% range) | API cost per 1,000 | Median time |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.872 (0.849–0.892) | $0 | 0.8 ms |
| DistilBERT | 0.870 (0.849–0.890) | $0 | 8.6 ms |
| LLM, no examples | 0.590 (0.559–0.618) | $0.045 | 544 ms |
| LLM, 8 fixed examples | 0.593 (0.564–0.624) | $0.104 | 742 ms |
| LLM, 8 most similar labeled tickets | 0.678 (0.650–0.704) | $0.107 | 578 ms |

**Recommendation:** Keep the trained models. The best LLM version scored 19 points lower than DistilBERT, took far longer per ticket and added an API cost. TF-IDF and DistilBERT were too close to separate on this sample.

**What helped the LLM:** Showing it the 8 most similar labeled tickets raised its score from 0.593 to 0.678. But a simple majority vote of those same 8 tickets, with no LLM, scored 0.751. In this setup, the search helped and the LLM didn't add to it.

**Why the models disagreed:** I reviewed 50 tickets where DistilBERT and the LLM with 8 fixed examples gave different answers. Claude drafted a cause for each one, and I checked them. In 21 of 50, two categories both fit. In another 15, the dataset's label looked surprising. This suggests the trained models do better partly because they learned this company's labeling habits.

**Limits:** One LLM and one set of instructions were tested. The time for the similar-tickets version leaves out the search itself. The trained models have no API fee but still need hardware. DistilBERT's checkpoint was chosen on the test set these tickets came from, so its score may be slightly high. I was the only human reviewer, and Claude may favor the LLM because both are Claude models.

Code: [`llm_ticket_comparison.ipynb`](llm_ticket_comparison.ipynb). Results: [`llm_results.csv`](llm_results.csv).

## Architecture

- **Data source:** 47,837 IT service tickets (Kaggle), 8 categories, real class imbalance (3.7%–28.5%).
- **Quality checks (Python):** schema validation, null-rate completeness, freshness, category drift. The schema, null and freshness checks were validated against both clean and deliberately corrupted test fixtures, then scaled to a 120-pipeline batch validation. The drift check was tried on one sample and hasn't been tested on real drift.
- **NLP classification:** a TF-IDF + Logistic Regression baseline, then a fine-tuned DistilBERT transformer, benchmarked against each other with and without class-weighting. An LLM (Claude Haiku 5.5) was then tested against both on 1,000 held-out tickets.
- **Governance:** a lineage log tracking dataset transformations (raw → cleaned → classified) and a composite trust score combining the schema, null and freshness checks.
- **Cross-environment validation:** the full 120-pipeline batch validation was independently re-run on Databricks Community Edition.
- **Presentation:** a Power BI report built on the 120-pipeline results — KPI cards, trust-score distribution, failure-by-check-type breakdown, detail table.

## Two Debugging Stories

### 1. Class-weighting helps one model and hurts another — and understanding why matters

The baseline TF-IDF classifier had a real problem: its largest category (Hardware, 28.5% of the data) was acting as a "sink" — roughly twice as many misclassifications flowed *into* Hardware as flowed out, a sign of majority-class bias. `class_weight='balanced'` fixed it: minority-class recall improved substantially, at a real precision cost elsewhere.

Then the same technique was tested on a fine-tuned DistilBERT model — and it made things *slightly worse*, not better. The reason: DistilBERT's contextual embeddings already handled the minority category reasonably well without any correction, because they don't rely on raw word-frequency statistics the way TF-IDF does. Class-weighting had already-diminished value to add, and the weighted-loss version actually overfit a full epoch sooner.

**The takeaway:** class-weighting isn't a technique to apply reflexively — its value depends on whether the base model's own representation has an inherent bias worth correcting in the first place. Confirmed with TF-IDF, disconfirmed with DistilBERT — a genuine two-model comparison, not a single before/after.

### 2. A cross-environment discrepancy, diagnosed instead of dismissed

Re-running the 120-pipeline validation on Databricks gave 55 schema failures instead of the original 35. I first suspected a NumPy version difference, but re-running the check on several versions gave identical results. The real cause was the input data: the local sample had an extra `load_timestamp` column, so some of the simulated column drops and renames hit that column instead of a required one. With the same columns, both setups give the same result.

## Reproducing the Dataset

This project uses the [IT Service Ticket Classification Dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset) (Kaggle, free account required). Download `it_tickets.csv` to run the notebooks.

## Tech Stack

`Python` (pandas, NumPy, scikit-learn, PyTorch, Hugging Face Transformers) `Claude API` `Databricks` `Power BI` `DAX`

## Notes on Methodology

Every quantitative claim in this project was validated against ground truth or a known baseline before being reported — the corrupted test fixtures have known, deliberately-injected defects; the anomaly-equivalent trust scores were checked against expected penalty math; the transformer's best checkpoint was selected by validation loss specifically to avoid reporting an overfit epoch's inflated metric. That checkpoint was chosen using the same test set the F1 is reported on, so 0.876 may be slightly high.
