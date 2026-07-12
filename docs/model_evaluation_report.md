# Model Evaluation & Performance Improvement Report

## 1. Objective

Evaluate multiple machine learning models on the Titanic survival prediction problem, apply a range of evaluation metrics (not just accuracy), demonstrate overfitting and underfitting concretely, and choose the right model based on the full picture of the data and metrics.

## 2. Data

- **Input:** `data/preprocessed_dataset.csv` (Week 3, Task 2) — 891 rows, 10 features + `Survived`.
- **Split:** 80/20 train/test, stratified, `random_state=42`. Train: 712 rows, Test: 179 rows.

## 3. Demonstrating Overfitting & Underfitting

Three Decision Trees at different depths were trained to make the concepts concrete rather than abstract:

| Model | Train Accuracy | Test Accuracy | Train/Test Gap |
|---|---|---|---|
| Underfit (depth=1) | 78.51% | 77.10% | 0.0142 |
| Good fit (depth=5) | 85.53% | 77.65% | 0.0788 |
| Overfit (unconstrained) | 93.54% | 77.10% | **0.1644** |

**What this shows:**
- The **depth=1 tree** has low, near-identical train and test accuracy — it's too simple to capture the pattern in the data (underfitting: high bias, low variance).
- The **unconstrained tree** achieves the highest training accuracy (93.54%) by essentially memorizing the training set, but its test accuracy (77.10%) is no better than the underfit model — the largest train/test gap (0.1644) is the clearest signature of overfitting (low bias, high variance).
- The **depth=5 tree** achieves the best test accuracy of the three (77.65%) with a moderate gap — a reasonable trade-off between the two extremes, which is why it was carried forward as the Decision Tree candidate below.

See `docs/overfitting_underfitting.png` for the visual comparison.

## 4. Metric Selection Rationale

Accuracy alone is not sufficient here because the target is moderately imbalanced (61.6% did not survive vs. 38.4% did) — a model could score reasonably on accuracy while doing poorly on the minority class. The following metrics were used together:

- **Accuracy** — overall correctness, useful as a baseline but not sufficient alone.
- **Precision** — of predicted survivors, how many actually survived (relevant if false positives are costly).
- **Recall** — of actual survivors, how many were correctly identified (relevant if missing true survivors is costly).
- **F1-score** — harmonic mean of precision and recall, useful as a single balanced metric.
- **ROC-AUC** — measures ranking quality across all classification thresholds, independent of a single cutoff — useful for judging a model's discriminative power more generally.
- **Train/test gap** — not a standard "metric" but tracked throughout to catch overfitting that a single test-set score could hide.

## 5. Final Model Comparison

| Model | Train Acc. | Test Acc. | Gap | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Random Forest** | 86.66% | **79.89%** | 0.0677 | **0.7895** | 0.6522 | **0.7143** | 0.8375 |
| Logistic Regression | 80.62% | 78.21% | **0.0241** | 0.7273 | **0.6957** | 0.7111 | **0.8406** |
| Decision Tree (depth=5) | 85.53% | 77.65% | 0.0788 | 0.7636 | 0.6087 | 0.6774 | 0.8157 |

*(Full table in `docs/performance_comparison_table.csv`, confusion matrices in `docs/confusion_matrices.png`, ROC curves in `docs/roc_curves.png`.)*

## 6. Model Strengths & Weaknesses

**Random Forest**
- Strengths: Highest test accuracy and F1-score; best precision (fewest false positives among predicted survivors).
- Weaknesses: Largest train/test gap of the three (0.0677) — more prone to overfitting than Logistic Regression, though far less than the unconstrained tree from Section 3. Least interpretable of the three.

**Logistic Regression**
- Strengths: Best ROC-AUC (0.8406) and best recall (0.6957) — best at correctly identifying actual survivors and at ranking predictions overall. Smallest train/test gap (0.0241), meaning it generalizes most reliably of the three. Most interpretable (coefficients are directly readable).
- Weaknesses: Slightly lower raw accuracy and F1 than Random Forest.

**Decision Tree (depth=5)**
- Strengths: Reasonably interpretable (can be visualized as a flowchart); good test accuracy.
- Weaknesses: Weakest recall (0.6087) and F1 (0.6774) of the three — misses more actual survivors than the other two models. Larger train/test gap than Logistic Regression, indicating more overfitting risk for a single tree.

## 7. Recommendation

**If the priority is overall predictive performance (accuracy/F1): Random Forest** is the better choice, though its larger train/test gap is worth monitoring — further tuning (as in Week 3, Task 1) or more training data would help confirm it generalizes as well as the numbers suggest.

**If the priority is generalization reliability and interpretability: Logistic Regression** is the stronger choice — it has the smallest train/test gap and highest ROC-AUC, meaning its performance is likely to hold up best on genuinely new data, at a small cost in raw accuracy.

Decision Tree (depth=5), while useful for illustrating the overfitting/underfitting trade-off, is not recommended as the final model here — Random Forest (an ensemble of many trees) consistently outperformed the single tree on every metric except train/test gap.
