# model-evaluation-performance

Model evaluation and performance improvement on the Titanic survival prediction problem, built as part of the CodeMore Data Science internship track (Week 3, Task 3).

## 🎯 Objective

Apply multiple evaluation metrics, compare models, and concretely demonstrate overfitting and underfitting — so the right model is chosen based on data and metrics, not accuracy alone.

## 📁 Repository Structure

```
model-evaluation-performance/
├── README.md
├── data/
│   └── preprocessed_dataset.csv          # Feature-engineered dataset (from Week 3 Task 2)
├── notebooks/
│   └── model_evaluation.ipynb            # Overfitting/underfitting demo + model evaluation + comparison
└── docs/
    ├── model_evaluation_report.md        # Metric rationale, strengths/weaknesses, recommendation
    ├── performance_comparison_table.csv  # Raw metrics per model
    ├── overfitting_underfitting.png
    ├── confusion_matrices.png
    └── roc_curves.png
```

## 🧠 What the Notebook Covers

1. **Overfitting/underfitting demonstration** — 3 Decision Trees at depths 1 / 5 / unconstrained, comparing train vs. test accuracy
2. **Model training** — Logistic Regression, Decision Tree (depth=5), Random Forest
3. **Evaluation metrics** — accuracy, precision, recall, F1, ROC-AUC, and train/test gap
4. **Visualizations** — confusion matrices and ROC curves for all 3 models

## 📊 Key Results

| Model | Test Accuracy | F1 | ROC-AUC | Train/Test Gap |
|---|---|---|---|---|
| **Random Forest** | **79.89%** | **0.7143** | 0.8375 | 0.0677 |
| Logistic Regression | 78.21% | 0.7111 | **0.8406** | **0.0241** |
| Decision Tree (depth=5) | 77.65% | 0.6774 | 0.8157 | 0.0788 |

**Overfitting demo:** an unconstrained Decision Tree hit 93.5% train accuracy but only 77.1% test accuracy (gap of 0.164) — versus a depth=5 tree's much smaller 0.079 gap, making the overfitting effect directly visible rather than just described.

Full metric rationale, per-model strengths/weaknesses, and a final recommendation are in [`docs/model_evaluation_report.md`](docs/model_evaluation_report.md).

## 🛠️ Tools Used

- Python (pandas, NumPy)
- Scikit-learn (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, metrics)
- Matplotlib & Seaborn
- Jupyter Notebook
- Git & GitHub

## 📝 Status

Task: **Model Evaluation & Performance Improvement** — Week 3, Task 3
