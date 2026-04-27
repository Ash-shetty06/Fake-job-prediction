# 🕵️ Fake Job Posting Detection

A machine learning project that identifies fraudulent job postings using Natural Language Processing (NLP) and classification algorithms.

---

## 📌 Overview

Online job boards are increasingly targeted by scammers posting fake listings to collect personal data or defraud applicants. This project tackles that problem by building and comparing multiple ML classifiers trained on real-world job posting data to automatically flag fraudulent listings.

---

## 📂 Dataset

- **File:** `fake_job_postings.csv`
- **Target variable:** `fraudulent` (0 = Real, 1 = Fake)
- **Class distribution:** Highly imbalanced — fake postings make up ~5% of the dataset
- **Features include:** Job title, location, department, company profile, description, requirements, benefits, employment type, required experience/education, industry, and function

---

## 🔧 Workflow

### 1. Exploratory Data Analysis
- Inspected class distribution and confirmed dataset imbalance
- Identified and handled missing values across text, categorical, and binary columns
- Removed duplicate entries

### 2. Feature Engineering
- **Text columns** (title, location, department, company profile, description, requirements, benefits) were combined into a single `text` field
- **Text preprocessing:** Lowercasing, special character removal, whitespace normalization
- **TF-IDF Vectorization:** Top 5,000 features extracted from the combined text
- **Categorical encoding:** One-hot encoding applied to employment type, experience level, education, industry, and function
- **Final feature matrix:** TF-IDF features + structured binary features + encoded categoricals (via `scipy.sparse.hstack`)

### 3. Train-Test Split
- 80/20 split with `random_state=42` for reproducibility

---

## 🤖 Models Trained

| Model | Imbalance Handling |
|---|---|
| Logistic Regression | `class_weight='balanced'` |
| Random Forest | `class_weight='balanced'` |
| XGBoost | `scale_pos_weight=10` |
| Linear SVC | `class_weight='balanced'` |

---

## 📊 Evaluation Metrics

Each model was evaluated using:
- **Accuracy**
- **Classification Report** (Precision, Recall, F1-score per class)
- **Confusion Matrix**
- **ROC-AUC Score**
- **ROC Curve** (plotted for visual comparison)

> ROC-AUC was used as the primary metric due to class imbalance.

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Notebook:** Jupyter Notebook
- **Libraries:**
  - `pandas`, `numpy` — Data manipulation
  - `scikit-learn` — ML models, TF-IDF, evaluation metrics
  - `xgboost` — Gradient boosted classifier
  - `scipy` — Sparse matrix operations
  - `matplotlib` — Visualizations
  - `re` — Text cleaning

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost scipy matplotlib
```

### Running the Notebook

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/Fake-job-prediction.git
   cd Fake-job-prediction
   ```

2. Place the `fake_job_postings.csv` dataset in the project root directory.

3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook classification.ipynb
   ```

4. Run all cells in order.

---

## 📁 Project Structure

```
Fake-job-prediction/
│
├── classification.ipynb   # Main notebook with full ML pipeline
├── fake_job_postings.csv  # Dataset (not included — see below)
└── README.md
```

> **Note:** The dataset is not included in this repository. You can download it from [Kaggle — Real or Fake Job Postings](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).

---

## 📈 Key Takeaways

- Combining TF-IDF on job text with structured metadata significantly improves detection performance
- Class imbalance must be addressed explicitly — all models use built-in balancing mechanisms
- Ensemble methods (Random Forest, XGBoost) generally outperform linear models on this task

---

