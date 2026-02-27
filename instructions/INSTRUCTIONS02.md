# Instructions for AI Agent: Performance Evaluation Metrics for Data Models
## Experiment Title: Implement and Explore Performance Evaluation Metrics for Data Models (Supervised / Unsupervised Learning)
**Subject:** Applied Data Science  
**Dataset:** Big Cities Health Data Inventory (`Big_Cities_Health_Data_Inventory.csv`)  
**Total Records:** ~13,730 rows | **Columns:** 11

---

## 1. Dataset Overview

| Column | Description |
|---|---|
| `Indicator Category` | Health domain (e.g., HIV/AIDS, Cancer, Diabetes) |
| `Indicator` | Specific health metric with unit |
| `Year` | Observation year |
| `Gender` | Male / Female / Both |
| `Race/ Ethnicity` | Demographic group (All, Hispanic, Black, White, etc.) |
| `Value` | Numeric rate or measurement |
| `Place` | City and state |
| `BCHC Requested Methodology` | Collection methodology description |
| `Source` | Data source agency |
| `Methods` | Additional methodological notes |
| `Notes` | Free-text annotations |

---

## 2. Environment Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost imbalanced-learn
```

Imports required:
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
```

---

## 3. Data Loading & Preprocessing

### 3.1 Load the Data
```python
df = pd.read_csv("Big_Cities_Health_Data_Inventory.csv")
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
```

### 3.2 Clean and Prepare
- Drop rows where `Value` is null (it is the primary numeric target/feature).
- Convert `Value` to `float`.
- Strip whitespace from all string columns.
- Drop columns with >60% missing values (`Methods`, `Notes`).

```python
df = df.dropna(subset=['Value'])
df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
df = df.dropna(subset=['Value'])
str_cols = df.select_dtypes(include='object').columns
df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())
df = df.drop(columns=['BCHC Requested Methodology', 'Source', 'Methods', 'Notes'])
```

### 3.3 Feature Engineering
Encode categorical features for model input:
```python
le = LabelEncoder()
for col in ['Indicator Category', 'Gender', 'Race/ Ethnicity', 'Place', 'Indicator']:
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))

feature_cols = ['Year', 'Indicator Category_enc', 'Gender_enc',
                'Race/ Ethnicity_enc', 'Place_enc']
X = df[feature_cols]
y_regression = df['Value']
```

### 3.4 Create Classification Target
Bin `Value` into three health-risk tiers for classification tasks:
```python
df['RiskTier'] = pd.qcut(df['Value'], q=3, labels=['Low', 'Medium', 'High'])
y_classification = LabelEncoder().fit_transform(df['RiskTier'])
```

### 3.5 Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y_classification, test_size=0.2, random_state=42, stratify=y_classification
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
```

---

## 4. Part A — Supervised Learning: Classification

### 4.1 Models to Train
Train and evaluate the following classifiers:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

```python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42)
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
```

### 4.2 Classification Evaluation Metrics

For **each** model compute and display the following metrics:

| Metric | Function | Notes |
|---|---|---|
| Accuracy | `accuracy_score(y_test, y_pred)` | Overall correct predictions |
| Precision | `precision_score(..., average='weighted')` | Correctness of positive predictions |
| Recall | `recall_score(..., average='weighted')` | Sensitivity / hit rate |
| F1-Score | `f1_score(..., average='weighted')` | Harmonic mean of Precision & Recall |
| ROC-AUC | `roc_auc_score(..., multi_class='ovr')` | Area under ROC curve (OvR strategy) |
| Confusion Matrix | `confusion_matrix(y_test, y_pred)` | Visualise as heatmap |
| Classification Report | `classification_report(y_test, y_pred)` | Per-class breakdown |

```python
results = {}
for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)
    results[name] = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
        "Recall":    recall_score(y_test, y_pred, average='weighted'),
        "F1-Score":  f1_score(y_test, y_pred, average='weighted'),
        "ROC-AUC":   roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
    }
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=['Low','Medium','High']))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low','Medium','High'],
                yticklabels=['Low','Medium','High'])
    plt.title(f"Confusion Matrix — {name}")
    plt.show()

pd.DataFrame(results).T.sort_values("F1-Score", ascending=False)
```

### 4.3 Cross-Validation
Apply 5-fold stratified cross-validation to guard against overfitting:
```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train_scaled, y_train,
                                cv=skf, scoring='f1_weighted')
    print(f"{name}: CV F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
```

---

## 5. Part B — Supervised Learning: Regression

Predict the continuous `Value` (health rate) from city, year, demographic, and category features.

### 5.1 Regression Models
```python
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_regression, test_size=0.2, random_state=42
)
X_train_r_sc = scaler.fit_transform(X_train_r)
X_test_r_sc  = scaler.transform(X_test_r)

reg_models = {
    "Linear Regression":    LinearRegression(),
    "Random Forest Reg":    RandomForestRegressor(n_estimators=100, random_state=42),
}
for name, model in reg_models.items():
    model.fit(X_train_r_sc, y_train_r)
```

### 5.2 Regression Evaluation Metrics

| Metric | Formula / Function | Interpretation |
|---|---|---|
| MAE | `mean_absolute_error(y_test, y_pred)` | Average absolute error (same unit as Value) |
| MSE | `mean_squared_error(y_test, y_pred)` | Penalises large errors more |
| RMSE | `np.sqrt(MSE)` | Root MSE — interpretable in original units |
| R² Score | `r2_score(y_test, y_pred)` | Proportion of variance explained (0–1) |
| Adjusted R² | `1 - (1-R²)*(n-1)/(n-k-1)` | R² penalised for number of features |

```python
reg_results = {}
for name, model in reg_models.items():
    y_pred = model.predict(X_test_r_sc)
    mse  = mean_squared_error(y_test_r, y_pred)
    r2   = r2_score(y_test_r, y_pred)
    n, k = X_test_r.shape
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    reg_results[name] = {
        "MAE": mean_absolute_error(y_test_r, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R²": r2,
        "Adjusted R²": adj_r2
    }

pd.DataFrame(reg_results).T
```

Plot actual vs. predicted values:
```python
for name, model in reg_models.items():
    y_pred = model.predict(X_test_r_sc)
    plt.scatter(y_test_r, y_pred, alpha=0.3)
    plt.plot([y_test_r.min(), y_test_r.max()],
             [y_test_r.min(), y_test_r.max()], 'r--')
    plt.xlabel("Actual Value"); plt.ylabel("Predicted Value")
    plt.title(f"Actual vs Predicted — {name}")
    plt.show()
```

---

## 6. Part C — Unsupervised Learning: Clustering

Group cities/health-indicators into natural clusters without using labels.

### 6.1 Feature Preparation for Clustering
Aggregate to a city-level profile:
```python
cluster_df = df.groupby(['Place', 'Indicator Category'])['Value'].mean().unstack(fill_value=0)
scaler2 = MinMaxScaler()
X_cluster = scaler2.fit_transform(cluster_df)
```

### 6.2 Determine Optimal K — Elbow Method
```python
inertias = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init='auto')
    km.fit(X_cluster)
    inertias.append(km.inertia_)

plt.plot(K_range, inertias, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (Within-cluster SSE)")
plt.title("Elbow Method — Optimal K")
plt.show()
```

### 6.3 Clustering Models
Fit three algorithms with the chosen K (suggest K=4 as starting point):
```python
K = 4
clusterers = {
    "KMeans":                KMeans(n_clusters=K, random_state=42, n_init='auto'),
    "Agglomerative":         AgglomerativeClustering(n_clusters=K),
    "DBSCAN":                DBSCAN(eps=0.5, min_samples=3)
}
cluster_labels = {}
for name, model in clusterers.items():
    labels = model.fit_predict(X_cluster)
    cluster_labels[name] = labels
```

### 6.4 Unsupervised Evaluation Metrics

> Note: DBSCAN labels of `-1` denote noise points; filter them out before computing metrics.

| Metric | Function | Good Value |
|---|---|---|
| Silhouette Score | `silhouette_score(X, labels)` | Closer to +1 is better |
| Davies-Bouldin Index | `davies_bouldin_score(X, labels)` | Lower is better |
| Calinski-Harabasz Index | `calinski_harabasz_score(X, labels)` | Higher is better |

```python
for name, labels in cluster_labels.items():
    mask = labels != -1          # exclude DBSCAN noise
    X_eval, l_eval = X_cluster[mask], labels[mask]
    if len(set(l_eval)) < 2:
        print(f"{name}: Not enough clusters to evaluate"); continue
    sil = silhouette_score(X_eval, l_eval)
    db  = davies_bouldin_score(X_eval, l_eval)
    ch  = calinski_harabasz_score(X_eval, l_eval)
    print(f"{name}: Silhouette={sil:.4f} | Davies-Bouldin={db:.4f} | Calinski-Harabasz={ch:.2f}")
```

### 6.5 Visualise Clusters with PCA
```python
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_cluster)
for name, labels in cluster_labels.items():
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.title(f"PCA Cluster Visualisation — {name}")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.colorbar(label='Cluster')
    plt.show()
```

---

## 7. Comparative Summary & Analysis

After completing Parts A, B, and C, compile a summary table for each learning paradigm.

### 7.1 Classification Model Comparison
```python
summary_clf = pd.DataFrame(results).T.sort_values("F1-Score", ascending=False)
summary_clf.plot(kind='bar', figsize=(10,5), ylim=(0,1))
plt.title("Classification Model Performance Comparison")
plt.ylabel("Score"); plt.xticks(rotation=15); plt.legend(loc='lower right')
plt.tight_layout(); plt.show()
```

### 7.2 Regression Model Comparison
```python
summary_reg = pd.DataFrame(reg_results).T
print(summary_reg)
```

### 7.3 Clustering Metric Comparison
Plot silhouette scores side-by-side for all three clustering algorithms.

---

## 8. Key Questions to Answer in the Experiment Report

1. Which classification model achieved the highest F1-Score and why?
2. How does Precision vs. Recall trade off across health risk tiers (Low/Medium/High)?
3. What does the R² score tell us about the regression model's ability to predict health rates?
4. Why is RMSE preferred over MSE for interpreting regression errors in this dataset?
5. Which clustering algorithm produced the highest Silhouette Score? What does that mean about the city-health clusters?
6. How does the Davies-Bouldin Index complement the Silhouette Score?
7. What are the limitations of using `qcut` to create classification labels from a continuous health metric?
8. How does cross-validation protect against overfitting, and how did CV scores compare to test scores?

---

## 9. Deliverables

| # | Deliverable | Format |
|---|---|---|
| 1 | Preprocessed and cleaned dataset | `.csv` |
| 2 | All metric tables (classification, regression, clustering) | DataFrame printout / `.xlsx` |
| 3 | Confusion matrix heatmaps for each classifier | `.png` |
| 4 | Elbow curve and PCA cluster scatter plots | `.png` |
| 5 | Actual vs Predicted scatter for regression models | `.png` |
| 6 | Experiment Report answering questions in Section 8 | `.pdf` or `.docx` |

---

## 10. Grading Criteria

| Criterion | Weight |
|---|---|
| Correct implementation of all metrics | 30% |
| Correct interpretation of metric values | 25% |
| Quality of visualisations | 20% |
| Comparative analysis across models | 15% |
| Code clarity and comments | 10% |

---

*Dataset Source: Big Cities Health Coalition (BCHC) Health Data Inventory*  
*Experiment designed for Applied Data Science coursework.*