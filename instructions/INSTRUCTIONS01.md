# SMOTE Experiment on Big Cities Health Data Inventory
## Applied Data Science | Synthetic Minority Oversampling Technique

---

## 1. Dataset Overview

| Property | Details |
|---|---|
| Total Records | 13,512 rows |
| Total Features | 11 columns |
| Numeric Feature | `Value` (health metric rates) |
| Categorical Features | `Indicator Category`, `Gender`, `Race/Ethnicity`, `Place`, `Year` |
| Missing Values | `Value` (13), `Source` (2290), `Methods` (9280), `Notes` (9971) |
| Target for SMOTE | `Gender` (most interpretable class imbalance) |

---

## 2. Class Imbalance Analysis

### Why This Dataset Has Imbalance

**Gender Column** (Recommended Target):
```
Both    → 9409  (69.6%)   ← Majority class
Female  → 2423  (17.9%)
Male    → 1680  (12.4%)   ← Minority class
```
Imbalance Ratio: **Both : Male = 5.6 : 1**

**Indicator Category Column** (Alternative Target):
```
HIV/AIDS                → 2177  (16.1%)   ← Majority
Tobacco                 →  432   (3.2%)   ← Minority
Demographics            →  504   (3.7%)
Life Expectancy...      →  544   (4.0%)
```
Imbalance Ratio: **HIV/AIDS : Tobacco ≈ 5 : 1**

> **Chosen Target: `Gender`** — because it has a clear, interpretable 3-class imbalance making it ideal for demonstrating SMOTE.

---

## 3. Why SMOTE is Needed Here

Without handling class imbalance:
- An ML classifier trained on this data will be biased toward predicting "Both"
- It will achieve high accuracy by ignoring minority classes (Male, Female)
- Precision/Recall for minority classes will be very poor
- SMOTE generates **synthetic samples** for minority classes so the model learns them equally well

---

## 4. Step-by-Step Experiment

### Step 1: Install Required Libraries

```bash
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn
```

### Step 2: Load and Explore the Dataset

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Load dataset
df = pd.read_csv('Big_Cities_Health_Data_Inventory.csv')

print("Shape:", df.shape)
print("\nColumn Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

# Visualize class imbalance in target variable
plt.figure(figsize=(8, 5))
df['Gender'].value_counts().plot(kind='bar', color=['steelblue', 'coral', 'green'])
plt.title('Class Distribution - Gender (Before SMOTE)')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('class_distribution_before.png')
plt.show()
```

### Step 3: Preprocessing

```python
from sklearn.preprocessing import LabelEncoder

# Drop rows where target is missing (none here, but good practice)
df = df.dropna(subset=['Gender', 'Value'])

# Select features for the model
# We use: Value (numeric), Indicator Category, Race/Ethnicity, Place
# (Year has mixed formats like '2003-2012' — we extract start year)

df['Year_num'] = df['Year'].str.extract(r'(\d{4})').astype(float)

# Label encode categorical columns
le_indicator  = LabelEncoder()
le_race       = LabelEncoder()
le_place      = LabelEncoder()
le_gender     = LabelEncoder()  # for target

df['Indicator_enc'] = le_indicator.fit_transform(df['Indicator Category'])
df['Race_enc']      = le_race.fit_transform(df['Race/ Ethnicity'])
df['Place_enc']     = le_place.fit_transform(df['Place'])

# Define Features (X) and Target (y)
X = df[['Value', 'Year_num', 'Indicator_enc', 'Race_enc', 'Place_enc']].copy()
y = le_gender.fit_transform(df['Gender'])  # Both=0, Female=1, Male=2

print("Class mapping:", dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_))))
print("Class distribution before SMOTE:", Counter(y))
```

### Step 4: Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")
print(f"Class distribution in training set: {Counter(y_train)}")
```

### Step 5: Apply SMOTE

```python
from imblearn.over_sampling import SMOTE

# Initialize SMOTE
# k_neighbors=5 is default — uses 5 nearest neighbors to generate synthetic samples
smote = SMOTE(random_state=42, k_neighbors=5)

# Fit and resample ONLY on training data (never on test data!)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("Class distribution BEFORE SMOTE:", Counter(y_train))
print("Class distribution AFTER  SMOTE:", Counter(y_train_smote))
print(f"\nTraining samples increased from {len(y_train)} to {len(y_train_smote)}")
```

**Expected Output:**
```
Class distribution BEFORE SMOTE: Counter({0: 7527, 1: 1938, 2: 1344})
Class distribution AFTER  SMOTE: Counter({0: 7527, 1: 7527, 2: 7527})
```

### Step 6: How SMOTE Works Internally

SMOTE generates synthetic samples by:
1. Picking a minority class sample
2. Finding its **k nearest neighbors** (default k=5) in feature space
3. Choosing one neighbor randomly
4. Creating a new point **along the line** between the sample and the neighbor:
   `synthetic = sample + λ × (neighbor - sample)`  where λ ∈ [0, 1]

This is different from simple duplication — it creates **new, plausible** data points.

### Step 7: Train Classifier — Before vs After SMOTE

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# --- Model WITHOUT SMOTE ---
clf_no_smote = RandomForestClassifier(n_estimators=100, random_state=42)
clf_no_smote.fit(X_train, y_train)
y_pred_no_smote = clf_no_smote.predict(X_test)

print("=== WITHOUT SMOTE ===")
print(classification_report(y_test, y_pred_no_smote,
      target_names=le_gender.classes_))

# --- Model WITH SMOTE ---
clf_smote = RandomForestClassifier(n_estimators=100, random_state=42)
clf_smote.fit(X_train_smote, y_train_smote)
y_pred_smote = clf_smote.predict(X_test)

print("\n=== WITH SMOTE ===")
print(classification_report(y_test, y_pred_smote,
      target_names=le_gender.classes_))
```

### Step 8: Visualize Results

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix - Without SMOTE
cm1 = confusion_matrix(y_test, y_pred_no_smote)
disp1 = ConfusionMatrixDisplay(cm1, display_labels=le_gender.classes_)
disp1.plot(ax=axes[0], colorbar=False)
axes[0].set_title('Confusion Matrix — Without SMOTE')

# Confusion Matrix - With SMOTE
cm2 = confusion_matrix(y_test, y_pred_smote)
disp2 = ConfusionMatrixDisplay(cm2, display_labels=le_gender.classes_)
disp2.plot(ax=axes[1], colorbar=False)
axes[1].set_title('Confusion Matrix — With SMOTE')

plt.tight_layout()
plt.savefig('confusion_matrix_comparison.png')
plt.show()

# Class distribution comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

counter_before = Counter(y_train)
counter_after  = Counter(y_train_smote)
labels = le_gender.classes_

axes[0].bar(labels, [counter_before[i] for i in range(3)], color=['steelblue','coral','green'])
axes[0].set_title('Class Distribution — Before SMOTE')
axes[0].set_ylabel('Count')

axes[1].bar(labels, [counter_after[i] for i in range(3)], color=['steelblue','coral','green'])
axes[1].set_title('Class Distribution — After SMOTE')

plt.tight_layout()
plt.savefig('smote_comparison.png')
plt.show()
```

### Step 9: Variants of SMOTE (Optional Exploration)

```python
from imblearn.over_sampling import SMOTENC, BorderlineSMOTE, ADASYN

# SMOTENC — for datasets with mixed categorical and numerical features
# (most suitable here since we have encoded categoricals)
smote_nc = SMOTENC(categorical_features=[2, 3, 4], random_state=42)
X_nc, y_nc = smote_nc.fit_resample(X_train, y_train)

# BorderlineSMOTE — focuses on borderline/hard-to-classify samples
bl_smote = BorderlineSMOTE(random_state=42)
X_bl, y_bl = bl_smote.fit_resample(X_train, y_train)

# ADASYN — generates more samples where density of minority class is lower
adasyn = ADASYN(random_state=42)
X_ada, y_ada = adasyn.fit_resample(X_train, y_train)
```

---

## 5. Key Parameters of SMOTE

| Parameter | Default | Description |
|---|---|---|
| `sampling_strategy` | `'auto'` | Which classes to oversample. `'minority'` = only minority class, `'not majority'` = all except majority |
| `k_neighbors` | `5` | Number of nearest neighbors used to generate synthetic samples |
| `random_state` | None | Seed for reproducibility |

---

## 6. What to Observe & Report

After running the experiment, compare these metrics **before vs after SMOTE**:

1. **Precision, Recall, F1-score** for each class (especially minority classes: Male, Female)
2. **Macro average F1** — improves with SMOTE when minority classes are better detected
3. **Confusion Matrix** — diagonal values should improve for underrepresented classes
4. **Class distribution bar charts** — to visually confirm balancing

---

## 7. Important Notes for Your Report

- **Never apply SMOTE to test data** — only to training data. Applying it to test data causes data leakage.
- SMOTE works on **continuous/numeric features**. Categorical features must be encoded first.
- Use **SMOTENC** (SMOTE for Nominal and Continuous) for better results since this dataset has several categorical features.
- SMOTE is an **oversampling** technique. Undersampling alternatives include Random Undersampling and Tomek Links.
- Too aggressive oversampling (very high `k_neighbors`) can cause overfitting.

---

## 8. Expected Results Summary

| Metric | Without SMOTE | With SMOTE |
|---|---|---|
| Accuracy | High (biased to 'Both') | Slightly lower overall |
| Male Recall | Low (~40–50%) | High (~75–90%) |
| Female Recall | Medium | Improved |
| Macro F1 | Low–Medium | Significantly Higher |

The trade-off is acceptable: SMOTE slightly lowers overall accuracy but makes the model **fairer and more useful** for minority classes.

---

*Experiment complete. Dataset: Big Cities Health Data Inventory | Technique: SMOTE | Library: imbalanced-learn*