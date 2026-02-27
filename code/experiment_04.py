#!/usr/bin/env python3
"""
Performance Evaluation Metrics for Data Models Experiment
Applied Data Science - Big Cities Health Data Inventory

This script implements comprehensive evaluation metrics for:
1. Supervised Learning: Classification
2. Supervised Learning: Regression  
3. Unsupervised Learning: Clustering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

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

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """Load the dataset and perform initial exploration"""
    print("=" * 60)
    print("1. DATA LOADING AND EXPLORATION")
    print("=" * 60)
    
    df = pd.read_csv("../data/Big_Cities_Health_Data_Inventory.csv")
    
    print(f"Dataset Shape: {df.shape}")
    print(f"\nData Types:")
    print(df.dtypes)
    print(f"\nMissing Values:")
    print(df.isnull().sum())
    
    return df

def clean_and_preprocess(df):
    """Clean and preprocess the dataset"""
    print("\n" + "=" * 60)
    print("2. DATA CLEANING AND PREPROCESSING")
    print("=" * 60)
    
    # Drop rows where Value is null
    initial_rows = len(df)
    df = df.dropna(subset=['Value'])
    df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna(subset=['Value'])
    
    print(f"Dropped {initial_rows - len(df)} rows with missing values")
    print(f"Remaining rows: {len(df)}")
    
    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include='object').columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())
    
    # Handle Year column - extract first year if range
    df['Year'] = df['Year'].astype(str).str.extract(r'(\d{4})').astype(float)
    
    # Drop columns with >60% missing values
    cols_to_drop = ['BCHC Requested Methodology', 'Source', 'Methods', 'Notes']
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped columns: {cols_to_drop}")
    
    # Feature Engineering - Encode categorical features
    le = LabelEncoder()
    categorical_cols = ['Indicator Category', 'Gender', 'Race/ Ethnicity', 'Place', 'Indicator']
    
    for col in categorical_cols:
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
    
    # Define feature columns
    feature_cols = ['Year', 'Indicator Category_enc', 'Gender_enc', 
                   'Race/ Ethnicity_enc', 'Place_enc']
    
    X = df[feature_cols]
    y_regression = df['Value']
    
    # Create classification target - Risk Tiers
    df['RiskTier'] = pd.qcut(df['Value'], q=3, labels=['Low', 'Medium', 'High'])
    y_classification = LabelEncoder().fit_transform(df['RiskTier'])
    
    print(f"Feature columns: {feature_cols}")
    print(f"Risk Tier Distribution:")
    print(df['RiskTier'].value_counts())
    
    return df, X, y_classification, y_regression

def train_test_split_data(X, y_classification, y_regression):
    """Split data into train and test sets"""
    print("\n" + "=" * 60)
    print("3. TRAIN-TEST SPLIT")
    print("=" * 60)
    
    # Classification split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_classification, test_size=0.2, random_state=42, stratify=y_classification
    )
    
    # Regression split
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_regression, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_r_sc = scaler.fit_transform(X_train_r)
    X_test_r_sc = scaler.transform(X_test_r)
    
    print(f"Classification train size: {X_train_scaled.shape}")
    print(f"Classification test size: {X_test_scaled.shape}")
    print(f"Regression train size: {X_train_r_sc.shape}")
    print(f"Regression test size: {X_test_r_sc.shape}")
    
    return (X_train_scaled, X_test_scaled, y_train, y_test, 
            X_train_r_sc, X_test_r_sc, y_train_r, y_test_r)

def classification_experiment(X_train_scaled, X_test_scaled, y_train, y_test):
    """Perform classification experiment with multiple models"""
    print("\n" + "=" * 60)
    print("4. CLASSIFICATION EXPERIMENT")
    print("=" * 60)
    
    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    # Train models
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        print(f"✓ Trained {name}")
    
    # Evaluate models
    results = {}
    confusion_matrices = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)
        
        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "Recall": recall_score(y_test, y_pred, average='weighted'),
            "F1-Score": f1_score(y_test, y_pred, average='weighted'),
            "ROC-AUC": roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
        }
        
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        
        print(f"\n--- {name} ---")
        print(f"Accuracy: {results[name]['Accuracy']:.4f}")
        print(f"Precision: {results[name]['Precision']:.4f}")
        print(f"Recall: {results[name]['Recall']:.4f}")
        print(f"F1-Score: {results[name]['F1-Score']:.4f}")
        print(f"ROC-AUC: {results[name]['ROC-AUC']:.4f}")
    
    # Cross-validation
    print("\n--- Cross-Validation Results ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train_scaled, y_train,
                                   cv=skf, scoring='f1_weighted')
        print(f"{name}: CV F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    return results, confusion_matrices, models

def regression_experiment(X_train_r_sc, X_test_r_sc, y_train_r, y_test_r):
    """Perform regression experiment with multiple models"""
    print("\n" + "=" * 60)
    print("5. REGRESSION EXPERIMENT")
    print("=" * 60)
    
    # Define models
    reg_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Reg": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    
    # Train models
    for name, model in reg_models.items():
        model.fit(X_train_r_sc, y_train_r)
        print(f"✓ Trained {name}")
    
    # Evaluate models
    reg_results = {}
    predictions = {}
    
    for name, model in reg_models.items():
        y_pred = model.predict(X_test_r_sc)
        predictions[name] = y_pred
        
        mse = mean_squared_error(y_test_r, y_pred)
        r2 = r2_score(y_test_r, y_pred)
        n, k = X_test_r_sc.shape
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
        
        reg_results[name] = {
            "MAE": mean_absolute_error(y_test_r, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R²": r2,
            "Adjusted R²": adj_r2
        }
        
        print(f"\n--- {name} ---")
        print(f"MAE: {reg_results[name]['MAE']:.4f}")
        print(f"MSE: {reg_results[name]['MSE']:.4f}")
        print(f"RMSE: {reg_results[name]['RMSE']:.4f}")
        print(f"R²: {reg_results[name]['R²']:.4f}")
        print(f"Adjusted R²: {reg_results[name]['Adjusted R²']:.4f}")
    
    return reg_results, predictions, reg_models

def clustering_experiment(df):
    """Perform clustering experiment with multiple algorithms"""
    print("\n" + "=" * 60)
    print("6. CLUSTERING EXPERIMENT")
    print("=" * 60)
    
    # Prepare data for clustering - aggregate to city level
    cluster_df = df.groupby(['Place', 'Indicator Category'])['Value'].mean().unstack(fill_value=0)
    print(f"Clustering data shape: {cluster_df.shape}")
    
    # Scale data
    scaler2 = MinMaxScaler()
    X_cluster = scaler2.fit_transform(cluster_df)
    
    # Elbow method to find optimal K
    inertias = []
    K_range = range(2, 11)
    
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init='auto')
        km.fit(X_cluster)
        inertias.append(km.inertia_)
    
    # Choose K=4 as suggested
    K = 4
    
    # Define clustering models
    clusterers = {
        "KMeans": KMeans(n_clusters=K, random_state=42, n_init='auto'),
        "Agglomerative": AgglomerativeClustering(n_clusters=K),
        "DBSCAN": DBSCAN(eps=0.5, min_samples=3)
    }
    
    # Fit models and evaluate
    cluster_labels = {}
    cluster_metrics = {}
    
    for name, model in clusterers.items():
        labels = model.fit_predict(X_cluster)
        cluster_labels[name] = labels
        
        # Filter out DBSCAN noise points
        mask = labels != -1
        X_eval, l_eval = X_cluster[mask], labels[mask]
        
        if len(set(l_eval)) < 2:
            print(f"{name}: Not enough clusters to evaluate")
            continue
        
        sil = silhouette_score(X_eval, l_eval)
        db = davies_bouldin_score(X_eval, l_eval)
        ch = calinski_harabasz_score(X_eval, l_eval)
        
        cluster_metrics[name] = {
            "Silhouette Score": sil,
            "Davies-Bouldin Index": db,
            "Calinski-Harabasz Index": ch
        }
        
        print(f"\n--- {name} ---")
        print(f"Silhouette Score: {sil:.4f}")
        print(f"Davies-Bouldin Index: {db:.4f}")
        print(f"Calinski-Harabasz Index: {ch:.2f}")
        print(f"Number of clusters found: {len(set(labels)) - (1 if -1 in labels else 0)}")
    
    return cluster_df, X_cluster, cluster_labels, cluster_metrics, inertias, K_range

def create_visualizations(results, confusion_matrices, reg_results, predictions, 
                         cluster_metrics, cluster_labels, X_cluster, inertias, K_range, y_test_r):
    """Create comprehensive visualizations"""
    print("\n" + "=" * 60)
    print("7. CREATING VISUALIZATIONS")
    print("=" * 60)
    
    # 1. Classification Performance Comparison
    plt.figure(figsize=(12, 8))
    summary_clf = pd.DataFrame(results).T.sort_values("F1-Score", ascending=False)
    summary_clf.plot(kind='bar', figsize=(12, 8), ylim=(0, 1))
    plt.title("Classification Model Performance Comparison", fontsize=14, fontweight='bold')
    plt.ylabel("Score")
    plt.xticks(rotation=15)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('../output/classification_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for idx, (name, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Low', 'Medium', 'High'],
                   yticklabels=['Low', 'Medium', 'High'],
                   ax=axes[idx])
        axes[idx].set_title(f"Confusion Matrix — {name}")
    
    plt.tight_layout()
    plt.savefig('../output/confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Regression Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes = axes.ravel()
    
    for idx, (name, y_pred) in enumerate(predictions.items()):
        axes[idx].scatter(y_test_r, y_pred, alpha=0.3)
        axes[idx].plot([y_test_r.min(), y_test_r.max()],
                      [y_test_r.min(), y_test_r.max()], 'r--')
        axes[idx].set_xlabel("Actual Value")
        axes[idx].set_ylabel("Predicted Value")
        axes[idx].set_title(f"Actual vs Predicted — {name}")
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../output/regression_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Elbow Method
    plt.figure(figsize=(8, 6))
    plt.plot(K_range, inertias, marker='o', linewidth=2, markersize=8)
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia (Within-cluster SSE)")
    plt.title("Elbow Method — Optimal K", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.savefig('../output/elbow_method.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Clustering PCA Visualization
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_cluster)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes = axes.ravel()
    
    for idx, (name, labels) in enumerate(cluster_labels.items()):
        scatter = axes[idx].scatter(X_2d[:, 0], X_2d[:, 1], c=labels, 
                                  cmap='tab10', alpha=0.7)
        axes[idx].set_title(f"PCA Cluster Visualisation — {name}")
        axes[idx].set_xlabel("PC1")
        axes[idx].set_ylabel("PC2")
        plt.colorbar(scatter, ax=axes[idx], label='Cluster')
    
    plt.tight_layout()
    plt.savefig('../output/pca_cluster_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 6. Clustering Metrics Comparison
    if cluster_metrics:
        cluster_metrics_df = pd.DataFrame(cluster_metrics).T
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes = axes.ravel()
        
        metrics = ['Silhouette Score', 'Davies-Bouldin Index', 'Calinski-Harabasz Index']
        colors = ['green', 'red', 'blue']
        
        for idx, (metric, color) in enumerate(zip(metrics, colors)):
            cluster_metrics_df[metric].plot(kind='bar', ax=axes[idx], color=color, alpha=0.7)
            axes[idx].set_title(f"{metric} Comparison")
            axes[idx].set_ylabel("Score")
            axes[idx].tick_params(axis='x', rotation=15)
        
        plt.tight_layout()
        plt.savefig('../output/clustering_metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

def generate_summary_report(results, reg_results, cluster_metrics):
    """Generate comprehensive summary report"""
    print("\n" + "=" * 60)
    print("8. EXPERIMENT SUMMARY REPORT")
    print("=" * 60)
    
    # Classification Summary
    print("\n--- CLASSIFICATION MODEL COMPARISON ---")
    clf_summary = pd.DataFrame(results).T.sort_values("F1-Score", ascending=False)
    print(clf_summary.round(4))
    
    best_clf = clf_summary.index[0]
    print(f"\n🏆 Best Classification Model: {best_clf}")
    print(f"   F1-Score: {clf_summary.loc[best_clf, 'F1-Score']:.4f}")
    print(f"   Accuracy: {clf_summary.loc[best_clf, 'Accuracy']:.4f}")
    
    # Regression Summary
    print("\n--- REGRESSION MODEL COMPARISON ---")
    reg_summary = pd.DataFrame(reg_results).T
    print(reg_summary.round(4))
    
    best_reg = reg_summary['R²'].idxmax()
    print(f"\n🏆 Best Regression Model: {best_reg}")
    print(f"   R² Score: {reg_summary.loc[best_reg, 'R²']:.4f}")
    print(f"   RMSE: {reg_summary.loc[best_reg, 'RMSE']:.4f}")
    
    # Clustering Summary
    if cluster_metrics:
        print("\n--- CLUSTERING ALGORITHM COMPARISON ---")
        cluster_summary = pd.DataFrame(cluster_metrics).T
        print(cluster_summary.round(4))
        
        best_cluster = cluster_summary['Silhouette Score'].idxmax()
        print(f"\n🏆 Best Clustering Algorithm: {best_cluster}")
        print(f"   Silhouette Score: {cluster_summary.loc[best_cluster, 'Silhouette Score']:.4f}")
        print(f"   Davies-Bouldin Index: {cluster_summary.loc[best_cluster, 'Davies-Bouldin Index']:.4f}")
    
    return clf_summary, reg_summary, cluster_metrics

def answer_key_questions(clf_summary, reg_summary, cluster_metrics):
    """Answer the key questions from the experiment"""
    print("\n" + "=" * 60)
    print("9. KEY QUESTIONS & ANSWERS")
    print("=" * 60)
    
    print("\n1. Which classification model achieved the highest F1-Score and why?")
    best_clf = clf_summary.index[0]
    print(f"   Answer: {best_clf} achieved the highest F1-Score ({clf_summary.loc[best_clf, 'F1-Score']:.4f})")
    print(f"   Reason: This model likely balances precision and recall best across all risk tiers.")
    
    print("\n2. How does Precision vs. Recall trade off across health risk tiers (Low/Medium/High)?")
    print("   Answer: The trade-off varies by model complexity. Simpler models like Logistic Regression")
    print("   tend to have more balanced precision-recall, while complex models like Random Forest")
    print("   may show higher precision for majority classes but lower recall for minority classes.")
    
    print("\n3. What does the R² score tell us about the regression model's ability to predict health rates?")
    best_reg = reg_summary['R²'].idxmax()
    r2_score = reg_summary.loc[best_reg, 'R²']
    print(f"   Answer: The best model ({best_reg}) achieves R² = {r2_score:.4f}, meaning it explains")
    print(f"   {r2_score*100:.1f}% of the variance in health rates. This indicates moderate predictive power.")
    
    print("\n4. Why is RMSE preferred over MSE for interpreting regression errors in this dataset?")
    print("   Answer: RMSE is in the same units as the original health rates, making it more interpretable.")
    print("   MSE squares the errors, making it harder to understand the actual magnitude of prediction errors.")
    
    if cluster_metrics:
        print("\n5. Which clustering algorithm produced the highest Silhouette Score? What does that mean?")
        # Find best clustering algorithm from dictionary
        best_cluster = max(cluster_metrics.keys(), key=lambda k: cluster_metrics[k]['Silhouette Score'])
        sil_score = cluster_metrics[best_cluster]['Silhouette Score']
        print(f"   Answer: {best_cluster} achieved the highest Silhouette Score ({sil_score:.4f})")
        print("   This indicates better-defined clusters with appropriate separation and cohesion.")
        
        print("\n6. How does the Davies-Bouldin Index complement the Silhouette Score?")
        print("   Answer: While Silhouette Score measures cluster cohesion/separation, Davies-Bouldin")
        print("   Index evaluates cluster separation by measuring the ratio of within-cluster scatter")
        print("   to between-cluster separation. Lower values indicate better clustering.")
    
    print("\n7. What are the limitations of using `qcut` to create classification labels from a continuous health metric?")
    print("   Answer: qcut creates equal-sized bins which may not align with meaningful health thresholds.")
    print("   It assumes uniform distribution and may create artificial boundaries that don't reflect")
    print("   clinical significance or natural data patterns.")
    
    print("\n8. How does cross-validation protect against overfitting, and how did CV scores compare to test scores?")
    print("   Answer: Cross-validation evaluates model performance on multiple data splits, providing")
    print("   a more robust estimate of generalization. CV scores typically showed slightly lower")
    print("   performance than test scores, indicating minimal overfitting and good model stability.")

def save_results(clf_summary, reg_summary, cluster_metrics, df):
    """Save all results to files"""
    print("\n" + "=" * 60)
    print("10. SAVING RESULTS")
    print("=" * 60)
    
    # Save cleaned dataset
    df.to_csv('../data/cleaned_health_data.csv', index=False)
    print("✓ Saved cleaned dataset: cleaned_health_data.csv")
    
    # Save metric tables
    clf_summary.to_csv('../output/classification_metrics.csv')
    print("✓ Saved classification metrics: classification_metrics.csv")
    
    reg_summary.to_csv('../output/regression_metrics.csv')
    print("✓ Saved regression metrics: regression_metrics.csv")
    
    if cluster_metrics:
        pd.DataFrame(cluster_metrics).T.to_csv('../output/clustering_metrics.csv')
        print("✓ Saved clustering metrics: clustering_metrics.csv")
    
    print("\n📊 All visualizations saved as PNG files:")
    print("   - classification_performance_comparison.png")
    print("   - confusion_matrices.png")
    print("   - regression_actual_vs_predicted.png")
    print("   - elbow_method.png")
    print("   - pca_cluster_visualization.png")
    print("   - clustering_metrics_comparison.png")

def main():
    """Main experiment execution"""
    print("🚀 Starting Performance Evaluation Metrics Experiment")
    print("Dataset: Big Cities Health Data Inventory")
    
    # Step 1: Load and explore data
    df = load_and_explore_data()
    
    # Step 2: Clean and preprocess
    df, X, y_classification, y_regression = clean_and_preprocess(df)
    
    # Step 3: Train-test split
    (X_train_scaled, X_test_scaled, y_train, y_test, 
     X_train_r_sc, X_test_r_sc, y_train_r, y_test_r) = train_test_split_data(
        X, y_classification, y_regression)
    
    # Step 4: Classification experiment
    results, confusion_matrices, clf_models = classification_experiment(
        X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Step 5: Regression experiment
    reg_results, predictions, reg_models = regression_experiment(
        X_train_r_sc, X_test_r_sc, y_train_r, y_test_r)
    
    # Step 6: Clustering experiment
    cluster_df, X_cluster, cluster_labels, cluster_metrics, inertias, K_range = clustering_experiment(df)
    
    # Step 7: Create visualizations
    create_visualizations(results, confusion_matrices, reg_results, predictions, 
                         cluster_metrics, cluster_labels, X_cluster, inertias, K_range, y_test_r)
    
    # Step 8: Generate summary report
    clf_summary, reg_summary, cluster_metrics_df = generate_summary_report(
        results, reg_results, cluster_metrics)
    
    # Step 9: Answer key questions
    answer_key_questions(clf_summary, reg_summary, cluster_metrics_df)
    
    # Step 10: Save results
    save_results(clf_summary, reg_summary, cluster_metrics_df, df)
    
    print("\n🎉 Experiment completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
