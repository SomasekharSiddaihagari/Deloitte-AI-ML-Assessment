# ─────────────────────────────────────────────────────────────
# Deloitte Graduate Hiring – AI & Machine Learning Assessment
# Author  : Somu
# Date    : March 2026
# Description: End-to-end ML pipeline covering EDA, preprocessing,
#              classification, regression, prediction & clustering.
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    mean_squared_error, r2_score
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# TASK 1 – Data Loading & Exploration (EDA)
# ─────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("TASK 1: Data Loading & Exploratory Data Analysis (EDA)")
print("-" * 60)

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target
df["species"] = df["target"].map({0: "Setosa", 1: "Versicolor", 2: "Virginica"})

print("\nDataset: Iris (Classification)")
print(f"   Shape       : {df.shape}")
print(f"   Features    : {list(iris.feature_names)}")
print(f"   Classes     : {list(iris.target_names)}")
print(f"   Missing vals: {df.isnull().sum().sum()}")

print("\nStatistical Summary:")
print(df.describe().round(2).to_string())

print("\nClass Distribution:")
print(df["species"].value_counts().to_string())

print("\nFeature Correlations (with target):")
print(df.corr(numeric_only=True)["target"].drop("target").round(3).to_string())

# ─────────────────────────────────────────────────────────────
# TASK 2 – Data Preprocessing
# ─────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("TASK 2: Data Preprocessing")
print("-" * 60)

np.random.seed(42)
raw_data = pd.DataFrame({
    "age":       [22, 25, np.nan, 28, 35, 22, 40, np.nan, 30, 26],
    "income":    [30000, 45000, 50000, np.nan, 80000, 30000, 90000, 60000, np.nan, 42000],
    "education": ["BSc", "BTech", "BTech", "MSc", "PhD", "BSc", "PhD", "BTech", "MSc", "BTech"],
    "hired":     [0, 1, 1, 1, 1, 0, 1, 1, 0, 1]
})

print("\nRaw Dataset:")
print(raw_data.to_string())

raw_data["age"].fillna(raw_data["age"].median(), inplace=True)
raw_data["income"].fillna(raw_data["income"].mean(), inplace=True)
print("\nMissing values handled (age -> median, income -> mean)")

le = LabelEncoder()
raw_data["education_encoded"] = le.fit_transform(raw_data["education"])
print(f"LabelEncoded 'education': {dict(zip(le.classes_, le.transform(le.classes_)))}")

scaler = StandardScaler()
raw_data[["age_scaled", "income_scaled"]] = scaler.fit_transform(raw_data[["age", "income"]])
print("StandardScaler applied to numeric features")

print("\nPreprocessed Dataset (first 5 rows):")
print(raw_data[["age_scaled", "income_scaled", "education_encoded", "hired"]].head().to_string())

# ─────────────────────────────────────────────────────────────
# TASK 3 – Classification Models
# ─────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("TASK 3: Classification Models")
print("-" * 60)

X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train)
X_test_sc  = sc.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=200, random_state=42)
lr.fit(X_train_sc, y_train)
lr_pred = lr.predict(X_test_sc)
lr_acc  = accuracy_score(y_test, lr_pred)
lr_cv   = cross_val_score(lr, X_train_sc, y_train, cv=5).mean()

print("\nLogistic Regression")
print(f"   Test Accuracy : {lr_acc * 100:.2f}%")
print(f"   CV Accuracy   : {lr_cv * 100:.2f}%")
print("\n   Classification Report:")
print(classification_report(y_test, lr_pred, target_names=iris.target_names))

# Decision Tree
dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc  = accuracy_score(y_test, dt_pred)

print("Decision Tree Classifier")
print(f"   Test Accuracy : {dt_acc * 100:.2f}%")
print(f"   Max Depth     : 4")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Classifier")
print(f"   Test Accuracy : {rf_acc * 100:.2f}%")
print(f"   n_estimators  : 100")

print("\nFeature Importances (Random Forest):")
for name, imp in zip(iris.feature_names, rf.feature_importances_):
    print(f"   {name:<30} {imp:.4f}")

print("\nConfusion Matrix (Random Forest):")
cm = confusion_matrix(y_test, rf_pred)
print(pd.DataFrame(cm, index=iris.target_names, columns=iris.target_names).to_string())

print("\nModel Comparison:")
print(f"   {'Model':<25} {'Accuracy':>10}")
print(f"   {'-'*35}")
print(f"   {'Logistic Regression':<25} {lr_acc*100:>9.2f}%")
print(f"   {'Decision Tree':<25} {dt_acc*100:>9.2f}%")
print(f"   {'Random Forest':<25} {rf_acc*100:>9.2f}%")

# ─────────────────────────────────────────────────────────────
# TASK 4 – Regression Model
# ─────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("TASK 4: Regression Model - Predicting Diabetes Progression")
print("-" * 60)

diabetes = load_diabetes()
Xr = diabetes.data
yr = diabetes.target

Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.25, random_state=42)

sc2 = StandardScaler()
Xr_train_sc = sc2.fit_transform(Xr_train)
Xr_test_sc  = sc2.transform(Xr_test)

lin_reg = LinearRegression()
lin_reg.fit(Xr_train_sc, yr_train)
yr_pred = lin_reg.predict(Xr_test_sc)

mse  = mean_squared_error(yr_test, yr_pred)
rmse = np.sqrt(mse)
r2   = r2_score(yr_test, yr_pred)

print(f"\nLinear Regression (Diabetes Dataset)")
print(f"   Dataset Shape : {Xr.shape}")
print(f"   Features      : {list(diabetes.feature_names)}")
print(f"   MSE           : {mse:.2f}")
print(f"   RMSE          : {rmse:.2f}")
print(f"   R2 Score      : {r2:.4f}")
print(f"   Interpretation: Model explains {r2*100:.1f}% of variance in target")

print("\nSample Predictions vs Actual (first 10):")
print(f"   {'Actual':>10} {'Predicted':>12} {'Error':>10}")
print(f"   {'-'*34}")
for act, pred in zip(yr_test[:10], yr_pred[:10]):
    print(f"   {act:>10.1f} {pred:>12.1f} {abs(act-pred):>10.1f}")

# ─────────────────────────────────────────────────────────────
# TASK 5 – Prediction System
# ─────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("TASK 5: Prediction System - Classify a New Flower Sample")
print("-" * 60)

new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])
new_scaled  = sc.transform(new_sample)
prediction  = rf.predict(new_scaled)[0]
probability = rf.predict_proba(new_scaled)[0]

print(f"\nInput Features: sepal_len=5.1, sepal_wid=3.5, petal_len=1.4, petal_wid=0.2")
print(f"\nPredicted Class : {iris.target_names[prediction].upper()}")
print(f"\nPrediction Probabilities:")
for name, prob in zip(iris.target_names, probability):
    print(f"   {name:<12} {prob:.4f}")

# ─────────────────────────────────────────────────────────────
# TASK 6 – K-Means Clustering
# ─────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("TASK 6: K-Means Clustering (Unsupervised Learning)")
print("-" * 60)

from sklearn.cluster import KMeans
from scipy.stats import mode

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(iris.data)
cluster_labels = kmeans.labels_

cluster_map = {}
for cluster_id in range(3):
    mask = cluster_labels == cluster_id
    majority = mode(iris.target[mask], keepdims=True).mode[0]
    cluster_map[cluster_id] = iris.target_names[majority]

mapped = np.array([cluster_map[c] for c in cluster_labels])
cluster_acc = np.mean(mapped == np.array([iris.target_names[t] for t in iris.target]))

print(f"\nK-Means Clustering (k=3)")
print(f"   Cluster Mapping : {cluster_map}")
print(f"   Cluster Accuracy: {cluster_acc * 100:.2f}%")

print("\nCluster Centres:")
for i, centre in enumerate(kmeans.cluster_centers_):
    print(f"   Cluster {i} ({cluster_map[i]:<12}): {[f'{v:.2f}' for v in centre]}")

# ─────────────────────────────────────────────────────────────
# summary
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ASSESSMENT SUMMARY")
print("=" * 60)
print(f"  Task 1 - EDA                    : Completed")
print(f"  Task 2 - Data Preprocessing     : Completed")
print(f"  Task 3 - Classification Models")
print(f"           Logistic Regression     : {lr_acc*100:.2f}%")
print(f"           Decision Tree           : {dt_acc*100:.2f}%")
print(f"           Random Forest           : {rf_acc*100:.2f}%")
print(f"  Task 4 - Linear Regression      : R2={r2:.4f}, RMSE={rmse:.2f}")
print(f"  Task 5 - Prediction System      : Completed")
print(f"  Task 6 - K-Means Clustering     : {cluster_acc*100:.2f}% cluster accuracy")
print("=" * 60)
