import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/Placement_Data_Full_Class.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# DATA CLEANING
# ==========================================

# Salary only exists for placed students
# and is not useful for prediction

df.drop("salary", axis=1, inplace=True)
df.drop("sl_no", axis=1, inplace=True)

# ==========================================
# TARGET ENCODING
# ==========================================

df["status"] = df["status"].map({
    "Placed": 1,
    "Not Placed": 0
})

# ==========================================
# ONE HOT ENCODING
# ==========================================

categorical_columns = [
    "gender",
    "ssc_b",
    "hsc_b",
    "hsc_s",
    "degree_t",
    "workex",
    "specialisation"
]

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True
)

# ==========================================
# FEATURES / TARGET
# ==========================================

X = df.drop("status", axis=1)
y = df["status"]

print("\nClass Distribution:")
print(y.value_counts())

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=8,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)

# ==========================================
# TRAIN
# ==========================================

model.fit(X_train, y_train)

# ==========================================
# PREDICT
# ==========================================

predictions = model.predict(X_test)

# ==========================================
# EVALUATION
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n================================")
print("TEST ACCURACY")
print("================================")
print(f"{accuracy:.4f}")

print("\n================================")
print("CONFUSION MATRIX")
print("================================")
print(confusion_matrix(
    y_test,
    predictions
))

print("\n================================")
print("CLASSIFICATION REPORT")
print("================================")
print(classification_report(
    y_test,
    predictions
))

# ==========================================
# CROSS VALIDATION
# ==========================================

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5
)

print("\n================================")
print("CROSS VALIDATION")
print("================================")
print(cv_scores)

print("\nMean CV Accuracy:")
print(cv_scores.mean())

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Features:")
print(importance_df.head(10))

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"][:10],
    importance_df["Importance"][:10]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Important Features")

plt.tight_layout()

plt.savefig("feature_importance.png")

print("\nFeature importance chart saved.")

# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(
    model,
    open("model.pkl", "wb")
)

pickle.dump(
    list(X.columns),
    open("feature_columns.pkl", "wb")
)

print("\n================================")
print("MODEL SAVED SUCCESSFULLY")
print("================================")