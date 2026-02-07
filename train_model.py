import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

print("Loading data...")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# Rename to match our conventions
new_cols = {}
for col in df.columns:
    parts = col.split()
    if parts[0] == "mean":
        new_cols[col] = f"{parts[1]}_mean"
    elif parts[0] == "worst":
        new_cols[col] = f"{parts[1]}_worst"
    elif parts[1] == "error":
        new_cols[col] = f"{parts[0]}_se"
    else:
        new_cols[col] = col
df = df.rename(columns=new_cols)

# Add target
target_map = {0: "M", 1: "B"}
df["diagnosis"] = [target_map[t] for t in data.target]

target_col = "diagnosis"
X = df.drop(columns=[target_col])
y = df[target_col]

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"Classes: {le.classes_}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Train
print("Training model...")
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
clf.fit(X_train, y_train)

# Evaluate
score = clf.score(X_test, y_test)
print(f"Model Accuracy: {score:.2%}")

# Save Model
model_filename = "breast_cancer_model.pkl"
joblib.dump({"model": clf, "le": le, "columns": X.columns.tolist()}, model_filename)
print(f"Model saved to {model_filename}")

# Save Data for Lookup
data_filename = "breast_cancer_data.csv"
df.to_csv(data_filename, index_label="id")
print(f"Data saved to {data_filename}")
