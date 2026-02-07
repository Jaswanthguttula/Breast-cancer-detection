import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# Optional torch imports (for the MLP model)
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

# Torch MLP definition (only if torch is available)
TorchMLP = None
if torch is not None:
    class TorchMLP(nn.Module):
        def __init__(self, input_dim: int, hidden_dims=(128, 64, 32), dropout=0.2):
            super().__init__()
            layers = []
            dims = (input_dim, *hidden_dims)
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(dims[-1], 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(1)

# Page Config
st.set_page_config(page_title="Breast Cancer Detection", page_icon="🎗️", layout="wide")


# Load Assets
@st.cache_resource
def load_assets():
    if not os.path.exists("breast_cancer_model.pkl"):
        return None, None, None, None

    saved_data = joblib.load("breast_cancer_model.pkl")

    # New torch MLP format
    if isinstance(saved_data, dict) and saved_data.get("model_type") == "torch_mlp":
        if torch is None or TorchMLP is None:
            st.error("Torch model detected but torch is not installed. Run: pip install torch")
            return None, None, None, None

        model = TorchMLP(
            input_dim=saved_data["input_dim"],
            hidden_dims=tuple(saved_data.get("hidden_dims", (128, 64, 32))),
            dropout=saved_data.get("dropout", 0.2),
        )
        model.load_state_dict(saved_data["state_dict"])
        model.eval()

        le = saved_data.get("label_encoder")
        scaler = saved_data.get("scaler")
        columns = saved_data.get("columns")
        return model, le, scaler, columns

    # Legacy sklearn format
    if isinstance(saved_data, dict) and "model" in saved_data:
        return saved_data["model"], saved_data.get("le"), None, saved_data.get("columns")

    # Fallback old pickle
    return saved_data, None, None, None


@st.cache_data
def load_data():
    if os.path.exists("breast_cancer_data.csv"):
        return pd.read_csv("breast_cancer_data.csv")
    return None


model, le, scaler, expected_columns = load_assets()
df_data = load_data()

# Header
st.title("🎗️ Breast Cancer Detection System")
st.markdown(
    "Use machine learning to predict breast mass diagnosis (Malignant/Benign) based on FNA measurements."
)

if model is None:
    st.error(
        "⚠️ Model not found! Please run `python train_model.py` to generate the model first."
    )
    st.stop()

# Sidebar
st.sidebar.header("Input Method")
input_method = st.sidebar.radio(
    "Choose how to input data:", ["Existing Patient ID", "Manual Measurements"]
)

input_df = None

if input_method == "Existing Patient ID":
    st.header("🔍 Lookup Existing Patient")
    if df_data is None:
        st.warning(
            "Data file not found. Please ensure `breast_cancer_data.csv` exists."
        )
    else:
        # ID Selection
        max_id = len(df_data) - 1
        patient_id = st.number_input(
            f"Enter Patient ID (0 - {max_id})",
            min_value=0,
            max_value=max_id,
            value=0,
            step=1,
        )

        # Helper to show actual
        row = (
            df_data.loc[df_data["id"] == patient_id]
            if "id" in df_data.columns
            else df_data.iloc[[patient_id]]
        )

        if not row.empty:
            st.write("### Patient Data Preview")
            st.dataframe(row)

            # Prepare input
            # Drop non-feature columns
            cols_to_drop = ["id", "diagnosis", "Unnamed: 32"]
            cols_to_drop = [c for c in cols_to_drop if c in row.columns]
            input_df = row.drop(columns=cols_to_drop)

            # Display Actual Diagnosis if available
            if "diagnosis" in row.columns:
                actual = row["diagnosis"].values[0]
                st.info(f"**Actual Diagnosis in Record:** {actual}")

elif input_method == "Manual Measurements":
    st.header("📝 Enter New Measurements")
    st.write("Enter the 30 features from the FNA report.")

    if expected_columns is None:
        st.error("Model column information missing. Re-train model.")
        st.stop()

    # Create 3 columns for inputs to make it compact
    col1, col2, col3 = st.columns(3)

    manual_data = {}

    # Group inputs
    with col1:
        st.subheader("Mean Values")
        for col in expected_columns:
            if "_mean" in col:
                manual_data[col] = st.number_input(f"{col}", value=0.0, format="%.4f")

    with col2:
        st.subheader("Standard Error")
        for col in expected_columns:
            if "_se" in col:
                manual_data[col] = st.number_input(f"{col}", value=0.0, format="%.4f")

    with col3:
        st.subheader("Worst Values")
        for col in expected_columns:
            if "_worst" in col:
                manual_data[col] = st.number_input(f"{col}", value=0.0, format="%.4f")

    input_df = pd.DataFrame([manual_data])

# Prediction Section
st.divider()
if st.button("🚀 Run Diagnosis", type="primary"):
    if input_df is not None:
        try:
            # Ensure order matches
            if expected_columns:
                input_df = input_df[expected_columns]

            # Torch MLP inference
            if torch is not None and isinstance(model, torch.nn.Module):
                if scaler is None:
                    st.error("Scaler missing for torch model. Re-train with train_mlp.py")
                    st.stop()
                arr = scaler.transform(input_df)
                x_t = torch.tensor(arr, dtype=torch.float32)
                with torch.no_grad():
                    logits = model(x_t)
                    probs_pos = torch.sigmoid(logits).numpy()
                preds = (probs_pos >= 0.5).astype(int)
                probs = np.stack([1 - probs_pos, probs_pos], axis=1)
            else:
                # Legacy sklearn path
                preds = model.predict(input_df)
                probs = model.predict_proba(input_df)

            pred_class = int(preds[0])  # 0 or 1
            confidence = float(probs.max() * 100)

            if le is not None:
                label = le.inverse_transform([pred_class])[0]
                class_names = list(le.classes_)
            else:
                label = "M" if pred_class == 1 else "B"
                class_names = ["B", "M"]

            # Display Result
            if label == "M":
                st.error("## Result: DETECTED (Malignant)")
                st.write(f"Confidence: **{confidence:.2f}%**")
                st.write("Recommend immediate consultation with oncologist.")
            else:
                st.success("## Result: CLEAR (Benign)")
                st.write(f"Confidence: **{confidence:.2f}%**")
                st.write("Routine monitoring recommended.")

            # Chart
            st.bar_chart(pd.DataFrame(probs, columns=class_names).T)

        except Exception as e:
            st.error(f"Prediction Error: {str(e)}")
    else:
        st.warning("No input data provided.")
