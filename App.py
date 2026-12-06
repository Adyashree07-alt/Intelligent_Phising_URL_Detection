import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Intelligent Phishing URL Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Intelligent Phishing URL Detection")
st.write(
    "Deploying the trained PhiUSIIL phishing URL classification model. "
    "Upload URL records with the same numerical features used during training."
)

BUNDLE_PATH = Path(__file__).parent / "model_bundle.joblib"

@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)

bundle = load_bundle()

if bundle is None:
    st.error(
        "Model bundle not found. Run the export cell in your Jupyter Notebook "
        "and place model_bundle.joblib in this app folder."
    )
    st.stop()

model = bundle["model"]
algorithm = bundle["algorithm"]
approach = bundle["approach"]
feature_columns = bundle["feature_columns"]
imputer = bundle["imputer"]
scaler = bundle.get("scaler")
selector = bundle.get("selector")
selected_scaler = bundle.get("selected_scaler")
pca = bundle.get("pca")
metrics = bundle.get("metrics", {})

st.success(f"Loaded model: {algorithm} | Approach: {approach}")

with st.expander("Model information", expanded=True):
    st.write(f"**Algorithm:** {algorithm}")
    st.write(f"**Training approach:** {approach}")
    st.write(f"**Required numerical features:** {len(feature_columns)}")
    if metrics:
        st.json(metrics)

st.warning(
    "Important: This trained model expects the numerical dataset features "
    "used during training. A URL string by itself is not enough to recreate "
    "all 50 PhiUSIIL features, because some features describe webpage content. "
    "Do not enter made-up feature values."
)

def prepare_features(raw_df):
    missing = [c for c in feature_columns if c not in raw_df.columns]
    if missing:
        raise ValueError(
            "The uploaded file is missing required feature columns: "
            + ", ".join(missing)
        )

    X = raw_df[feature_columns].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    X_imputed = imputer.transform(X)

    if approach == "Original Features":
        if algorithm in ["SVM", "Logistic Regression"]:
            return scaler.transform(X_imputed)
        return X_imputed

    if approach == "Feature Selection":
        X_selected = selector.transform(X_imputed)
        if algorithm in ["SVM", "Logistic Regression"]:
            return selected_scaler.transform(X_selected)
        return X_selected

    if approach == "PCA":
        X_scaled = scaler.transform(X_imputed)
        return pca.transform(X_scaled)

    raise ValueError(f"Unknown model approach: {approach}")

def show_predictions(raw_df):
    transformed = prepare_features(raw_df)
    predictions = model.predict(transformed)

    output = pd.DataFrame()
    if "URL" in raw_df.columns:
        output["URL"] = raw_df["URL"].astype(str)
    else:
        output["Record"] = np.arange(1, len(raw_df) + 1)

    output["Prediction"] = np.where(
        predictions == 1, "Phishing URL", "Legitimate URL"
    )
    output["Class"] = predictions

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(transformed)
        # Class 1 is phishing under the assignment's label convention.
        class_positions = list(model.classes_)
        if 1 in class_positions:
            phishing_position = class_positions.index(1)
            output["Phishing probability (%)"] = (
                probabilities[:, phishing_position] * 100
            ).round(2)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(transformed)
        output["Model decision score"] = np.asarray(scores).round(4)

    return output

st.header("Test URL records")
st.write(
    "Upload a CSV containing the URL column (optional) and all required "
    "numerical feature columns. The feature names must match the training dataset."
)

template = pd.DataFrame(columns=["URL"] + feature_columns)
st.download_button(
    "Download CSV template",
    data=template.to_csv(index=False).encode("utf-8"),
    file_name="phishing_url_feature_template.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Upload a feature CSV",
    type=["csv","xls"]
)

if uploaded_file is not None:
    try:
        input_df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded records")
        st.dataframe(input_df.head(10), use_container_width=True)

        if st.button("Predict URL classification", type="primary"):
            results = show_predictions(input_df)
            st.subheader("Prediction results")
            st.dataframe(results, use_container_width=True)

            st.download_button(
                "Download predictions",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="phishing_url_predictions.csv",
                mime="text/csv"
            )
    except Exception as exc:
        st.error(f"Could not process the uploaded file: {exc}")

st.caption(
    "This application reports the model's classification, not a guarantee "
    "that a website is safe. Verify suspicious links using trusted security tools."
)
