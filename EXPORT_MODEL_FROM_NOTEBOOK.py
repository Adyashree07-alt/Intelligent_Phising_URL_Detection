# Run this cell AFTER all model-training and comparison cells have completed.
# It exports the exact best model and the preprocessing objects required by Streamlit.

import joblib
import pandas as pd

# Build the feature-name list in the same order used during training.
deployment_bundle = {
    "model": final_model,
    "algorithm": best_algorithm,
    "approach": best_approach,
    "feature_columns": X.columns.tolist(),
    "imputer": imputer,
    "metrics": {
        "accuracy": float(best_row["Accuracy"]),
        "precision": float(best_row["Precision"]),
        "recall": float(best_row["Recall"]),
        "f1_score": float(best_row["F1-score"])
    }
}

# Include only the transformations required by the selected approach.
if best_approach == "Original Features":
    if best_algorithm in ["SVM", "Logistic Regression"]:
        deployment_bundle["scaler"] = scaler

elif best_approach == "Feature Selection":
    deployment_bundle["selector"] = selector
    if best_algorithm in ["SVM", "Logistic Regression"]:
        deployment_bundle["selected_scaler"] = selected_scaler

elif best_approach == "PCA":
    deployment_bundle["scaler"] = scaler
    deployment_bundle["pca"] = pca

joblib.dump(deployment_bundle, "model_bundle.joblib")

print("Model exported successfully: model_bundle.joblib")
print("Algorithm:", best_algorithm)
print("Approach:", best_approach)
print("Number of required features:", len(X.columns))
