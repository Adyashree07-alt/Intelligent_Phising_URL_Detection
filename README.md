# Intelligent Phishing URL Detection — Streamlit Deployment

This deployment uses the **best model already trained in your Jupyter Notebook**.
It does not retrain the model and does not replace the SVM / Logistic Regression /
Random Forest experiments in the notebook.

## Important input requirement

The notebook model uses the numerical feature columns from the PhiUSIIL dataset.
Some of those features describe webpage content, not just the URL string.
Therefore, a raw URL alone cannot reproduce the complete trained input vector.

The app accepts a CSV containing:
- `URL` (optional, for display)
- Every numerical feature column used to train the model

Do not fill missing feature values with invented values. The app's fitted imputer
handles missing numeric cells in the same way as the notebook, but it cannot
reconstruct website-derived features from a URL alone.

## 1. Export the trained model

1. Open `Project_Source_Code.ipynb`.
2. Run the notebook through the cell that selects `final_model`, `best_algorithm`,
   `best_approach`, and `best_row`.
3. Add/run the code in `EXPORT_MODEL_FROM_NOTEBOOK.py` as a new notebook cell.
4. Confirm that `model_bundle.joblib` was created.
5. Copy `model_bundle.joblib` into this folder, beside `app.py`.

The export cell requires the variables created by your notebook, including
`final_model`, `best_algorithm`, `best_approach`, `best_row`, `X`, `imputer`,
and the relevant scaler / selector / PCA objects.

## 2. Install packages

Open Anaconda Prompt or terminal in this folder:

```bash
pip install -r requirements.txt
```

## 3. Run Streamlit

```bash
streamlit run app.py
```

Streamlit will open the application in your browser, usually at
`http://localhost:8501`.

## 4. Prepare input CSV

Use the **Download CSV template** button in the app. Populate one or more rows
with:
- The URL
- The same numerical feature columns and definitions used by the PhiUSIIL dataset

The app checks that all expected feature columns are present and applies the
saved preprocessing and selected model.

## 5. Deploy online

For Streamlit Community Cloud:
1. Create a GitHub repository containing `app.py`, `requirements.txt`,
   and `model_bundle.joblib`.
2. Do not upload private or sensitive data.
3. In Streamlit Community Cloud, connect the repository.
4. Set the main file path to `app.py`.
5. Deploy.

The model bundle is a pickle-based joblib file. Only load model bundles that you
created and trust. Keep scikit-learn versions compatible between export and
deployment.

## Output labels

- `1` = Phishing URL
- `0` = Legitimate URL

A model prediction is not a guarantee that a website is safe.
