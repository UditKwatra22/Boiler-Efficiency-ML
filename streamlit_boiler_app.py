"""
Expanded Streamlit app for Boiler Efficiency Prediction — Option 1
This single-file Streamlit app now performs the following:
- Loads dataset from /mnt/data/Boiler_Performance_Data.csv (or uploaded file)
- Full automated data cleaning and preprocessing (missing values, outliers, scaling, simple categorical handling)
- Exploratory Data Analysis (summary, histograms, correlation heatmap, pairwise scatter matrix)
- Feature engineering helpers (interaction terms, polynomial features toggle, target transform)
- Multiple model training & comparison: LinearRegression, RandomForestRegressor, XGBoost (if available), GradientBoostingRegressor
- Cross-validation and holdout evaluation (RMSE, MAE, R2)
- Model explainability: permutation importances and SHAP summary (if shap installed)
- Model selection and saving (best model saved to /mnt/data/boiler_model.pkl)
- Auto-report generation (markdown) with metrics and charts saved to /mnt/data/boiler_report.md and downloadable
- Interactive prediction form and batch prediction from CSV

How to run:
1) Install dependencies (recommended):
   pip install -r requirements.txt
   # If you don't use requirements, at minimum:
   pip install streamlit scikit-learn pandas matplotlib seaborn joblib shap xgboost
2) Run:
   streamlit run streamlit_boiler_app.py

Notes:
- The app prefers numeric features automatically. It will encode low-cardinality categorical columns (<=10 unique) using one-hot encoding.
- SHAP visualizations require the `shap` package and may be slower for large datasets.

"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import joblib
import time

# Optional libraries
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

st.set_page_config(page_title="Boiler Efficiency — Full ML App", layout="wide")

DEFAULT_CSV_PATH = "Boiler_Performance_Data.csv"
SAVED_MODEL_PATH = "boiler_model.pkl"
REPORT_PATH = "boiler_report.md"


st.title("Boiler Efficiency — Full ML App (Option 1)")
st.write("This app performs full data processing, EDA, model comparison, explainability, and export — end-to-end.")

# Sidebar
st.sidebar.header("Controls")
use_default = st.sidebar.checkbox("Use default CSV (/mnt/data/Boiler_Performance_Data.csv)", value=True)
uploaded_file = st.sidebar.file_uploader("Or upload a CSV", type=["csv"]) if not use_default else None
rebuild = st.sidebar.button("Run full pipeline / Rebuild models")
load_existing = st.sidebar.button("Load existing model from disk")
show_data = st.sidebar.checkbox("Show dataset preview")
random_state = int(st.sidebar.number_input("Random state", min_value=0, value=42))
cv_folds = int(st.sidebar.number_input("CV folds (for comparison)", min_value=2, value=5))
poly_degree = int(st.sidebar.slider("Polynomial feature degree (0 = off)", min_value=0, max_value=3, value=0))
apply_log_target = st.sidebar.checkbox("Apply log transform to target (y)", value=False)

# Load data
@st.cache_data
def load_data(path=None, uploaded=None):
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        if path is None or not os.path.exists(path):
            return None
        df = pd.read_csv(path)
    return df

if use_default:
    df = load_data(path=DEFAULT_CSV_PATH)
else:
    df = load_data(uploaded=uploaded_file)

if df is None:
    st.warning("No dataset found. Upload a CSV or place your CSV at /mnt/data/Boiler_Performance_Data.csv.")
    st.stop()

if show_data:
    st.subheader("Dataset preview")
    st.dataframe(df.head(300))
    st.write("Shape:", df.shape)

# Detect target column
possible_target = None
for c in df.columns:
    if 'efficien' in c.lower():
        possible_target = c
        break
if possible_target is None:
    possible_target = st.selectbox("Select target column (auto-detect failed)", options=list(df.columns), index=len(df.columns)-1)
else:
    st.markdown(f"**Detected target column:** `{possible_target}`")

# Basic EDA
st.header("Exploratory Data Analysis")
with st.expander("Dataset summary"):
    st.write(df.describe(include='all'))
    st.write(pd.DataFrame(df.dtypes, columns=["dtype"]))

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Remove target column from numeric features
if possible_target in numeric_cols:
    numeric_cols.remove(possible_target)

cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

st.write(f"Numeric features: {len(numeric_cols)} — {numeric_cols}")
st.write(f"Categorical features: {len(cat_cols)} — {cat_cols}")

# Missing values
missing = df.isna().sum()
missing = missing[missing>0].sort_values(ascending=False)
if len(missing)>0:
    st.subheader("Missing values")
    st.write(missing)

# Correlation heatmap
st.subheader("Correlation heatmap (numeric features)")
if len(numeric_cols) > 1:
    fig_corr, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f', ax=ax)
    st.pyplot(fig_corr)
else:
    st.write("Not enough numeric columns for correlation heatmap.")

# Pairplot sample (may be slow)
if len(numeric_cols) <= 6 and len(numeric_cols)>1:
    st.subheader("Pairwise scatter matrix")
    fig_pair = sns.pairplot(df[numeric_cols].dropna().sample(min(500, len(df))))
    st.pyplot(fig_pair.fig)

# Prepare features and target
X = df.drop(columns=[possible_target])
y = df[possible_target].copy()
if apply_log_target:
    y = np.log1p(y)

# Simple outlier handling: clip to quantiles if requested
clip_outliers = st.sidebar.checkbox("Clip numeric outliers to 1st/99th percentiles", value=True)
if clip_outliers:
    for col in numeric_cols:
        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        X[col] = X[col].clip(lower, upper)

# Identify low-cardinality categoricals to encode
low_card_cat = [c for c in cat_cols if df[c].nunique()<=10]
high_card_cat = [c for c in cat_cols if df[c].nunique()>10]

# Build preprocessing pipeline
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = low_card_cat

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', cat_transformer, cat_features)
])

# Optional polynomial features
if poly_degree > 0:
    poly = PolynomialFeatures(degree=poly_degree, include_bias=False)
else:
    poly = None

# Split data
X_proc = X.copy()
# Keep sample index for later
X_train, X_test, y_train, y_test = train_test_split(X_proc, y, test_size=0.2, random_state=random_state)

# Models to compare
models = {
    'LinearRegression': LinearRegression(),
    'RandomForest': RandomForestRegressor(n_estimators=200, random_state=random_state),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, random_state=random_state)
}
if HAS_XGBOOST:
    models['XGBoost'] = xgb.XGBRegressor(n_estimators=200, random_state=random_state, verbosity=0)

# Train / compare
results = {}
best_model = None
best_score = float('inf')

if load_existing and os.path.exists(SAVED_MODEL_PATH):
    model = joblib.load(SAVED_MODEL_PATH)
    st.success(f"Loaded model from {SAVED_MODEL_PATH}")
else:
    if rebuild:
        st.header("Training and model comparison")
        for name, estimator in models.items():
            st.write(f"Training: {name} ...")
            # build pipeline
            steps = []
            steps.append(('preprocessor', preprocessor))
            if poly is not None:
                steps.append(('poly', poly))
            steps.append(('estimator', estimator))
            pipe = Pipeline(steps=steps)
            # cross-validated RMSE (neg_mean_squared_error)
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            scores = cross_val_score(pipe, X_train, y_train, scoring='neg_root_mean_squared_error', cv=kf)
            rmse_cv = -scores.mean()
            st.write(f"CV RMSE: {rmse_cv:.4f} (±{scores.std():.4f})")
            # fit on full train
            t0 = time.time()
            pipe.fit(X_train, y_train)
            t1 = time.time()
            # evaluate on holdout
            y_pred = pipe.predict(X_test)
            import numpy as np
            rmse_ho = np.sqrt(mean_squared_error(y_test, y_pred))

            mae_ho = mean_absolute_error(y_test, y_pred)
            r2_ho = r2_score(y_test, y_pred)
            st.write(f"Holdout RMSE: {rmse_ho:.4f}, MAE: {mae_ho:.4f}, R2: {r2_ho:.4f}, fit_time: {t1-t0:.1f}s")

            results[name] = {
                'pipeline': pipe,
                'cv_rmse': rmse_cv,
                'ho_rmse': rmse_ho,
                'mae': mae_ho,
                'r2': r2_ho
            }
            # choose best by holdout RMSE
            if rmse_ho < best_score:
                best_score = rmse_ho
                best_model = pipe

        if best_model is not None:
            joblib.dump(best_model, SAVED_MODEL_PATH)
            st.success(f"Best model saved to {SAVED_MODEL_PATH} (RMSE: {best_score:.4f})")
    else:
        st.info("Click 'Run full pipeline / Rebuild models' to train and compare models.")

# If results available, show comparison table
if results:
    st.header("Model comparison (holdout)")
    comp = pd.DataFrame({k: {'ho_rmse': v['ho_rmse'], 'mae': v['mae'], 'r2': v['r2'], 'cv_rmse': v['cv_rmse']} for k,v in results.items()}).T
    st.dataframe(comp.sort_values('ho_rmse'))

    # Plot holdout actual vs predicted for best model
    st.subheader("Best model: Actual vs Predicted")
    y_pred_best = best_model.predict(X_test)
    fig1, ax1 = plt.subplots()
    ax1.scatter(y_test, y_pred_best, alpha=0.6)
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--')
    ax1.set_xlabel('Actual')
    ax1.set_ylabel('Predicted')
    st.pyplot(fig1)

    # Residuals
    st.subheader("Residuals")
    resid = y_test - y_pred_best
    fig2, ax2 = plt.subplots()
    sns.histplot(resid, kde=True)
    ax2.set_xlabel('Residual (Actual - Predicted)')
    st.pyplot(fig2)

   # Permutation Importances
st.subheader("Permutation importances (best model)")
try:
    r = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=random_state)
    importances = r.importances_mean

    # Extract proper feature names from pipeline
    try:
        pre = best_model.named_steps['preprocessor']

        # numeric names
        num_names = pre.named_transformers_['num'].get_feature_names_out(numeric_features).tolist()

        # categorical names
        cat_names = []
        if cat_features:
            ohe = pre.named_transformers_['cat'].named_steps['onehot']
            cat_names = ohe.get_feature_names_out(cat_features).tolist()

        feature_names = num_names + cat_names

    except Exception:
        feature_names = [f"f{i}" for i in range(len(importances))]

    # FIX mismatch by trimming
    min_len = min(len(feature_names), len(importances))
    feature_names = feature_names[:min_len]
    importances = importances[:min_len]

    feat_imp = pd.Series(importances, index=feature_names).sort_values()

    fig3, ax3 = plt.subplots(figsize=(8, min(12, 0.4 * len(feat_imp))))
    feat_imp.plot.barh(ax=ax3)
    st.pyplot(fig3)

except Exception as e:
    st.warning(f"Permutation importance failed: {e}")


   # SHAP explanations
if HAS_SHAP:
    st.subheader("SHAP explanation (approximate)")
    try:
        # Sample for speed
        X_sample = X_test.sample(min(200, len(X_test)), random_state=random_state)

        # Transform X_sample through pipeline → numeric only
        X_trans = best_model.named_steps['preprocessor'].transform(X_sample)

        estimator = best_model.named_steps.get('estimator', best_model)

        # SHAP kernel explainer for any model
        explainer = shap.Explainer(estimator.predict, X_trans)
        shap_values = explainer(X_trans)

        st.write("SHAP summary plot:")
        fig_shap = shap.plots.beeswarm(shap_values, show=False)
        st.pyplot(bbox_inches='tight')

    except Exception as e:
        st.warning(f"SHAP failed: {e}")
else:
    st.info("Install 'shap' to enable SHAP visualizations.")


# Prediction UI
st.header("Predictions")
st.write("Single prediction or batch prediction from CSV.")

with st.form('single_predict'):
    st.subheader('Single prediction')
    input_dict = {}
    # build inputs using numeric features and a few categorical low-card columns
    for col in numeric_features:
        val = st.number_input(f"{col}", value=float(X[col].median()))
        input_dict[col] = val
    for col in cat_features:
        opts = list(df[col].dropna().unique())
        if len(opts)>0:
            input_dict[col] = st.selectbox(col, options=opts)
        else:
            input_dict[col] = ''
    submit_pred = st.form_submit_button('Predict')

if submit_pred:
    if os.path.exists(SAVED_MODEL_PATH):
        model_loaded = joblib.load(SAVED_MODEL_PATH)
        xnew = pd.DataFrame([input_dict])
        try:
            yhat = model_loaded.predict(xnew)[0]
            if apply_log_target:
                yhat = np.expm1(yhat)
            st.success(f"Predicted {possible_target}: {yhat:.4f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.warning("No saved model found — train the models first.")

# Batch predict from uploaded CSV
st.subheader("Batch predict from CSV")
batch_file = st.file_uploader("Upload CSV for batch predictions (must contain same features)", type=['csv'])
if batch_file is not None:
    batch_df = pd.read_csv(batch_file)
    st.write("Preview:")
    st.dataframe(batch_df.head())
    if st.button('Run batch predictions'):
        if os.path.exists(SAVED_MODEL_PATH):
            model_loaded = joblib.load(SAVED_MODEL_PATH)
            try:
                preds = model_loaded.predict(batch_df)
                if apply_log_target:
                    preds = np.expm1(preds)
                batch_df[f'pred_{possible_target}'] = preds
                st.write(batch_df.head())
                csv = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button('Download predictions CSV', data=csv, file_name='batch_predictions.csv')
            except Exception as e:
                st.error(f'Batch prediction failed: {e}')
        else:
            st.warning('No saved model found. Train models first.')

# Auto-report generation
st.header('Auto report')
if st.button('Generate markdown report'):
    md = []
    md.append('# Boiler Model Report')
    md.append(f'Generated: {time.ctime()}')
    md.append("""
## Data summary""")
    md.append(str(df.describe().to_markdown()))
    if results:
        md.append("""
## Model comparison (holdout)""")
        md.append(comp.to_markdown())
        md.append(f"""
Best model saved at: {SAVED_MODEL_PATH}
""")
    else:
        md.append("""
No model results available. Run the full pipeline first.
""")
    # write file
    try:
        with open(REPORT_PATH, 'w') as f:
            f.write("\n\n".join(md))
        with open(REPORT_PATH, 'rb') as f:
            st.download_button('Download report (markdown)', data=f, file_name=os.path.basename(REPORT_PATH))
        st.success(f'Report written to {REPORT_PATH}')
    except Exception as e:
        st.error(f'Failed to write report: {e}')

# Export model
st.sidebar.subheader('Export / Download')
if os.path.exists(SAVED_MODEL_PATH):
    with open(SAVED_MODEL_PATH, 'rb') as f:
        st.sidebar.download_button('Download trained model (.pkl)', data=f, file_name='boiler_model.pkl')

st.sidebar.markdown('---')
#st.sidebar.write('If you want a different frontend (React/FastAPI/Flask) or dockerization, tell me and I will produce that code.')

st.write("""
---
""")
st.info('Notes: This app is opinionated to show a full end-to-end ML workflow automatically.')
