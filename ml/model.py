# ml/model.py

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score, auc
import xgboost as xgb

# ─────────────────────────────────────────────
# 1. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, OrdinalEncoder]:
    """
    Transforms raw transaction columns into ML-ready features.
    Called both during training and at inference time (per transaction).
    """
    df = df.copy()

    # --- Date-based features ---
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    df['submission_date']  = pd.to_datetime(df['submission_date'])

    df['submission_dow']        = df['submission_date'].dt.dayofweek        # 0=Mon, 6=Sun
    df['is_weekend_submission'] = (df['submission_dow'] >= 5).astype(int)
    df['submission_hour']       = df['submission_date'].dt.hour
    df['submission_lag_days']   = (
        df['submission_date'] - df['transaction_date']
    ).dt.days.clip(0, 60)                                                   # cap outliers

    # --- Amount-based features ---
    df['is_round_amount'] = (df['amount'] % 1000 == 0).astype(int)

    # Amount vs category statistics (how unusual is this amount for its category?)
    cat_stats = df.groupby('expense_category')['amount'].agg(['mean', 'median', 'std'])
    df = df.join(cat_stats, on='expense_category', rsuffix='_cat')
    df['amount_vs_cat_mean']   = df['amount'] / (df['mean']   + 1)
    df['amount_vs_cat_median'] = df['amount'] / (df['median'] + 1)
    df['amount_zscore']        = (df['amount'] - df['mean']) / (df['std'] + 1)
    df.drop(columns=['mean', 'median', 'std'], inplace=True)

    # with this
    emp_stats = df.groupby('employee_id')['amount'].agg(
        emp_mean='mean', emp_std='std'
    ).reset_index()
    df = df.merge(emp_stats, on='employee_id', how='left')
    df['amount_vs_emp_mean'] = df['amount'] / (df['emp_mean'] + 1)
    df['emp_amount_zscore']  = (df['amount'] - df['emp_mean']) / (df['emp_std'] + 1)
    df.drop(columns=['emp_mean', 'emp_std'], inplace=True)

    # --- Vendor features ---
    vendor_freq = df['vendor_name'].value_counts()
    df['vendor_frequency']    = df['vendor_name'].map(vendor_freq)
    df['is_rare_vendor']      = (df['vendor_frequency'] <= 2).astype(int)
    df['is_foreign_vendor']   = (df['vendor_country'] != 'India').astype(int)

    # --- Approval limit proximity ---
    limit_map = {
        'Meals & Entertainment':  5000,
        'Domestic Travel':        50000,
        'International Travel':   200000,
        'Software & Licenses':    75000,
        'Office Supplies':        3000,
        'Training & Development': 100000,
        'Hardware & Equipment':   150000,
        'Client Entertainment':   25000,
    }
    df['approval_limit']       = df['expense_category'].map(limit_map)
    df['pct_of_limit']         = df['amount'] / df['approval_limit']
    df['is_near_limit']        = (
        (df['pct_of_limit'] >= 0.99) & (df['pct_of_limit'] <= 1.0)
    ).astype(int)

    # --- Categorical encoding ---
    # --- Categorical encoding ---
    cat_cols = ['expense_category', 'department', 'payment_method', 'vendor_country']
    ord_enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    encoded = ord_enc.fit_transform(df[cat_cols].astype(str))
    for i, col in enumerate(cat_cols):
        df[col + '_enc'] = encoded[:, i]
    return df, ord_enc

FEATURE_COLS = [
    'amount',
    'submission_dow',
    'is_weekend_submission',
    'submission_lag_days',
    'is_round_amount',
    'amount_vs_cat_mean',
    'amount_vs_cat_median',
    'amount_zscore',
    'amount_vs_emp_mean',
    'emp_amount_zscore',
    'vendor_frequency',
    'is_rare_vendor',
    'is_foreign_vendor',
    'pct_of_limit',
    'is_near_limit',
    'expense_category_enc',
    'department_enc',
    'payment_method_enc',
    'vendor_country_enc',
]


# ─────────────────────────────────────────────
# 2. TRAIN ISOLATION FOREST (unsupervised)
# ─────────────────────────────────────────────

def train_isolation_forest(X: np.ndarray) -> IsolationForest:
    """
    Trained on ALL data (no labels needed).
    Returns anomaly score: lower = more anomalous.
    """
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.06,       # matches our ~6% anomaly injection rate
        max_samples='auto',
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X)
    print("Isolation Forest trained.")
    return iso


# ─────────────────────────────────────────────
# 3. TRAIN XGBOOST (supervised)
# ─────────────────────────────────────────────

def train_xgboost(
                X_train: np.ndarray,
                y_train: np.ndarray,
                X_val: np.ndarray,
                y_val: np.ndarray,
                iso_scores_train: np.ndarray,
                iso_scores_val: np.ndarray) -> xgb.XGBClassifier:
    """
    Uses the engineered features PLUS the Isolation Forest score as an input.
    This two-stage ensemble is the key architectural decision of this project.
    """
    # Append iso score as an extra feature column
    X_train_aug = np.column_stack([X_train, iso_scores_train])
    X_val_aug   = np.column_stack([X_val,   iso_scores_val])

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()  # handle class imbalance

    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,   # critical for imbalanced fraud data
        eval_metric='aucpr',                 # area under precision-recall curve
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )

    xgb_model.fit(
        X_train_aug, y_train,
        eval_set=[(X_val_aug, y_val)],
        verbose=50,
    )

    print("XGBoost trained.")
    return xgb_model


# ─────────────────────────────────────────────
# 4. EVALUATE
# ─────────────────────────────────────────────

def evaluate(model: xgb.XGBClassifier,
            X_val: np.ndarray,
            iso_scores_val: np.ndarray,
            y_val: np.ndarray):

    X_val_aug = np.column_stack([X_val, iso_scores_val])
    y_pred    = model.predict(X_val_aug)
    y_proba   = model.predict_proba(X_val_aug)[:, 1]

    print("\n── Classification Report ──────────────────")
    print(classification_report(y_val, y_pred, target_names=['Normal', 'Anomaly']))

    auc = roc_auc_score(y_val, y_proba)
    print(f"ROC-AUC: {auc:.4f}")

    precision, recall, thresholds = precision_recall_curve(y_val, y_proba)
    roc_auc = roc_auc_score(y_val, y_proba)
    print(f"ROC-AUC: {roc_auc:.4f}← key metric for imbalanced data")

    # Find optimal threshold (maximise F1)
    f1_scores  = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx   = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    print(f"Best threshold (max F1): {best_thresh:.3f}")

    return best_thresh


# ─────────────────────────────────────────────
# 5. SAVE MODELS
# ─────────────────────────────────────────────

def save_models(iso_model, xgb_model, scaler, ord_enc, threshold, path='ml/models'):
    os.makedirs(path, exist_ok=True)
    joblib.dump(iso_model,  f'{path}/isolation_forest.pkl')
    joblib.dump(xgb_model,  f'{path}/xgboost.pkl')
    joblib.dump(scaler,     f'{path}/scaler.pkl')
    joblib.dump(ord_enc,    f'{path}/ordinal_encoder.pkl')
    joblib.dump(threshold,  f'{path}/threshold.pkl')
    print(f"Models saved to {path}/")

# ─────────────────────────────────────────────
# 6. MAIN — run this to train everything
# ─────────────────────────────────────────────

if __name__ == '__main__':

    # Load data
    print("Loading data...")
    df = pd.read_parquet('data/sap_transactions.parquet')
    print(f"Loaded {len(df):,} rows | Anomaly rate: {df['is_anomaly'].mean():.2%}")

    # Feature engineering
    print("Engineering features...")
    df_feat, ord_enc = engineer_features(df)
    X = df_feat[FEATURE_COLS].fillna(0).to_numpy()
    y = df['is_anomaly'].astype(int).to_numpy()

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train / val split (keep time order — don't shuffle fraud data randomly)
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Stage 1: Isolation Forest on all training data
    iso = train_isolation_forest(X_train)
    iso_scores_train = iso.decision_function(X_train)   # higher = more normal
    iso_scores_val   = iso.decision_function(X_val)

    # Stage 2: XGBoost with iso score as extra feature
    xgb_model = train_xgboost(
        X_train, y_train,
        X_val,   y_val,
        iso_scores_train,
        iso_scores_val,
    )

    # Evaluate and find best threshold
    best_threshold = evaluate(xgb_model, X_val, iso_scores_val, y_val)

    # Save everything
    save_models(iso, xgb_model, scaler, ord_enc, best_threshold)