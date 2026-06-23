import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_DIR = Path('ml/models')

# ── load everything once at startup ────────────────────────────────
iso_model   = joblib.load(MODEL_DIR / 'isolation_forest.pkl')
xgb_model   = joblib.load(MODEL_DIR / 'xgboost.pkl')
scaler      = joblib.load(MODEL_DIR / 'scaler.pkl')
ord_enc     = joblib.load(MODEL_DIR / 'ordinal_encoder.pkl')
threshold   = joblib.load(MODEL_DIR / 'threshold.pkl')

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

CAT_COLS = ['expense_category', 'department', 'payment_method', 'vendor_country']

CATEGORY_STATS = {
    'Meals & Entertainment':  {'mean': 800,    'median': 650,   'std': 400,   'limit': 5000},
    'Domestic Travel':        {'mean': 8000,   'median': 6000,  'std': 5000,  'limit': 50000},
    'International Travel':   {'mean': 80000,  'median': 65000, 'std': 40000, 'limit': 200000},
    'Software & Licenses':    {'mean': 5000,   'median': 3500,  'std': 4000,  'limit': 75000},
    'Office Supplies':        {'mean': 400,    'median': 300,   'std': 250,   'limit': 3000},
    'Training & Development': {'mean': 12000,  'median': 9000,  'std': 8000,  'limit': 100000},
    'Hardware & Equipment':   {'mean': 40000,  'median': 30000, 'std': 25000, 'limit': 150000},
    'Client Entertainment':   {'mean': 3000,   'median': 2200,  'std': 2000,  'limit': 25000},
}


def engineer_single(txn: dict) -> np.ndarray:
    """
    Engineers features for a single incoming transaction dict.
    Mirrors the logic in ml/model.py but works on one row at a time.
    """
    amount   = float(txn.get('amount', 0))
    category = txn.get('expense_category', 'Office Supplies')
    stats    = CATEGORY_STATS.get(category, CATEGORY_STATS['Office Supplies'])

    txn_date = pd.to_datetime(str(txn.get('transaction_date')))
    sub_date = pd.to_datetime(str(txn.get('submission_date')))

    submission_dow      = sub_date.dayofweek
    is_weekend          = int(submission_dow >= 5)
    submission_lag_days = max((sub_date - txn_date).days, 0)

    is_round_amount     = int(amount % 1000 == 0)
    amount_vs_cat_mean  = amount / (stats['mean']   + 1)
    amount_vs_cat_med   = amount / (stats['median'] + 1)
    amount_zscore       = (amount - stats['mean']) / (stats['std'] + 1)

    # Employee history not available per-transaction at inference —
    # use category stats as a proxy
    amount_vs_emp_mean  = amount_vs_cat_mean
    emp_amount_zscore   = amount_zscore

    vendor_frequency    = float(txn.get('vendor_frequency', 1))
    is_rare_vendor      = int(vendor_frequency <= 2)
    is_foreign_vendor   = int(txn.get('vendor_country', 'India') != 'India')

    limit               = stats['limit']
    pct_of_limit        = amount / limit
    is_near_limit       = int(0.99 <= pct_of_limit <= 1.0)

    # Categorical encoding using saved OrdinalEncoder
    cat_df  = pd.DataFrame([{
        'expense_category': category,
        'department':       txn.get('department', 'Engineering'),
        'payment_method':   txn.get('payment_method', 'Corporate Card'),
        'vendor_country':   txn.get('vendor_country', 'India'),
    }])
    cat_enc = ord_enc.transform(cat_df.astype(str))[0]

    features = np.array([
        amount,
        submission_dow,
        is_weekend,
        submission_lag_days,
        is_round_amount,
        amount_vs_cat_mean,
        amount_vs_cat_med,
        amount_zscore,
        amount_vs_emp_mean,
        emp_amount_zscore,
        vendor_frequency,
        is_rare_vendor,
        is_foreign_vendor,
        pct_of_limit,
        is_near_limit,
        cat_enc[0],   # expense_category_enc
        cat_enc[1],   # department_enc
        cat_enc[2],   # payment_method_enc
        cat_enc[3],   # vendor_country_enc
    ], dtype=float)

    return features


def get_flag_reasons(txn: dict, xgb_proba: float) -> list[str]:
    """Human-readable reasons why this transaction was flagged."""
    reasons = []
    amount   = float(txn.get('amount', 0))
    category = txn.get('expense_category', '')
    stats    = CATEGORY_STATS.get(category, {})

    if amount % 1000 == 0 and amount >= 10000:
        reasons.append(f'round_amount (₹{amount:,.0f})')

    if stats and amount / (stats['median'] + 1) > 3:
        reasons.append(f'amount_{amount/stats["median"]:.1f}x_category_median')

    if txn.get('vendor_country', 'India') != 'India':
        reasons.append(f'foreign_vendor ({txn["vendor_country"]})')

    limit = stats.get('limit', 0)
    if limit and 0.99 <= amount / limit <= 1.0:
        reasons.append('threshold_gaming')

    sub_date = pd.to_datetime(str(txn.get('submission_date')))
    if sub_date.dayofweek >= 5:
        reasons.append('weekend_submission')

    if not reasons:
        reasons.append(f'ml_model_score ({xgb_proba:.3f})')

    return reasons


def score_transaction(txn: dict) -> dict:
    """
    Main scoring function — called by FastAPI and by the Kafka consumer.
    Returns anomaly score, flag decision, and human-readable reasons.
    """
    features        = engineer_single(txn)
    features_scaled = scaler.transform(features.reshape(1, -1))

    iso_score  = float(iso_model.decision_function(features_scaled)[0])
    xgb_input  = np.column_stack([features_scaled, [[iso_score]]])
    xgb_proba  = float(xgb_model.predict_proba(xgb_input)[0][1])

    is_flagged = xgb_proba >= float(threshold)
    reasons    = get_flag_reasons(txn, xgb_proba) if is_flagged else []

    return {
        'transaction_id': txn.get('transaction_id'),
        'employee_id':    txn.get('employee_id'),
        'amount':         float(txn.get('amount', 0)),
        'anomaly_score':  round(xgb_proba, 4),
        'iso_score':      round(iso_score, 4),
        'is_flagged':     is_flagged,
        'flag_reasons':   reasons,
        'threshold_used': round(float(threshold), 4),
    }