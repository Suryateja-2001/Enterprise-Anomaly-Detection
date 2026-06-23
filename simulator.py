import pandas as pd
import numpy as np
from faker import Faker
import uuid
from datetime import datetime, timedelta
import random

fake = Faker('en_IN')
np.random.seed(42)
random.seed(42)

DEPARTMENTS = ['Engineering', 'Sales', 'Finance', 'HR', 'Marketing', 'Operations']

COST_CENTERS = {
    'Engineering': ['CC-ENG-001', 'CC-ENG-002'],
    'Sales': ['CC-SAL-001', 'CC-SAL-002'],
    'Finance': ['CC-FIN-001'],
    'HR': ['CC-HR-001'],
    'Marketing': ['CC-MKT-001', 'CC-MKT-002'],
    'Operations': ['CC-OPS-001'],
}

# (mean, std) for log-normal in log-space — realistic INR amounts
CATEGORY_PARAMS = {
    'Meals & Entertainment':  {'log_mean': 6.5,  'log_std': 0.6,  'approval_limit': 5000},
    'Domestic Travel':        {'log_mean': 8.5,  'log_std': 0.8,  'approval_limit': 50000},
    'International Travel':   {'log_mean': 10.2, 'log_std': 0.7,  'approval_limit': 200000},
    'Software & Licenses':    {'log_mean': 8.0,  'log_std': 1.0,  'approval_limit': 75000},
    'Office Supplies':        {'log_mean': 6.0,  'log_std': 0.5,  'approval_limit': 3000},
    'Training & Development': {'log_mean': 8.8,  'log_std': 0.9,  'approval_limit': 100000},
    'Hardware & Equipment':   {'log_mean': 9.5,  'log_std': 0.8,  'approval_limit': 150000},
    'Client Entertainment':   {'log_mean': 7.8,  'log_std': 0.7,  'approval_limit': 25000},
}
# Vendor pool per category — realistic reuse patterns
VENDORS = {
    'Meals & Entertainment':  ['Swiggy Business', 'Zomato Corporate', 'Cafe Coffee Day', 'The Taj Hotels'],
    'Domestic Travel':        ['MakeMyTrip', 'IndiGo Airlines', 'Air India', 'Ola Business', 'OYO Rooms'],
    'International Travel':   ['Expedia Business', 'British Airways', 'Singapore Airlines', 'Marriott'],
    'Software & Licenses':    ['Microsoft', 'AWS', 'GitHub', 'Atlassian', 'Zoom', 'Slack'],
    'Office Supplies':        ['Staples India', 'Amazon Business', 'Flipkart B2B'],
    'Training & Development': ['Coursera for Business', 'Udemy Business', 'LinkedIn Learning'],
    'Hardware & Equipment':   ['Dell India', 'Lenovo India', 'Apple India', 'HP India'],
    'Client Entertainment':   ['ITC Hotels', 'Taj SATS', 'BookMyShow Business'],
}

PAYMENT_METHODS = ['Corporate Card', 'Personal Card', 'Bank Transfer', 'Cash'] # we can include UPI in future iterations.
PAYMENT_WEIGHTS  = [0.55, 0.30, 0.10, 0.05]

def generate_employee_pool(n_employees=200):
    employees = []
    for _ in range(n_employees):
        dept = random.choice(DEPARTMENTS)
        employees.append({
            'employee_id': f"EMP{fake.unique.random_number(digits=5)}",
            'department': dept,
            'cost_center': random.choice(COST_CENTERS[dept]),
            # Employees have preferred categories — models this spending habit
            'preferred_categories': random.sample(list(CATEGORY_PARAMS.keys()), k=3),
        })
    return employees

def generate_transaction_date(start='2024-01-01', end='2025-12-31'):
    """Generate a realistic transaction date and a submission date.
    The transaction date is chosen randomly between the start and end dates.
    """
    start_dt = datetime.strptime(start, '%Y-%m-%d')
    end_dt   = datetime.strptime(end, '%Y-%m-%d')
    delta    = (end_dt - start_dt).days
    txn_date = start_dt + timedelta(days=random.randint(0, delta))
    # Submission lag: 1–14 days after transaction (realistic approval cycle)
    submission_lag  = timedelta(days=random.randint(1, 14))
    submission_date = txn_date + submission_lag
    return txn_date, submission_date


def sample_amount(category):
    params = CATEGORY_PARAMS[category]
    raw = np.random.lognormal(mean=params['log_mean'], sigma=params['log_std'])
    # Round to nearest 10 — makes it realistic (people round when expensing)
    return round(raw / 10) * 10


def generate_baseline_transactions(employees, n_transactions=45000):
    records = []
    for _ in range(n_transactions):
        emp = random.choice(employees)
        # Employees tend toward their preferred categories (70% of the time)
        if random.random() < 0.7:
            category = random.choice(emp['preferred_categories'])
        else:
            category = random.choice(list(CATEGORY_PARAMS.keys()))

        vendor   = random.choice(VENDORS[category])
        txn_date, sub_date = generate_transaction_date()
        amount   = sample_amount(category)
        limit    = CATEGORY_PARAMS[category]['approval_limit']

        records.append({
            'transaction_id':  str(uuid.uuid4()),
            'employee_id':     emp['employee_id'],
            'department':      emp['department'],
            'cost_center':     emp['cost_center'],
            'vendor_name':     vendor,
            'vendor_country':  'India' if random.random() < 0.85 else fake.country(),
            'expense_category': category,
            'amount':          amount,
            'currency':        'INR',
            'transaction_date': txn_date,
            'submission_date': sub_date,
            'approval_status': 'Approved' if amount < limit else random.choice(['Approved', 'Pending']),
            'payment_method':  random.choices(PAYMENT_METHODS, weights=PAYMENT_WEIGHTS)[0],
            'project_code':    f"PRJ-{random.randint(100, 999)}",
            'notes':           fake.sentence(nb_words=6),
            'is_anomaly':      False,
            'anomaly_type':    None,
        })
    return pd.DataFrame(records)

def inject_anomalies(df, employees, anomaly_rate=0.06):
    n_anomalies = int(len(df) * anomaly_rate)
    anomaly_dfs = []

    # --- 1. Duplicate submissions (same employee, vendor, amount within 30 days)
    n = n_anomalies // 6
    sample = df.sample(n).copy()
    sample['transaction_id'] = [str(uuid.uuid4()) for _ in range(n)]
    sample['submission_date'] = sample['submission_date'] + pd.to_timedelta(
        np.random.randint(2, 15, size=n), unit='D'
    )
    sample['is_anomaly']   = True
    sample['anomaly_type'] = 'duplicate_submission'
    anomaly_dfs.append(sample)

    # --- 2. Threshold gaming (amount just below approval limit: limit - 1% to limit - 0.1%)
    n = n_anomalies // 6
    rows = []
    categories = list(CATEGORY_PARAMS.keys())
    for _ in range(n):
        emp      = random.choice(employees)
        category = random.choice(categories)
        limit    = CATEGORY_PARAMS[category]['approval_limit']
        # Submit just under the threshold — classic fraud signal
        amount   = round(limit * random.uniform(0.991, 0.999), -1)
        txn_date, sub_date = generate_transaction_date()
        rows.append({**df.sample(1).iloc[0].to_dict(),
                    'transaction_id': str(uuid.uuid4()),
                    'employee_id': emp['employee_id'],
                    'department': emp['department'],
                    'expense_category': category,
                    'amount': amount,
                    'transaction_date': txn_date,
                    'submission_date': sub_date,
                    'is_anomaly': True,
                    'anomaly_type': 'threshold_gaming'})
    anomaly_dfs.append(pd.DataFrame(rows))

    # --- 3. Round amounts (suspiciously exact: 10000, 25000, 50000, 100000)
    n = n_anomalies // 6
    sample = df.sample(n).copy()
    round_amounts = [10000, 25000, 50000, 75000, 100000, 150000, 200000]
    sample['amount']       = [random.choice(round_amounts) for _ in range(n)]
    sample['transaction_id'] = [str(uuid.uuid4()) for _ in range(n)]
    sample['is_anomaly']   = True
    sample['anomaly_type'] = 'round_amount'
    anomaly_dfs.append(sample)

    # --- 4. Weekend submissions (Saturday=5, Sunday=6)
    n = n_anomalies // 6
    sample = df.sample(n).copy()
    def make_weekend(dt):
        days_ahead = (5 - dt.weekday()) % 7 or 7  # next Saturday
        return dt + timedelta(days=random.choice([days_ahead, days_ahead + 1]))
    sample['submission_date'] = sample['submission_date'].apply(make_weekend)
    sample['transaction_id']  = [str(uuid.uuid4()) for _ in range(n)]
    sample['is_anomaly']   = True
    sample['anomaly_type'] = 'weekend_submission'
    anomaly_dfs.append(sample)

    # --- 5. Unknown / phantom vendors (one-time appearance)
    n = n_anomalies // 6
    sample = df.sample(n).copy()
    sample['vendor_name']    = [f"Vendor_{fake.company()}" for _ in range(n)]
    sample['vendor_country'] = [fake.country() for _ in range(n)]
    sample['transaction_id'] = [str(uuid.uuid4()) for _ in range(n)]
    sample['is_anomaly']   = True
    sample['anomaly_type'] = 'unknown_vendor'
    anomaly_dfs.append(sample)

    # --- 6. Category mismatch (amount 4–8x the category median)
    n = n_anomalies // 6
    rows = []
    for _ in range(n):
        base_row = df.sample(1).iloc[0].to_dict()
        category = base_row['expense_category']
        median   = df[df['expense_category'] == category]['amount'].median()
        amount   = round(median * random.uniform(4.0, 8.0), -2)
        rows.append({**base_row,
                    'transaction_id': str(uuid.uuid4()),
                    'amount': amount,
                    'is_anomaly': True,
                    'anomaly_type': 'category_mismatch'})
    anomaly_dfs.append(pd.DataFrame(rows))

    anomalies_df = pd.concat(anomaly_dfs, ignore_index=True)
    result = pd.concat([df, anomalies_df], ignore_index=True)
    return result.sample(frac=1, random_state=42).reset_index(drop=True)

if __name__ == "__main__":
    # main entrypoint
    employees_global = generate_employee_pool(n_employees=200)

    df_baseline = generate_baseline_transactions(employees_global, n_transactions=45000)
    df_full     = inject_anomalies(df_baseline, employees_global, anomaly_rate=0.06)

    # Sanity checks
    print(f"Total records:    {len(df_full):,}")
    print(f"Anomaly count:    {df_full['is_anomaly'].sum():,}")
    print(f"Anomaly rate:     {df_full['is_anomaly'].mean():.2%}")
    print(f"\nAnomaly breakdown:\n{df_full['anomaly_type'].value_counts()}")
    print(f"\nAmount stats by category:\n{df_full.groupby('expense_category')['amount'].describe().round(0)}")

    df_full.to_csv('data/sap_transactions.csv', index=False) # csv for human inspection
    df_full.to_parquet('data/sap_transactions.parquet', index=False)  # parquet for Kafka
    print("Baseline data with anomalies generated and saved to 'sap_transactions.csv'")