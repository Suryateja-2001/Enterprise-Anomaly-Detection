from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import uuid
from datetime import datetime, date

from api.scorer import score_transaction, iso_model, xgb_model, threshold

app = FastAPI(
    title='SAP Anomaly Detection API',
    description='Real-time fraud and anomaly detection for enterprise financial transactions',
    version='1.0.0',
)


# ── request / response schemas ──────────────────────────────────────

class TransactionRequest(BaseModel):
    transaction_id:   Optional[str]  = Field(default_factory=lambda: str(uuid.uuid4()))
    employee_id:      str
    department:       str
    expense_category: str
    vendor_name:      str
    vendor_country:   str            = 'India'
    amount:           float          = Field(gt=0)
    currency:         str            = 'INR'
    payment_method:   str            = 'Corporate Card'
    transaction_date: str            # ISO format: 2024-03-15
    submission_date:  str            # ISO format: 2024-03-17
    vendor_frequency: Optional[int]  = 1
    project_code:     Optional[str]  = None

    model_config = {
        'json_schema_extra': {
            'example': {
                'employee_id':      'EMP12345',
                'department':       'Engineering',
                'expense_category': 'Software & Licenses',
                'vendor_name':      'AWS',
                'vendor_country':   'India',
                'amount':           74999,
                'payment_method':   'Corporate Card',
                'transaction_date': '2024-03-14',
                'submission_date':  '2024-03-15',
            }
        }
    }


class AnomalyResponse(BaseModel):
    transaction_id: str
    employee_id:    str
    amount:         float
    anomaly_score:  float
    iso_score:      float
    is_flagged:     bool
    flag_reasons:   list[str]
    threshold_used: float


class BatchRequest(BaseModel):
    transactions: list[TransactionRequest]


class BatchResponse(BaseModel):
    total:       int
    flagged:     int
    flag_rate:   float
    results:     list[AnomalyResponse]


class HealthResponse(BaseModel):
    status:          str
    model_loaded:    bool
    threshold:       float
    version:         str


# ── endpoints ───────────────────────────────────────────────────────

@app.get('/health', response_model=HealthResponse)
def health():
    return {
        'status':       'ok',
        'model_loaded': iso_model is not None and xgb_model is not None,
        'threshold':    round(float(threshold), 4),
        'version':      '1.0.0',
    }


@app.post('/predict', response_model=AnomalyResponse)
def predict(txn: TransactionRequest):
    """
    Score a single transaction.
    Returns anomaly score, flag decision, and reasons.
    """
    try:
        result = score_transaction(txn.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/predict/batch', response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    """
    Score a batch of transactions.
    Returns per-transaction results plus summary stats.
    """
    if len(batch.transactions) > 1000:
        raise HTTPException(
            status_code=400,
            detail='Batch size exceeds 1000. Use the Kafka stream for large volumes.'
        )

    try:
        results  = [score_transaction(t.model_dump()) for t in batch.transactions]
        flagged  = sum(1 for r in results if r['is_flagged'])

        return {
            'total':     len(results),
            'flagged':   flagged,
            'flag_rate': round(flagged / len(results), 4) if results else 0.0,
            'results':   results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/')
def root():
    return {
        'message': 'SAP Anomaly Detection API',
        'docs':    '/docs',
        'health':  '/health',
    }