import json
import sys
from confluent_kafka import Consumer
sys.path.append('.')          # so api/ is importable from project root
from api.scorer import score_transaction


BOOTSTRAP_SERVERS = 'localhost:9092'
TOPIC             = 'sap-transactions'
GROUP_ID          = 'ml-anomaly-detector'


def run_consumer(process_fn):
    consumer = Consumer({
        'bootstrap.servers': BOOTSTRAP_SERVERS,
        'group.id':          GROUP_ID,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': True,
    })

    consumer.subscribe([TOPIC])
    print(f"Consuming from '{TOPIC}'...")

    processed = 0
    flagged   = 0

    try:
        while True:
            msg = consumer.poll(timeout=1.0)

            if msg is None:
                continue
            if msg.error():
                print(f"Error: {msg.error()}")
                continue

            msg_value = msg.value()
            if msg_value is None:
                continue

            try:
                transaction = json.loads(msg_value.decode('utf-8'))
            except json.JSONDecodeError as e:
                print(f"Skipping bad message: {e}")
                continue

            try:
                result = process_fn(transaction)
            except Exception as e:
                print(f"Scorer error on {transaction.get('transaction_id')}: {e}")
                continue

            processed += 1

            if result.get('is_flagged'):
                flagged += 1
                print(f"FLAGGED: {transaction['transaction_id']} | "
                    f"{transaction['employee_id']} | "
                    f"₹{transaction['amount']:,.0f} | "
                    f"score={result['anomaly_score']:.3f}")

            if processed % 500 == 0:
                rate = flagged / processed
                print(f"── {processed:,} processed | {flagged:,} flagged ({rate:.1%})")

    except KeyboardInterrupt:
        print("Shutting down consumer...")
    finally:
        consumer.close()
        print(f"Final: {processed:,} processed | {flagged:,} flagged")


def dummy_scorer(transaction: dict) -> dict:
    amount = float(transaction.get('amount', 0))
    return {
        'transaction_id': transaction['transaction_id'],
        'is_flagged':     amount > 100000,
        'anomaly_score':  min(amount / 200000, 1.0),
    }


if __name__ == '__main__':
    # run_consumer(dummy_scorer)
    run_consumer(score_transaction)  # use the real ML model scorer instead of the dummy one