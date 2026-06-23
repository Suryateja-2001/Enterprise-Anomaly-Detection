import json
import time
import pandas as pd
from confluent_kafka import Producer
from datetime import datetime

BOOTSTRAP_SERVERS = 'localhost:9092'
TOPIC = 'sap-transactions'
DELAY_SECONDS = 0.05   # 20 transactions/sec — tune this up/down

def json_serializer(obj):
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    raise TypeError(f"Type {type(obj)} not serializable")

def delivery_report(err, msg):
    if err:
        print(f'Delivery failed: {err}')
    # Uncomment to log every successful delivery:
    # else:
    #     print(f'Delivered to {msg.topic()} [{msg.partition()}] @ offset {msg.offset()}')

def run_producer(parquet_path: str, delay: float = DELAY_SECONDS):
    producer = Producer({'bootstrap.servers': BOOTSTRAP_SERVERS})
    df = pd.read_parquet(parquet_path)

    print(f"Streaming {len(df):,} transactions to topic '{TOPIC}'...")

    for i, (_, row) in enumerate(df.iterrows()):
        payload = json.dumps(row.to_dict(), default=json_serializer)

        producer.produce(
            topic=TOPIC,
            key=row['employee_id'],        # partition key — same employee → same partition
            value=payload.encode('utf-8'),
            callback=delivery_report,
        )

        producer.poll(0)                   # non-blocking flush of internal queue

        if i % 500 == 0:
            print(f"  Sent {i:,} / {len(df):,} transactions...")
            producer.flush()               # flush every 500 messages

        time.sleep(delay)

    producer.flush()
    print("Done. All transactions published.")

if __name__ == '__main__':
    run_producer('data/sap_transactions.parquet')