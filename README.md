# SAP Audit & Anomaly Detection Pipeline

## Quick start

```bash
# 1. Start Kafka stack
docker compose up -d

# 2. Wait ~30s, then verify topics were created
./kafka/topics.sh list

# 3. Open Kafka UI in browser
open http://localhost:8080

# 4. Install Python deps
pip install -r requirements.txt

# 5. Generate data 
python simulator/simulate.py

# 6. Stream data into Kafka
python producer/producer.py --delay 0.02 --loop

# 7. In another terminal, run the consumer
python consumer/consumer.py
```

## Topics

| Topic | Purpose | Partitions |
|---|---|---|
| `sap-transactions-raw` | All transactions from producer | 3 |
| `sap-transactions-flagged` | Anomalies flagged by ML model | 3 |
| `sap-anomaly-alerts` | Lean alert payloads for dashboard | 1 |

## Kafka UI
Available at http://localhost:8080 once stack is running.
Browse topics, consumer group lag, and live message flow.

## Useful commands
```bash
./kafka/topics.sh list       # list all topics
./kafka/topics.sh lag        # check consumer group lag
./kafka/topics.sh peek       # print last 5 messages
./kafka/topics.sh reset      # reset consumer offset to replay all messages
```
