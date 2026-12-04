# Streaming consumer — `streaming/consumer/update_features.py`

Owner: Tejas (TEA-24). The live half of the X5 pipeline: replayed purchases
arrive on Pub/Sub, and this consumer keeps each client's features up to date.

## How it works

1. **Pull** from the `x5-features` subscription (topic `x5-transactions`, ordering
   key `client_id`). Valid events are acked only after state is persisted;
   invalid ones are nacked so they dead-letter after the subscription's
   `maxDeliveryAttempts` (5).
2. **Store** each client's transactions so far in Redis (`client:txs:{client_id}`
   list, `client:seen:{client_id}` set for dedup). At-least-once delivery means
   `event_id` is the dedup key — the producer's disambiguation of 28 shared
   transaction ids (`<tx>-<client>`) keeps keys collision-free.
3. **Recompute** the client's 36 features with Prathmesh's library
   (`features/aggregates.py::client_features_from_tx`) — identical code and
   inputs as the batch path. Event → silver row conversion in `event_to_silver_row`
   mirrors `features/silver.py` exactly: `n_items` = product-row count,
   `product_quantity` summed, points-spent as absolute magnitudes.
4. **Snapshot** dirty clients to `online/client_features/dt=YYYY-MM-DD/hour=HH/`
   every `--snapshot-interval-s` (default 3600, "hourly"), plus a final
   snapshot on shutdown. Rows carry `client_id`, the 36 features and
   `feature_version` — the same schema as `gold/client_features`.

Profiles (`age`, `gender`) are loaded from `bronze/clients` so the four
profile features match the batch build. The **cutoff must match the gold
build**: pass `--cutoff` with the same value as `campaign.cutoff` (or the
provisional max-tx_ts anchor reported by the gold `_report.json`), otherwise
TEA-27 will fail.

## Run

```bash
# Install (Python 3.11)
pip install -r streaming/consumer/requirements.txt

# Local rehearsal: Pub/Sub emulator + Redis in Docker + local snapshots
docker compose -f infra/airflow/docker-compose.yaml up -d redis
gcloud beta emulators pubsub start --host-port=localhost:8085   # terminal 1
PUBSUB_EMULATOR_HOST=localhost:8085 python infra/setup_pubsub.py --project demo-x5
python streaming/consumer/update_features.py --project demo-x5 \
  --local-output-dir /tmp/online --data-root data/x5 --cutoff 2019-03-19T00:00:00 --max-messages 1000

# Live: GCS bucket + project, Redis on the VM (or --redis-url)
python streaming/consumer/update_features.py --project <project-id> --bucket <project-id>-x5 \
  --data-root data/x5 --cutoff 2019-03-19T00:00:00
```

Flags: `--subscription` (default `x5-features`), `--feature-version`,
`--snapshot-interval-s`, `--max-messages` (bounded runs for demos/tests),
`--clients-parquet`, `--in-memory-store` (drop Redis for tests/dry runs),
`--dry-run` (print resolved settings).

## Notes

- **Redis URL** comes from `--redis-url`, then `REDIS_URL`, then
  `redis://127.0.0.1:6379/0`. The Airflow Compose file already ships a Redis.
- **Monitoring** uses the `x5-consumer-events-per-second` alert: the consumer
  logs its rate on exit, and alerts watch it drop to 0 with a backlog.
- **Consistency (TEA-27):** after a full replay, compare the latest online
  snapshot against `gold/client_features` (same `--cutoff`, within float tolerance).
