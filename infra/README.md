# X5 Infrastructure (GCP, Pub/Sub, Airflow, Monitoring)

Owner: Tejas (TEA-21, TEA-22, TEA-25, TEA-28).

## 1. Provision GCP project, bucket, service accounts & Pub/Sub

```bash
# Rehearse without touching GCP
PROJECT_ID=<your-gcp-project-id> ./infra/setup_gcp.sh --dry-run

# Provision live resources (optional: set BILLING_ACCOUNT and BUDGET_USD)
PROJECT_ID=<your-gcp-project-id> REGION=us-west1 ./infra/setup_gcp.sh
```

Never commit service-account key files into the repository.

## 2. Local Pub/Sub emulator (for sink / replay testing)

```bash
gcloud beta emulators pubsub start --host-port=localhost:8085
export PUBSUB_EMULATOR_HOST=localhost:8085
python infra/setup_pubsub.py --project demo-x5
```

## 3. Airflow on Compute Engine (Docker Compose)

```bash
cd infra/airflow
docker compose up -d
```

Airflow binds to `127.0.0.1:8080` only. Access the UI from your laptop over an SSH tunnel:

```bash
gcloud compute ssh <vm-name> -- -L 8080:127.0.0.1:8080
```

Stop the VM when not in use to save student GCP credits.
