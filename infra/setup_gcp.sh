#!/usr/bin/env bash
# Provision Google Cloud resources for the X5 RetailHero uplift pipeline (TEA-21, TEA-22).
#
# Idempotent: safe to re-run. Never writes service-account keys into the repository.
# Usage:
#   PROJECT_ID=my-gcp-project ./infra/setup_gcp.sh --dry-run
#   PROJECT_ID=my-gcp-project REGION=us-west1 ./infra/setup_gcp.sh
#   PROJECT_ID=my-gcp-project BILLING_ACCOUNT=XXXXXX-XXXXXX-XXXXXX BUDGET_USD=50 ./infra/setup_gcp.sh

set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

PROJECT_ID="${PROJECT_ID:-${GOOGLE_CLOUD_PROJECT:-}}"
REGION="${REGION:-us-west1}"
BUCKET_NAME="${BUCKET_NAME:-${PROJECT_ID}-x5}"
TOPIC_NAME="${TOPIC_NAME:-x5-transactions}"
DLQ_TOPIC_NAME="${DLQ_TOPIC_NAME:-x5-transactions-dlq}"
SUB_RAW_SINK="${SUB_RAW_SINK:-x5-raw-sink}"
SUB_FEATURES="${SUB_FEATURES:-x5-features}"
BILLING_ACCOUNT="${BILLING_ACCOUNT:-}"
BUDGET_USD="${BUDGET_USD:-50}"

if [[ -z "$PROJECT_ID" ]]; then
  echo "ERROR: Set PROJECT_ID (or GOOGLE_CLOUD_PROJECT) before running." >&2
  exit 2
fi

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

echo "=== 1. Project & APIs ($PROJECT_ID) ==="
run gcloud config set project "$PROJECT_ID"
run gcloud services enable \
  storage.googleapis.com \
  pubsub.googleapis.com \
  bigquery.googleapis.com \
  compute.googleapis.com \
  monitoring.googleapis.com \
  billingbudgets.googleapis.com

if [[ -n "$BILLING_ACCOUNT" ]]; then
  echo "=== 1b. Budget alert (\$${BUDGET_USD}/month) ==="
  run gcloud billing budgets create \
    --billing-account="$BILLING_ACCOUNT" \
    --display-name="x5-uplift-monthly-budget" \
    --budget-amount="${BUDGET_USD}USD" \
    --threshold-rule=percent=0.5 \
    --threshold-rule=percent=0.9 \
    --threshold-rule=percent=1.0 || true
else
  echo "=== 1b. Budget alert skipped (set BILLING_ACCOUNT to enable) ==="
fi

echo "=== 2. Service accounts (least privilege, no keys in repo) ==="
for sa in x5-ingestion x5-pipeline x5-readonly; do
  run gcloud iam service-accounts create "$sa" \
    --display-name="X5 Uplift ${sa#x5-}" || true
done

INGESTION_SA="serviceAccount:x5-ingestion@${PROJECT_ID}.iam.gserviceaccount.com"
PIPELINE_SA="serviceAccount:x5-pipeline@${PROJECT_ID}.iam.gserviceaccount.com"
READONLY_SA="serviceAccount:x5-readonly@${PROJECT_ID}.iam.gserviceaccount.com"

echo "=== 3. Storage bucket & layer layout (gs://${BUCKET_NAME}) ==="
run gcloud storage buckets create "gs://${BUCKET_NAME}" \
  --project="$PROJECT_ID" \
  --location="$REGION" \
  --uniform-bucket-level-access || true

run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="$INGESTION_SA" --role="roles/storage.objectCreator"
run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="$PIPELINE_SA" --role="roles/storage.objectAdmin"
run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="$READONLY_SA" --role="roles/storage.objectViewer"

# Initialize layer prefixes with empty .keep markers so the layout is visible immediately.
LAYERS=(
  "raw/batch"
  "raw_sample"
  "raw/stream/transactions"
  "bronze"
  "silver/transactions"
  "gold/client_features"
  "gold/client_sequences"
  "gold/client_summaries"
  "gold/labels"
  "online/client_features"
  "results"
)
for layer in "${LAYERS[@]}"; do
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] create gs://${BUCKET_NAME}/${layer}/.keep"
  else
    printf '' | gcloud storage cp - "gs://${BUCKET_NAME}/${layer}/.keep"
  fi
done

echo "=== 4. Pub/Sub topics, subscriptions & dead-letter topic ==="
run gcloud pubsub topics create "$TOPIC_NAME" || true
run gcloud pubsub topics create "$DLQ_TOPIC_NAME" || true

for sub in "$SUB_RAW_SINK" "$SUB_FEATURES"; do
  run gcloud pubsub subscriptions create "$sub" \
    --topic="$TOPIC_NAME" \
    --enable-message-ordering \
    --ack-deadline=60 \
    --dead-letter-topic="$DLQ_TOPIC_NAME" \
    --max-delivery-attempts=5 || true
done

run gcloud pubsub topics add-iam-policy-binding "$TOPIC_NAME" \
  --member="$INGESTION_SA" --role="roles/pubsub.publisher"
run gcloud pubsub subscriptions add-iam-policy-binding "$SUB_RAW_SINK" \
  --member="$PIPELINE_SA" --role="roles/pubsub.subscriber"
run gcloud pubsub subscriptions add-iam-policy-binding "$SUB_FEATURES" \
  --member="$PIPELINE_SA" --role="roles/pubsub.subscriber"

echo "=== Done ==="
echo "Bucket:        gs://${BUCKET_NAME}"
echo "Pub/Sub topic: ${TOPIC_NAME} (DLQ: ${DLQ_TOPIC_NAME})"
echo "Subscriptions: ${SUB_RAW_SINK}, ${SUB_FEATURES}"
echo "Reminder: generate SA keys outside the repo if needed; never commit key files."
