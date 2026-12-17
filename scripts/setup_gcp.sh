#!/usr/bin/env bash
# Setup Vertex AI (Llama 4 MaaS) cho EvoRobust_SQL trên project GCP mới.
# Usage:  bash scripts/setup_gcp.sh [PROJECT_ID] [--create-key]
set -euo pipefail

PROJECT="${1:-text2sql-demo-516913}"
LOCATION="us-east5"
MODEL="meta/llama-4-maverick-17b-128e-instruct-maas"
ENV_FILE=".env"
CREATE_KEY=false
[[ "${2:-}" == "--create-key" ]] && CREATE_KEY=true

echo "==> Project: $PROJECT"

# 1. gcloud config + ADC
gcloud config set project "$PROJECT"
if ! gcloud auth application-default print-access-token >/dev/null 2>&1; then
  gcloud auth application-default login
fi
gcloud auth application-default set-quota-project "$PROJECT"

# 2. Bật Vertex AI API
gcloud services enable aiplatform.googleapis.com --project="$PROJECT"

# 3. Cập nhật .env
touch "$ENV_FILE"
set_env () {  # set_env KEY VALUE
  if grep -q "^$1=" "$ENV_FILE"; then
    sed -i.bak "s|^$1=.*|$1=$2|" "$ENV_FILE"
  else
    echo "$1=$2" >> "$ENV_FILE"
  fi
}
set_env GOOGLE_CLOUD_PROJECT "$PROJECT"
set_env VERTEX_AI_LOCATION "$LOCATION"
set_env MODEL_NAME "$MODEL"

# 4. Key: tạo mới hoặc gỡ key cũ
if $CREATE_KEY; then
  SA="vertex-runner@$PROJECT.iam.gserviceaccount.com"
  KEY_PATH="$HOME/gcp-keys/vertex-ai-key-$PROJECT.json"
  mkdir -p "$HOME/gcp-keys"
  gcloud iam service-accounts describe "$SA" --project="$PROJECT" >/dev/null 2>&1 \
    || gcloud iam service-accounts create vertex-runner --project="$PROJECT"
  gcloud projects add-iam-policy-binding "$PROJECT" \
    --member="serviceAccount:$SA" --role="roles/aiplatform.user" --condition=None >/dev/null
  gcloud iam service-accounts keys create "$KEY_PATH" --iam-account="$SA"
  set_env GOOGLE_APPLICATION_CREDENTIALS "$KEY_PATH"
  echo "==> Key mới: $KEY_PATH"
else
  sed -i.bak 's|^GOOGLE_APPLICATION_CREDENTIALS=|# GOOGLE_APPLICATION_CREDENTIALS=|' "$ENV_FILE"
  unset GOOGLE_APPLICATION_CREDENTIALS || true
  echo "==> Đã gỡ key cũ, dùng gcloud/ADC"
fi
rm -f "$ENV_FILE.bak"

# 5. Test
echo "==> Testing..."
python tests/test_gemini.py
