# Deploying MEDIC ASTRO to Google Cloud Run

The app is a single Gradio container. Everything else it uses (Pinecone, Turso, Tavily, OpenRouter, DeepSeek) is a hosted service, so nothing else needs to be provisioned on GCP.

## What is protected

- The whole app sits behind a Gradio login (`APP_USERNAME` / `APP_PASSWORD`). The image sets `REQUIRE_LOGIN=true`, so it **refuses to start** without them.
- The clearance level and user ID in the UI are chosen by whoever is logged in. Treat the login as the only access control. That is acceptable for synthetic data; it is not acceptable for real patient or salary data.
- For a stronger Google-account login, put Cloud Run behind Identity-Aware Proxy instead (see the end of this file).

## One-time setup

```bash
PROJECT_ID=your-project-id
REGION=me-central1            # pick a region near you
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com secretmanager.googleapis.com
```

Create one secret per setting. Paste the value, then press Ctrl-D (it does not appear in your shell history):

```bash
for NAME in OPENROUTER_API_KEY PINECONE_API_KEY DEEPSEEK_API_KEY TAVILY_API_KEY \
            TURSO_DATABASE_URL TURSO_AUTH_TOKEN TURSO_PATIENTS_URL TURSO_PATIENTS_TOKEN \
            APP_USERNAME APP_PASSWORD; do
  echo "Value for $NAME:"; gcloud secrets create $NAME --data-file=-
done
```

Let the Cloud Run service account read them:

```bash
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format='value(projectNumber)')
for NAME in OPENROUTER_API_KEY PINECONE_API_KEY DEEPSEEK_API_KEY TAVILY_API_KEY \
            TURSO_DATABASE_URL TURSO_AUTH_TOKEN TURSO_PATIENTS_URL TURSO_PATIENTS_TOKEN \
            APP_USERNAME APP_PASSWORD; do
  gcloud secrets add-iam-policy-binding $NAME \
    --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
    --role=roles/secretmanager.secretAccessor
done
```

## Deploy

Run from the repository root (Cloud Build uses the `Dockerfile`):

```bash
gcloud run deploy medic-astro \
  --source . --region $REGION \
  --allow-unauthenticated \
  --max-instances 1 --min-instances 1 --session-affinity \
  --memory 1Gi --timeout 3600 \
  --set-secrets "OPENROUTER_API_KEY=OPENROUTER_API_KEY:latest,PINECONE_API_KEY=PINECONE_API_KEY:latest,DEEPSEEK_API_KEY=DEEPSEEK_API_KEY:latest,TAVILY_API_KEY=TAVILY_API_KEY:latest,TURSO_DATABASE_URL=TURSO_DATABASE_URL:latest,TURSO_AUTH_TOKEN=TURSO_AUTH_TOKEN:latest,TURSO_PATIENTS_URL=TURSO_PATIENTS_URL:latest,TURSO_PATIENTS_TOKEN=TURSO_PATIENTS_TOKEN:latest,APP_USERNAME=APP_USERNAME:latest,APP_PASSWORD=APP_PASSWORD:latest"
```

`--allow-unauthenticated` only lets the browser reach the page; the Gradio login is what keeps people out. The command prints the service URL.

### Why one instance

The default checkpointer is a SQLite file on the instance's own disk. One always-on instance (`--min-instances 1 --max-instances 1`) keeps conversations and pending human reviews alive between requests. Restarting or redeploying clears them.

## Optional: PostgreSQL checkpoints (several instances, survives restarts)

1. Create a Cloud SQL for PostgreSQL instance and a database, then a secret `CHECKPOINT_DATABASE_URL`, for example `postgresql://USER:PASSWORD@/DB?host=/cloudsql/PROJECT:REGION:INSTANCE`.
2. Build with the extra packages: the `Dockerfile` has `ARG WITH_POSTGRES`. With `gcloud run deploy --source` use a Cloud Build config or build the image yourself with `--build-arg WITH_POSTGRES=true`.
3. Add `--add-cloudsql-instances PROJECT:REGION:INSTANCE` and `CHECKPOINT_DATABASE_URL=CHECKPOINT_DATABASE_URL:latest` to `--set-secrets`, and remove the one-instance limits.

The app creates its checkpoint tables on first start. Gradio streaming also needs requests from one browser to reach the same instance, so keep `--session-affinity` on.

## Updating, logs, cost

```bash
gcloud run deploy medic-astro --source . --region $REGION      # redeploy (same flags are remembered)
gcloud run services logs read medic-astro --region $REGION --limit 50
```

An always-on instance (`--min-instances 1`) is billed continuously. Set a budget alert in Billing. To stop paying, delete the service: `gcloud run services delete medic-astro --region $REGION`.

## Stronger login: Identity-Aware Proxy

Remove `--allow-unauthenticated` and deploy with `--iap` (Cloud Run IAP), then grant each person the *IAP-secured Web App User* role. Users then sign in with their Google account before they ever see the Gradio login. Setup details: https://cloud.google.com/run/docs/securing/identity-aware-proxy-cloud-run
