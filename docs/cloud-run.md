# Hosting on Google Cloud Run

Cloud Run builds the `Dockerfile`, starts a container when someone visits and
stops it when nobody is. These steps are written for Windows PowerShell; the
commands are the same in any shell.

## Before you start

- A Google Cloud project with billing switched on. Cloud Run asks for a card
  even when usage stays inside the free allowance.
- The [gcloud CLI](https://cloud.google.com/sdk/docs/install).
- The blank form at `data/forms/f1040.pdf`. `taxorchestra fetch-form` downloads
  the one for the tax year in `taxdata.py`. Use that and not the IRS's own link,
  which each December starts serving the next year's form; the server refuses to
  start on the wrong one.

## Try it locally

```powershell
pip install -e ".[api]"
```

```powershell
uvicorn taxorchestra.api:app
```

Then open <http://127.0.0.1:8000>. Settings in a `.env` file are only read if you
add `--env-file .env`.

## One-time setup

Replace `PROJECT_ID` with your project's ID throughout.

If PowerShell says that running scripts is disabled, type `gcloud.cmd` instead of
`gcloud` in every command here.

```powershell
gcloud auth login
```

```powershell
gcloud config set project PROJECT_ID
```

```powershell
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

Cloud Build runs as the project's default compute account, which needs
permission to build. Find the project number, then grant it:

```powershell
gcloud projects describe PROJECT_ID --format="value(projectNumber)"
```

```powershell
gcloud projects add-iam-policy-binding PROJECT_ID --member="serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com" --role="roles/run.builder"
```

The service itself should run as an account that can do nothing. The default one
can usually edit the whole project.

```powershell
gcloud iam service-accounts create taxorchestra-run
```

Last, in the console, set a **budget alert** under Billing. It sends an email; it
does not stop spending. The limits in the next step cap how fast compute can be
billed: about $70 a month at worst, if something kept the service busy day and
night, with requests and network traffic on top. At demo traffic it stays inside
the free allowance. To stop spending altogether, delete the service (see
[Take it down](#take-it-down)) or switch off billing for the project.

## Deploy

Check what will be uploaded. It should be `src`, a few files from the top folder
and the blank form, and nothing of yours:

```powershell
gcloud meta list-files-for-upload
```

```powershell
gcloud run deploy taxorchestra --source . --region us-central1 --service-account "taxorchestra-run@PROJECT_ID.iam.gserviceaccount.com" --allow-unauthenticated --min-instances 0 --max-instances 1 --concurrency 10 --cpu 1 --memory 2Gi --timeout 90
```

The command prints the address. What the numbers are for:

| Setting | Why |
|---|---|
| `--max-instances 1` | Caps the compute cost: one container, however many visitors. It also keeps the in-memory rate limit and model budget close to exact, though Google may briefly run a second. |
| `--min-instances 0` | Nothing runs, and nothing is billed for compute, while nobody is there. |
| `--memory 2Gi` | Two returns at a time, each capped at 768 MB, plus the server. |
| `--concurrency 10` | The page and its files are served while returns are being prepared. |
| `--timeout 90` | Longer than the app's own limit, so a visitor gets a sentence and not a gateway error. |

## Check it

Open the address, press **Use the sample documents**, then **Fill in the 1040**.
Or, from a shell:

```powershell
curl.exe https://YOUR-SERVICE.run.app/health
```

## Keep storage inside the free allowance

Every deploy stores another image, and images are what eventually cost a few
cents. Save this as `cleanup.json` in your home folder:

```json
[
  {"name": "delete-old", "action": {"type": "Delete"}, "condition": {"tagState": "any"}},
  {"name": "keep-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}}
]
```

```powershell
gcloud artifacts repositories set-cleanup-policies cloud-run-source-deploy --location us-central1 --policy "$HOME/cleanup.json" --no-dry-run
```

## Optional: Gemini for documents the free reader cannot read

Off by default. Documents with a text layer are read by rules, at no cost. With
this on, a PDF the rules cannot read is sent to Gemini on Vertex AI, **which is
billed per call**.

```powershell
gcloud services enable aiplatform.googleapis.com
```

```powershell
gcloud projects add-iam-policy-binding PROJECT_ID --member="serviceAccount:taxorchestra-run@PROJECT_ID.iam.gserviceaccount.com" --role="roles/aiplatform.user"
```

```powershell
gcloud run services update taxorchestra --region us-central1 --update-env-vars "TAXORCHESTRA_API_EXTRACTION_PROVIDER=gemini,GOOGLE_CLOUD_PROJECT=PROJECT_ID,TAXORCHESTRA_API_MODEL_CALLS_PER_DAY=50"
```

There is no API key: the service account is the credential. Once the day's calls
are used up the site carries on with the free reader. The count is kept in
memory, so it starts again whenever the container does.

To turn it off:

```powershell
gcloud run services update taxorchestra --region us-central1 --remove-env-vars TAXORCHESTRA_API_EXTRACTION_PROVIDER
```

## Take it down

```powershell
gcloud run services delete taxorchestra --region us-central1
```

## Updating the pinned versions

`requirements.lock` is generated. After changing a dependency in
`pyproject.toml`, or to pick up security fixes:

```powershell
uv pip compile pyproject.toml --extra api --extra gcp --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes --upgrade -o requirements.lock
```

Run the full test suite afterwards. A new `pypdf` can change what text is found
on the form, and so which box an amount goes in.
