# The web API, for Cloud Run or any other container host. See docs/cloud-run.md.
#
# The blank 1040 is not in the repository. Run `taxorchestra fetch-form` first,
# or the COPY below has nothing to copy.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TAXORCHESTRA_CACHE=sqlite \
    TAXORCHESTRA_CACHE_PATH=/app/cache/mapping.sqlite

WORKDIR /app

# Exact versions, checked against their hashes. In its own layer so that a code
# change does not reinstall them.
COPY requirements.lock ./
RUN pip install --require-hashes -r requirements.lock

# Named one by one, never `COPY . .`: a working copy of this project is where
# people keep tax documents.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .
COPY data/forms/f1040.pdf ./data/forms/f1040.pdf

RUN useradd --system --no-create-home app && mkdir cache && chown app cache
USER app

# Resolve the form's fields now, so that no visitor waits for it.
RUN taxorchestra map --provider fixture > /dev/null

# Cloud Run sends SIGTERM and allows ten seconds. `exec` makes uvicorn the
# process that hears it. The access log is off because Cloud Run keeps its own.
CMD exec uvicorn taxorchestra.api:app --host 0.0.0.0 --port ${PORT:-8080} \
    --no-access-log --timeout-graceful-shutdown 8
