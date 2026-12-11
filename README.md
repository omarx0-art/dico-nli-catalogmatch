# CatalogMatch — DiCo-NLI serving demo (free Codespaces deployment)

Directional phrase-relation API (DiCo-NLI Track 1, English) wrapped in the
system-design story of **CatalogMatch**, a catalog-matching startup.

This repository is the *deployment artifact*. It runs unchanged in a free
GitHub Codespace (2 vCPU / 8 GB, public HTTPS URL, 60 core-hours/month, no
payment method) and in a container (see `Dockerfile`) on Cloud Run.

## Run it

1. Open a Codespace on this repo (Code → Codespaces → Create).
2. Wait for `postCreateCommand` to install dependencies and download the
   checkpoint (one-time, a few minutes).
3. The port **7860** is forwarded publicly; the URL looks like
   `https://<codespace-name>-7860.app.github.dev`.
4. The admin token and load-test API key are printed in the Codespace terminal
   by `scripts/serve.sh` (also in `.env` on the VM, never committed).

## Endpoints

- `/` interactive demo, `/dashboard` monitoring + failure switch, `/docs` OpenAPI
- `/predict`, `/predict/batch`
- `/healthz`, `/stats`, `/metrics`
- `/admin/status`, `/admin/mode`, `/admin/reset` (require `X-Admin-Token`)

## Why Codespaces instead of a free PaaS

As of late 2026 Hugging Face Spaces require a paid PRO plan to create Docker
or Gradio compute Spaces, and the other always-on free tiers cap at 512 MB /
0.1 vCPU, which cannot hold a 66 M-parameter transformer. A free Codespace is
the only no-card option that gives 2 real vCPUs and 8 GB, so the *demo* is
honest while the design document maps the identical image to Cloud Run for
production (managed LB, autoscaling, multi-zone).
