# Client News Screener – Backend

This is the backend service for the Client News Screener FYP project.
It’s built with Python (FastAPI, LangChain) and deployed to Azure.
This repo contains the API, background workers, pipelines, agents, and configuration.

------------------------------------------------------------
## Getting Started

### 1. Clone the repo
```bash
git clone https://fyp-ubs-admin@bitbucket.org/fyp-ubs/fyp-ubs-backend.git
cd fyp-ubs-backend
```
------------------------------------------------------------
### 2. Create a Conda environment (recommended)

If you have environment.yml:
```bash
conda env create -f environment.yml
conda activate ubs
```
This will create an environment named "ubs" with all runtime + dev dependencies installed.

------------------------------------------------------------
### 3. Set up environment variables
Copy the example file:
```bash
cp .env.example .env
# (On Windows PowerShell: copy .env.example .env)
```
Then fill in your API keys, DB URL, Azure Key Vault URI, etc.

------------------------------------------------------------
### 4. Install Git hooks (one-time)
We use pre-commit to enforce formatting, linting, and type checks before commits.
```bash
pre-commit install
```
------------------------------------------------------------
### 5. Run the app

Windows:
```bash
make run
```
MacOS:
```bash
make -f Makefile run
```
Visit: http://localhost:8000/docs

Run the background worker:
```bash
make worker
```
This starts background jobs (ingestion, summarization, advisory, alerts).

------------------------------------------------------------
### 6. Developer commands

make install        -> install runtime deps
make install-dev    -> install dev deps + pre-commit
make fmt            -> auto-format code (ruff/black/isort)
make lint           -> run linter (ruff)
make typecheck      -> run mypy
make test           -> run pytest
make check          -> run all of the above
make docker-build   -> build local Docker images
make docker-up      -> start local stack with docker-compose
make docker-down    -> stop local stack

Tip: Run "make help" to see all available commands.

------------------------------------------------------------
## Tools & Stack

- FastAPI (API)
- LangChain + OpenAI (agents)
- APScheduler (background jobs)
- Azure Key Vault, Cosmos DB, Storage Queue (cloud services)
- SendGrid (alerts)
- pre-commit (Ruff, Black, isort, mypy) for code quality

------------------------------------------------------------
## Notes

- .env is for local dev only. Never commit secrets.
- In staging/prod, secrets are loaded from Azure Key Vault and environment variables.
