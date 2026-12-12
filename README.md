# RadarRFC

RadarRFC ranks newly active GitHub repositories for your codebase with a two-stage recommender. A stateful LangGraph 1.x agent checks each candidate's license, installation, and import in a two-phase Docker workflow. It drafts an RFC for a passing candidate and pauses for human approval. Sandbox failures and human decisions feed back into an online LinUCB bandit.

[![MLOps CI](https://github.com/shamikhan005/radarRFC/actions/workflows/mlops-ci.yml/badge.svg)](https://github.com/shamikhan005/radarRFC/actions/workflows/mlops-ci.yml)
## Architecture & Live Workspace

![RadarRFC System Architecture](docs/architecture.png)

![RadarRFC Live Workspace and Under-the-Hood Inspector](docs/workspace.png)

## Empirical Benchmarks

### Offline Two-Stage RecSys Benchmark

The benchmark uses **47,746 real interactions** from all 24 UTC hours of GH Archive on **2025-05-01**, with zero synthetic events. Ingestion keeps the earliest `WatchEvent` or `ForkEvent` for each actor, repository, and event type. Train, validation, and test windows follow event time (70/15/15 by row count, with tied timestamps kept together).

| Model | Val NDCG@10 | Val Recall@50 | Test NDCG@10 | Test Recall@50 | Test MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PopularityRecommender | 0.03158 | 0.11628 | 0.02844 | 0.09765 | 0.03646 |
| ItemCooccurrenceRecommender | 0.04934 | 0.13571 | 0.03353 | 0.10082 | 0.04135 |
| Stage-1 Hybrid (RRF) | 0.03152 | 0.12108 | 0.02778 | 0.09746 | 0.03666 |
| Full Two-Stage (Two-Tower + LightGBM LambdaRank) | **0.05315** | 0.13243 | **0.03732** | **0.12087** | **0.04421** |

#### Paired test results

Each delta is Full Two-Stage (training seed 42) minus the baseline on the same **3,159 test users**. We resampled users with replacement 1,000 times (seed 42). The intervals use the 2.5th and 97.5th percentiles. Two-sided p-values use the centered bootstrap distribution with a plus-one correction and no adjustment for multiple comparisons.

| Baseline | Test metric | Delta | 95% CI | p-value |
| --- | --- | ---: | ---: | ---: |
| PopularityRecommender | NDCG@10 | +0.008886 | [+0.005383, +0.012413] | 0.000999 |
| ItemCooccurrenceRecommender | NDCG@10 | +0.003789 | [+0.001256, +0.006247] | 0.001998 |
| PopularityRecommender | Recall@50 | +0.023221 | [+0.016946, +0.029900] | 0.000999 |
| ItemCooccurrenceRecommender | Recall@50 | +0.020042 | [+0.014246, +0.026320] | 0.000999 |

All four intervals exclude zero on this split. They capture variation across test users for a fixed set of fitted models. The smallest reportable p-value with this correction is 0.000999.

#### Full Two-Stage training stability

We retrained on the same temporal split with three seeds. The last column reports the mean and sample standard deviation across fits.

| Metric | Seed 42 | Seed 43 | Seed 44 | Mean ± sample std |
| --- | ---: | ---: | ---: | ---: |
| Val NDCG@10 | 0.053146 | 0.052921 | 0.051342 | 0.052470 ± 0.000983 |
| Test NDCG@10 | 0.037321 | 0.037397 | 0.035532 | 0.036750 ± 0.001056 |
| Test Recall@50 | 0.120867 | 0.120024 | 0.121648 | 0.120846 ± 0.000812 |

This command reproduces both tables locally without logging or promoting a model.

```sh
uv run python -m evals.recsys_uncertainty --interactions data/processed/interactions.parquet --repos data/processed/repos.parquet
```

### Automated 5-Gate CI/CD Suite

The [MLOps CI workflow](.github/workflows/mlops-ci.yml) runs five jobs on pushes and pull requests to the main branches.

| Gate | What it checks |
| --- | --- |
| `lint-type-unit` | Ruff checks the repository. mypy checks `shared/`, `services/`, and `evals/`. The non-Docker pytest suite reported **159 passed, 3 deselected**. |
| `agent-trajectory-gate` | **25/25** deterministic LangGraph trajectories passed. They enforce the license allowlist, retry cap, and zero GitHub writes before approval. This job also tests the web client. |
| `recsys-regression-gate` | **7,284** real interactions in a `k=4` activity core (92.3 KB including repo metadata, zero synthetic rows). Test NDCG@10 was **0.08388** for two-stage, **0.07689** for co-occurrence, and **0.04623** for popularity. |
| `docker-sandbox-gate` | Three live Linux container tests cover a clean `uv` install, a dependency conflict, and outbound network isolation under `--network=none`. |
| `web-build-gate` | Node 22 runs `npm ci`, `npx tsc --noEmit`, and the Next.js production build. |

## Limitations

- **Proxy offline objective.** Watch and fork events measure developer interest across GitHub. We have no human-labeled evaluation of whether a library fits a specific prompt and codebase.
- **Single-day snapshot.** The offline benchmark covers one 24-hour GH Archive window on 2025-05-01. Absolute NDCG@10 scores are modest, as is typical with sparse implicit feedback over a large catalog. The intervals cannot tell us how results vary across days.
- **Scope of sandbox checks.** The agent checks the license allowlist, then Docker checks dependency resolution, installation, and an air-gapped import. The smoke script comes from a template or an LLM. A passing import does not establish that the library works as the RFC claims.
- **Limited online bandit traffic.** Unit tests and local runs exercise LinUCB updates. We have no production team traffic to measure their effect on recommendations.

## Key Engineering Decisions

- **Sandbox checks.** Phase A uses `uv` to resolve the candidate against the target dependencies and install it in an ephemeral environment. Phase B mounts that environment read-only and runs the smoke test with `--network=none`, measuring import latency and peak RSS. Each container wait has a 120-second default timeout. The pure-Python `critic_router` requires an allowed license, a clean resolution, and a passing smoke test. Each failure, including a timeout, sends `sandbox_fail` with reward `-1.0` before trying the next candidate within the retry limit.
- **Durable approval and idempotent retries.** A LangGraph 1.x `interrupt()` presents the draft and sandbox reports for review. SQLite checkpoints preserve that decision point across server restarts. Revision returns to drafting. Only approval reaches the GitHub publishing `task()`, whose checkpointed result lets a feedback retry reuse the issue URL.
- **Online learning and shadow scoring.** LinUCB shares the ranker’s ten features (`d=10`). Each sandbox failure, approval, or rejection updates its state in a SQLite WAL transaction. An optional Challenger scores the same request after the response is sent and records Kendall’s tau-b and top-five overlap (Jaccard).
- **Promotion on real data.** MLflow rejected `candidate_v1` at **0.04241** validation NDCG@10. Its retriever saw only the earlier `train_base` window and missed recent activity. Refitting Stage 1 through the end of training and combining two-tower, co-occurrence, and popularity candidates with reciprocal rank fusion (RRF) earned Champion at **0.05315** validation / **0.03732** test NDCG@10. The benchmark pins a pre-drop-off archive day with observed repository metadata. Ingestion aborts an hour if malformed candidate events exceed 5%.
- **Serving cold-start queries.** When enough candidates qualify, serving narrows the pool by Python language, allowed license, and a five-star minimum to favor canonical repositories. TF-IDF prompt retrieval adds relevant repos for ad hoc queries, including users with no interaction history.
- **Observability.** Each FastAPI service exposes its own Prometheus registry at `/metrics`. The agent stores per-node latency in SQLite and serves each run’s spans at `/v1/runs/{run_id}/trace`. Optional Langfuse tracing uses the Langfuse SDK and credentials from the environment.

## Quickstart

### 1. Install dependencies and build the sandbox

Start at the repository root with **uv, Python 3.12, Docker running Linux containers, and Node.js 22**.

```sh
uv sync
docker build -f infra/sandbox.Dockerfile -t radar-rfc-sandbox:py312 .
```

### 2. Configure drafting and publication

On first setup, copy the environment template from the repository root.

```sh
cp .env.example .env
```

The launch command below uses `--drafter-mode template --github-dry-run` for a zero-key run. To use an LLM, switch to `--drafter-mode llm` and set `GROQ_API_KEY` for the Groq free tier or `OPENAI_API_KEY` for OpenAI. For OpenAI, remove the template’s Groq-specific `RADAR_LLM_MODEL` setting to use the adapter’s OpenAI default. For live issue publishing, set `GITHUB_TOKEN` with issue-write access to the target and omit `--github-dry-run`.

### 3. Ingest the benchmark day and train the Champion

```sh
uv run python -m services.ingestion.gh_archive --start 2025-05-01T00:00:00+00:00 --hours 24 --out-dir data/processed --min-user-interactions 2 --min-repo-interactions 2
uv run python -m services.recsys.train --interactions data/processed/interactions.parquet --repos data/processed/repos.parquet --promote
```

Training prints the four-model comparison and logs runs to MLflow. Look for `Promotion gate: champion`. The default gate writes `data/artifacts/champion` only when both validation and test NDCG@10 beat the selected baseline run for the same input digest.

### 4. Launch the three services

Start each block in a separate terminal at the repository root.

**RecSys API · port 8001**

```sh
uv run python -m services.recsys.api --champion-dir data/artifacts/champion --port 8001
```

**Agent API · port 8002**

```sh
uv run --env-file .env python -m services.agent.api --recsys-url http://127.0.0.1:8001 --port 8002 --drafter-mode template --github-dry-run
```

**Web workspace · port 3000**

```sh
cd services/web
npm ci
npm run dev
```

Open the [live workspace](http://127.0.0.1:3000), enter a target GitHub URL or local path and the capability you need, then select **Run pipeline**. A passing candidate opens an RFC for review. Approving in dry-run mode writes the draft to `data/rfc_outbox/`.

### 5. Test the pipeline and inspect telemetry

Run these checks from the repository root. The regression command uses the two checked-in Parquet files.

```sh
uv run ruff check .
uv run mypy shared/ services/ evals/
uv run pytest -m "not docker" -q
uv run pytest evals/test_agent_trajectories.py -q
uv run python -m evals.recsys_regression --interactions evals/fixtures/real_gh_sample.parquet --repos evals/fixtures/real_repos_sample.parquet
uv run pytest -m docker -v
```

Compare the training runs in [MLflow on port 5001](http://127.0.0.1:5001) after starting the UI from the root.

```sh
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

With both APIs running, scrape Prometheus counters and timings or inspect recent feedback and shadow comparisons.

```sh
curl http://127.0.0.1:8001/metrics
curl http://127.0.0.1:8002/metrics
curl http://127.0.0.1:8001/v1/telemetry
```

## Repository Structure

```text
.
├── shared/              Cross-service Pydantic schemas
├── services/
│   ├── ingestion/       GH Archive parsing, validation, and Parquet export
│   ├── recsys/          Retrieval, ranking, MLflow promotion, bandit, and serving API
│   ├── agent/           LangGraph, Docker harness, approval API, and GitHub publisher
│   └── web/             Next.js run workspace and inspector
├── tests/               Unit, API, and live Docker tests
├── evals/               Agent trajectories, real-data fixtures, and ranking regression
├── infra/               Sandbox Dockerfile
├── docs/                System architecture and workspace images
└── .github/             CI workflow
```

[MIT License](LICENSE)
