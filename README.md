# Ask ARIA — Analytics, Research, and Insights Assistant

**Ask ARIA** is a modular, multi-agent investment research platform built on **LangGraph** and **LangChain**. It enables analysts and advisors to query large fund universes, financial databases, investment committee notes, emails, and research reports in natural language—returning cited, quantitatively verified insights with human-in-the-loop (HITL) governance.

---

## Architecture Overview

Rather than relying on a single monolithic prompt, Ask ARIA orchestrates specialized sub-agents through a stateful **LangGraph** workflow:

```mermaid
flowchart TB
    Query["Analyst Query"] --> Clarify{"Context Clear?"}
    Clarify -- "No (interrupt)" --> UserClarify["Request User Clarification"]
    UserClarify --> Clarify
    Clarify -- "Yes" --> Planner["Planning Router & Supervisor"]

    Planner --> Gen["general_qa_flow Subgraph"]
    Planner --> Spec["specific_funds_flow Subgraph"]

    subgraph Agents["Specialized Sub-Agents"]
        SQL["Structured Data Agent (NL2SQL / APIs)"]
        RAG["Unstructured RAG Agent (Docs / Notes / Emails)"]
        Quant["Analytics & Visualization Agent (Quant Tools / Python)"]
    end

    Gen & Spec <--> Agents
    Agents --> Synth["Synthesize & Personalize Answer"]
    Synth --> Judge["Reflection Check (LLM-as-a-Judge)"]
    Judge -- "Pass" --> Output["Deliver Verified Insights"]
    Judge -- "Escalate (interrupt)" --> Human["Human Specialist Review"] --> Output
```

### Core Components
- **Supervisor & Planning Router:** Classifies query intent, maintains short-term thread checkpoints and long-term memory, and delegates work across modular subgraphs.
- **Structured Data Agent:** Translates natural-language questions into read-only SQL queries (validated before execution) and summarizes metrics across fund databases and APIs.
- **Unstructured Data RAG Agent:** Indexes PDFs, Markdown notes, and `.eml` emails with hierarchical chunking and hybrid retrieval for cited qualitative research.
- **Analytics & Visualization Agent:** Executes quantitative finance calculations, custom OpenAPI tools, and isolated Python analytics for performance attribution and chart specs.
- **Reflection & Human-in-the-Loop:** Evaluates draft responses against retrieved tool outputs via an LLM-as-a-judge step and supports configurable `interrupt()` gates for query confirmation, result review, and escalation.
- **Pluggable Models & Data Sources:** Configure any LLM provider per agent (Ollama, Groq, OpenRouter, OpenAI, Anthropic, vLLM) and connect custom databases, documents, and APIs.

---

## Quickstart

### Prerequisites
- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** for dependency management
- **[Ollama](https://ollama.com/)** running locally with a model installed (default configuration uses `qwen3.5:4b-mlx`), **or** an API key for a cloud provider (`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`)

### 1. Clone & Install
```bash
git clone <your-repo-url> ask-aria
cd ask-aria
make setup
```

To include optional cloud LLM provider integrations (`langchain-groq`, `langchain-openai`, `langchain-anthropic`):
```bash
uv sync --extra dev --extra cloud
```

### 2. Configure Environment (Optional)
```bash
cp .env.example .env
```
By default, Ask ARIA connects to Ollama at `http://127.0.0.1:11434` using `qwen3.5:4b-mlx`. See [Configuration](#configuration) to switch presets or assign different models per agent.

### 3. Seed Sample Dataset
Generate a deterministic local dataset of **2,500 funds**, **90,000 monthly performance records**, **25,000 holdings exposures**, and **105 research documents** (PDF one-pagers, IC meeting notes, analyst emails, and macro briefs):
```bash
make seed
```
You can customize the dataset size and seed via the CLI:
```bash
uv run aria seed --funds 2500 --seed 42
```

### 4. Ingest Research Documents (Hybrid RAG)
Index the seeded PDFs, IC meeting notes, `.eml` emails, and macro briefs (or any custom `.pdf`, `.docx`, `.md`, `.txt`, `.eml` files) into the local Qdrant + BM25 hierarchical store:
```bash
make ingest
```
You can also ingest custom documents with optional metadata tags or inspect hybrid retrieval directly:
```bash
uv run aria ingest path/to/memo.pdf --ticker AGTG --doc-type meeting_notes
uv run aria docs-search "semiconductor concentration liquidity" --ticker AGTG
```

### 5. Verify Setup
Run diagnostics to verify seeded data, Ollama connectivity, structured output parsing, and tool-calling support:
```bash
make doctor
```
Or inspect available model presets and per-agent resolution:
```bash
uv run aria models
```

### 6. Query the Fund Universe (CLI or Web Workspace)
You can interact via the CLI or launch the FastAPI streaming backend + Next.js Analyst Workspace UI:

**Web Workspace (Two terminals):**
```bash
# Terminal 1: Start FastAPI SSE & management API (http://127.0.0.1:8000)
make api

# Terminal 2: Install frontend deps once and start Next.js UI (http://localhost:3000)
cd frontend && npm install && npm run dev
```

**CLI:**
Inspect configured structured data sources and run natural-language queries across structured metrics, unstructured documents, or both:
```bash
uv run aria sources
uv run aria ask "List the top 5 Equity funds by 3-year Sharpe ratio with expense ratio under 0.5%"
uv run aria ask "What concerns did the IC raise about AGTG in Q3 meeting notes?"
uv run aria ask "Show AGTG's 3-year Sharpe ratio and summarize recent IC meeting notes and emails for AGTG"
```

Enable interactive human-in-the-loop (HITL) gates, user-scoped personalization, and node-level trace output:
```bash
uv run aria ask "Show sector exposure for AGTG" --confirm-sql --review-results --trace
uv run aria memory set-pref --user analyst_1 --format concise_bullet_table --metrics "Sharpe, Sortino"
uv run aria memory show --user analyst_1
```

---

## Sample Verification Commands

Use these commands to verify each subsystem after seeding and ingesting data:

```bash
# 1. Verify database, document manifest, Ollama connectivity, and structured/tool smoke checks
uv run aria doctor
uv run aria doctor --skip-llm   # Storage + Ollama check without running an LLM call

# 2. Inspect model presets and per-agent resolution
uv run aria models
uv run aria models --preset local-specialized

# 3. Inspect structured database schemas and registered OpenAPI tools
uv run aria sources
uv run aria apis
uv run aria apis --filter macro
uv run aria apis --filter index-funds

# 4. Verify hybrid vector + BM25 document retrieval and metadata filtering
uv run aria docs-search "semiconductor concentration liquidity" --ticker AGTG
uv run aria docs-search "institutional fee rebate" --doc-type email --top-k 3

# 5. Verify end-to-end LangGraph flows (Subgraphs, Parallel Send, Reflection, Memory, and HITL)
uv run aria graph-diagram
uv run aria ask "List the top 5 Equity funds by 3-year Sharpe ratio with expense ratio under 0.5%" --trace
uv run aria ask "What concerns did the IC raise about AGTG in Q3 meeting notes?" --trace
uv run aria ask "Compare AGTG and AUSV over 24 months on Sortino, alpha, and max drawdown, and plot drawdown" --save-chart data/runtime/drawdown.json --trace
uv run aria ask "Show AGTG's 3-year Sharpe ratio and summarize recent IC meeting notes and emails for AGTG" --trace
uv run aria ask "How is the fund doing?"                          # Triggers clarification interrupt()
uv run aria ask "Show sector exposure for AGTG" --confirm-sql --review-results
uv run aria memory show

# 6. Verify custom OpenAPI tools (Financial Datasets API; requires FINANCIAL_DATASETS_API_KEY in .env)
uv run aria ask "What is the latest US Treasury yield curve snapshot?" --trace
uv run aria ask "Get the current central bank interest rates snapshot for FED" --trace
uv run aria ask "Fetch ETF and index-fund holdings for SPY and summarize top exposures" --trace
uv run aria ask "Get company facts and financial metrics snapshot for NVDA" --trace

# 7. Verify FastAPI streaming API & Web UI
uv run aria serve --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool

# 8. Verify automated evaluations & observability traces
uv run aria eval --mode subsystem --min-score 1.0
uv run aria traces --limit 10
uv run aria traces --stats
curl -s http://127.0.0.1:8000/api/traces/stats | python3 -m json.tool
```

---

## Configuration

### Per-Agent Model Routing
Model presets and role assignments live in [configs/models.yaml](configs/models.yaml). Supported agent roles are `supervisor`, `structured`, `rag`, `analytics`, and `reflection`.

Switch presets via `.env`:
```bash
ARIA_MODEL_PRESET=local-specialized
```
Or override individual agents at the environment level using `provider/model` syntax:
```bash
ARIA_SUPERVISOR_MODEL=groq/llama-3.3-70b-versatile
ARIA_STRUCTURED_MODEL=ollama/qwen2.5-coder:14b
ARIA_RAG_MODEL=ollama/qwen3.5:4b-mlx
```

### Data Sources & Governance
Structured sources, document directories, vector store settings, custom OpenAPI specs (`apis.specs`), and HITL thresholds are configured in [configs/datasources.yaml](configs/datasources.yaml).

### Observability, Evals & Release Tooling
- **Run Traces & Optional Langfuse:** Every CLI (`aria ask`) and FastAPI (`/api/chat/stream`) run appends structured latency, route, SQL, citation, and reflection metrics to `data/runtime/traces.jsonl` (`aria traces --stats`, `GET /api/traces`). Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (or start `docker compose --profile observability up`) to forward traces to Langfuse.
- **Automated Benchmark Suite:** Run deterministic subsystem checks across SQL, RAG, quantitative analytics, safety guardrails, and graph topology (`make eval`) or end-to-end live model runs (`uv run aria eval --mode live --preset local-default --limit 10`) against [evals/golden_dataset.json](evals/golden_dataset.json).
- **LangGraph Studio & Containers:** [langgraph.json](langgraph.json) exports the compiled graph via [studio.py](src/aria/graphs/studio.py); [docker-compose.yml](docker-compose.yml) packages the API, frontend, and optional Langfuse stack.

---

## Development

### Common Commands
```bash
make eval       # Run deterministic golden dataset evals (outputs evals/EVAL_REPORT.md)
make traces     # Display local run trace summary & latency percentiles
make test       # Run pytest suite
make lint       # Run ruff checks
make typecheck  # Run strict mypy type checking
make ci         # Run lint, typecheck, test, and eval together
```

### Repository Layout
```text
ask-aria/
├── .github/workflows/       # GitHub Actions CI (lint, mypy, pytest, evals, frontend build)
├── configs/
│   ├── models.yaml          # Model presets & per-agent defaults
│   └── datasources.yaml     # Data source & HITL configuration
├── evals/
│   ├── golden_dataset.json  # Benchmark suite (SQL, RAG, analytics, safety, routing)
│   └── EVAL_REPORT.md       # Generated evaluation summary report
├── src/aria/
│   ├── agents/              # NL2SQL, Hybrid RAG, ReAct Analytics, and Reflection/Personalization agents
│   ├── analytics/           # Quant finance engine, Vega-Lite chart builders, Python sandbox
│   ├── api/                 # FastAPI SSE streaming, HITL resume, uploads, traces & config API
│   ├── connectors/
│   │   ├── apis/            # OpenAPI 3.x spec loader -> LangChain StructuredTools
│   │   ├── structured/      # DuckDB, SQLite, CSV/Parquet connectors & sqlglot guardrails
│   │   └── unstructured/    # PDF/DOCX/MD/TXT/EML parsers, parent-child chunker, Qdrant+BM25 store
│   ├── core/                # Settings, per-agent ModelFactory & structured-output helpers
│   ├── evals/               # Golden dataset loader & subsystem/live benchmark runner
│   ├── graphs/              # Typed AriaState, general_qa_flow & specific_funds_flow subgraphs, studio
│   ├── memory/              # SQLite checkpointer & BaseStore long-term memory (prefs, feedback, Q&A)
│   ├── observability/       # JSONL run trace recorder & optional Langfuse forwarding
│   ├── seed/                # Deterministic DuckDB & document generator
│   └── cli.py               # Typer CLI (seed, ingest, docs-search, apis, memory, eval, traces, serve, ask)
├── frontend/                # Next.js + Tailwind + Vega-Lite + Mermaid Analyst Workspace UI
├── tests/                   # Unit & integration test suite
├── Dockerfile               # API container image
├── docker-compose.yml       # Optional containerized API, frontend & Langfuse stack
├── langgraph.json           # LangGraph Studio configuration
├── Makefile                 # Developer workflow targets
└── pyproject.toml           # Project metadata, ruff, mypy, pytest config
```

---

## License
MIT
