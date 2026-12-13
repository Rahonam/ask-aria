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

To include optional cloud LLM provider integrations (`langchain-groq`, `langchain-openai`, `langchain-anthropic`) or local `fastembed` embeddings:
```bash
uv sync --extra dev --extra cloud --extra embeddings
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

### 4. Verify Setup
Run diagnostics to verify seeded data, Ollama connectivity, structured output parsing, and tool-calling support:
```bash
make doctor
```
Or inspect available model presets and per-agent resolution:
```bash
uv run aria models
```

### 5. Query the Fund Universe
Inspect configured structured data sources and run a natural-language query through the LangGraph orchestrator:
```bash
uv run aria sources
uv run aria ask "List the top 5 Equity funds by 3-year Sharpe ratio with expense ratio under 0.5%"
```

Enable interactive human-in-the-loop (HITL) SQL approval and node-level trace output:
```bash
uv run aria ask "Show sector exposure for AGTG" --confirm-sql --trace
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
Structured sources, document directories, vector store settings, and HITL thresholds are configured in [configs/datasources.yaml](configs/datasources.yaml).

---

## Development

### Common Commands
```bash
make test       # Run pytest suite
make lint       # Run ruff checks
make typecheck  # Run strict mypy type checking
```

### Current Repository Layout
```text
ask-aria/
├── configs/
│   ├── models.yaml          # Model presets & per-agent defaults
│   └── datasources.yaml     # Data source & HITL configuration
├── src/aria/
│   ├── agents/              # Structured Data NL2SQL agent & HITL gates
│   ├── connectors/
│   │   └── structured/      # DuckDB, SQLite, CSV/Parquet connectors & sqlglot guardrails
│   ├── core/                # Settings, per-agent ModelFactory & structured-output helpers
│   ├── graphs/              # Typed AriaState & LangGraph orchestrator
│   ├── memory/              # SQLite / in-memory LangGraph checkpointers
│   ├── seed/                # Deterministic DuckDB & document generator
│   └── cli.py               # Typer CLI (seed, models, doctor, sources, ask)
├── tests/                   # Unit & integration test suite
├── Makefile                 # Developer workflow targets
└── pyproject.toml           # Project metadata, ruff, mypy, pytest config
```

---

## License
MIT
