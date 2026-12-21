"""CLI entrypoints for Ask ARIA setup, seeding, and local diagnostics."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import duckdb
import typer
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import Command
from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import StructuredConnectorRegistry
from aria.connectors.unstructured import HybridDocumentStore
from aria.core.config import get_settings
from aria.core.models import AgentRole, ModelFactory
from aria.evals import format_eval_markdown, run_live_evals, run_subsystem_evals
from aria.graphs import build_aria_graph
from aria.memory import AriaMemoryManager, SqliteStore, create_checkpointer, create_memory_store
from aria.observability import LocalTraceRecorder, NodeTraceRecord, RunTraceRecord
from aria.seed import seed_all

app = typer.Typer(name="aria", help="Ask ARIA - Multi-agent investment research CLI.")
memory_app = typer.Typer(name="memory", help="Inspect and manage Ask ARIA long-term memory.")
app.add_typer(memory_app, name="memory")
console = Console()


class _SmokeCheckAnswer(BaseModel):
    fund_ticker: str = Field(description="Ticker extracted from the prompt")
    asset_class: Literal["Equity", "Fixed Income", "Multi-Asset", "Alternatives", "ESG"]


@tool
def _lookup_fund_fee(ticker: str) -> str:
    """Look up the expense ratio in basis points for a given fund ticker."""
    return f"{ticker}: 35 bps"


@app.command()
def seed(
    funds: int = typer.Option(2500, "--funds", "-n", help="Number of funds to generate."),
    seed_value: int = typer.Option(42, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Seed local DuckDB fund universe and unstructured research documents."""
    settings = get_settings()
    console.print(
        f"[bold cyan]Seeding Ask ARIA dataset[/bold cyan] "
        f"({funds} funds, seed={seed_value})..."
    )
    summary = seed_all(
        duckdb_path=settings.duckdb_path,
        docs_dir=settings.docs_dir,
        num_funds=funds,
        seed=seed_value,
    )
    table = Table(title="Seed Summary")
    table.add_column("Artifact", style="cyan")
    table.add_column("Count / Location", style="green")
    table.add_row("DuckDB File", str(summary.duckdb_path))
    table.add_row("Funds", f"{summary.funds_count:,}")
    table.add_row("Performance Rows", f"{summary.performance_rows:,}")
    table.add_row("Holdings Exposure Rows", f"{summary.holdings_rows:,}")
    table.add_row("Status History Rows", f"{summary.status_history_rows:,}")
    table.add_row("Documents Dir", str(summary.docs_dir))
    table.add_row("Generated Documents", f"{summary.documents_count:,}")
    console.print(table)


@app.command()
def models(
    preset: str | None = typer.Option(None, "--preset", "-p", help="Inspect a specific preset."),
) -> None:
    """Show available presets and resolved per-agent models."""
    factory = ModelFactory()
    active = preset or factory.active_preset_name

    presets_table = Table(title="Configured Presets")
    presets_table.add_column("Preset", style="cyan")
    presets_table.add_column("Active", style="magenta")
    presets_table.add_column("Description")
    for name, desc in factory.list_presets().items():
        presets_table.add_row(name, "yes" if name == active else "", desc)
    console.print(presets_table)

    roles: tuple[AgentRole, ...] = ("supervisor", "structured", "rag", "analytics", "reflection")
    role_table = Table(title=f"Per-Agent Model Resolution ({active})")
    role_table.add_column("Agent Role", style="cyan")
    role_table.add_column("Provider", style="yellow")
    role_table.add_column("Model", style="green")
    role_table.add_column("Temp")
    role_table.add_column("num_ctx")
    for role in roles:
        spec = factory.resolve_spec(role, preset_name=active)
        role_table.add_row(
            role,
            spec.provider,
            spec.model,
            str(spec.temperature),
            str(spec.num_ctx),
        )
    emb = factory.resolve_embedding_spec(preset_name=active)
    role_table.add_row("embeddings", emb.provider, emb.model, "-", "-")
    console.print(role_table)


@app.command()
def doctor(
    skip_llm: bool = typer.Option(False, "--skip-llm", help="Skip live LLM smoke test."),
) -> None:
    """Verify local storage, seed data, Ollama connectivity, and model tool/JSON capability."""
    settings = get_settings()
    factory = ModelFactory(settings)

    console.print(f"[bold]Active preset:[/bold] {factory.active_preset_name}")

    # 1. Check DuckDB & Docs
    if settings.duckdb_path.exists():
        con = duckdb.connect(str(settings.duckdb_path), read_only=True)
        try:
            row = con.execute("SELECT COUNT(*) FROM funds").fetchone()
            fund_count = row[0] if row else 0
        finally:
            con.close()
        console.print(
            f"[green]OK[/green] DuckDB seeded: {fund_count:,} funds at {settings.duckdb_path}"
        )
    else:
        console.print(
            f"[yellow]WARN[/yellow] DuckDB not found at {settings.duckdb_path}. Run: aria seed"
        )

    manifest_path = settings.docs_dir / "manifest.json"
    if manifest_path.exists():
        docs = json.loads(manifest_path.read_text(encoding="utf-8"))
        console.print(
            f"[green]OK[/green] Documents manifest: {len(docs)} files in {settings.docs_dir}"
        )
    else:
        console.print(
            f"[yellow]WARN[/yellow] Docs manifest missing at {manifest_path}. Run: aria seed"
        )

    # 2. Check Ollama
    health = factory.check_ollama_health()
    if not health.reachable:
        console.print(f"[red]FAIL[/red] Ollama unreachable at {health.base_url}: {health.error}")
        raise typer.Exit(code=1)

    console.print(
        f"[green]OK[/green] Ollama reachable at {health.base_url} "
        f"({len(health.installed_models)} model(s) installed)"
    )
    if health.missing_models:
        console.print(
            f"[red]FAIL[/red] Missing required Ollama model(s): {', '.join(health.missing_models)}"
        )
        raise typer.Exit(code=1)

    if skip_llm:
        return

    # 3. Smoke test structured output + tool calling on default supervisor model
    llm = factory.get_chat_model("supervisor")
    spec = factory.resolve_spec("supervisor")
    console.print(f"Running structured-output smoke test on {spec.provider}/{spec.model}...")
    structured_llm = llm.with_structured_output(_SmokeCheckAnswer)
    parsed = structured_llm.invoke(
        "Extract fund_ticker and asset_class for: "
        "Aria Global Tech Growth Fund (ticker AGTG) is an Equity fund."
    )
    if not isinstance(parsed, _SmokeCheckAnswer) or parsed.fund_ticker.upper() != "AGTG":
        console.print(f"[red]FAIL[/red] Unexpected structured output: {parsed}")
        raise typer.Exit(code=1)
    console.print(f"[green]OK[/green] Structured output: {parsed.model_dump()}")

    console.print(f"Running tool-calling smoke test on {spec.provider}/{spec.model}...")
    bound = llm.bind_tools([_lookup_fund_fee])
    ai_msg = bound.invoke("Call _lookup_fund_fee for ticker AGTG.")
    tool_calls = getattr(ai_msg, "tool_calls", []) or []
    if not tool_calls:
        console.print(
            f"[yellow]WARN[/yellow] Model did not emit native tool_calls "
            f"(content={ai_msg.content!r}). "
            "JSON fallback wrappers will be used where needed."
        )
    else:
        tc = tool_calls[0]
        console.print(f"[green]OK[/green] Tool call emitted: {tc['name']}({tc['args']})")


@app.command()
def sources() -> None:
    """List configured structured data sources and table schemas."""
    settings = get_settings()
    registry = StructuredConnectorRegistry.from_settings(settings)
    for info in registry.list_sources():
        console.print(
            f"[bold cyan]{info['name']}[/bold cyan] "
            f"({info['type']}, dialect={info['dialect']}) — {info['description']}"
        )
        src = registry.get(info["name"])
        for tbl in src.list_tables():
            cols = ", ".join(f"{c.name}:{c.data_type}" for c in tbl.columns)
            console.print(f"  • [green]{tbl.name}[/green] ({tbl.row_count:,} rows): {cols}")


@app.command()
def ingest(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="File or directory to ingest (defaults to configured docs_dir).",
        ),
    ] = None,
    ticker: str | None = typer.Option(None, "--ticker", help="Optional fund ticker metadata tag."),
    fund_id: str | None = typer.Option(None, "--fund-id", help="Optional fund ID tag (ARIA-XXXX)."),
    doc_type: str | None = typer.Option(
        None,
        "--doc-type",
        help="Optional doc type tag (one_pager, meeting_notes, email, macro_brief).",
    ),
) -> None:
    """Ingest PDF, DOCX, Markdown, TXT, and EML documents into the hybrid RAG store."""
    settings = get_settings()
    target = path or settings.docs_dir
    override = {
        k: v
        for k, v in {
            "ticker": ticker.upper() if ticker else None,
            "fund_id": fund_id.upper() if fund_id else None,
            "doc_type": doc_type.lower() if doc_type else None,
        }.items()
        if v is not None
    }
    store = HybridDocumentStore.from_settings(settings)
    try:
        console.print(f"[bold cyan]Ingesting documents from[/bold cyan] {target}...")
        summary = store.ingest_path(target, metadata_override=override or None)
        totals = store.stats()
    finally:
        store.close()

    table = Table(title="Document Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", style="green")
    table.add_row("Files Scanned", str(summary.files_scanned))
    table.add_row("Files Indexed", str(summary.files_indexed))
    table.add_row("Files Skipped (Unchanged)", str(summary.files_skipped_unchanged))
    table.add_row("New Parent Chunks", str(summary.parent_chunks))
    table.add_row("New Child Chunks", str(summary.child_chunks))
    table.add_row("Total Indexed Documents", str(totals["documents"]))
    table.add_row("Total Parent Sections", str(totals["parent_chunks"]))
    console.print(table)


@app.command("docs-search")
def docs_search(
    query: str = typer.Argument(..., help="Search query for unstructured research documents."),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Number of parent passages to return."),
    ticker: str | None = typer.Option(None, "--ticker", help="Filter by fund ticker."),
    doc_type: str | None = typer.Option(None, "--doc-type", help="Filter by document type."),
) -> None:
    """Run hybrid vector + BM25 search over ingested research documents."""
    settings = get_settings()
    store = HybridDocumentStore.from_settings(settings)
    try:
        passages = store.search(
            query,
            top_k=top_k,
            ticker=ticker,
            doc_type=doc_type,
        )
    finally:
        store.close()

    if not passages:
        console.print("[yellow]No matching document passages found.[/yellow]")
        return

    for idx, passage in enumerate(passages, start=1):
        via = "+".join(passage.matched_via)
        console.print(
            Panel(
                passage.text,
                title=f"#{idx} {passage.format_citation()} (score={passage.score}, via={via})",
                subtitle=f"type={passage.doc_type} | ticker={passage.ticker or 'N/A'}",
                border_style="magenta",
            )
        )


@app.command()
def apis(
    filter_text: Annotated[
        str | None,
        typer.Option("--filter", "-f", help="Filter endpoints by path, tool name, or summary."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Maximum number of endpoints to display."),
    ] = 25,
) -> None:
    """List registered custom OpenAPI specs and exposed LangChain tools."""
    settings = get_settings()
    registry = APIConnectorRegistry.from_settings(settings)
    endpoints = registry.list_endpoints()
    if filter_text:
        needle = filter_text.strip().lower()
        endpoints = [
            ep
            for ep in endpoints
            if needle in ep.path.lower()
            or needle in ep.tool_name.lower()
            or needle in ep.summary.lower()
        ]
    if not endpoints:
        console.print(
            "[yellow]No matching OpenAPI endpoints found.[/yellow] "
            "Check `apis.specs` in configs/datasources.yaml."
        )
        return

    total = len(endpoints)
    shown = endpoints[:limit]
    table = Table(title=f"Registered OpenAPI Endpoints (showing {len(shown)} of {total})")
    table.add_column("API", style="cyan")
    table.add_column("Tool Name", style="green")
    table.add_column("Method")
    table.add_column("Path")
    table.add_column("Parameters")
    for ep in shown:
        table.add_row(
            ep.api_name,
            ep.tool_name,
            ep.method,
            ep.path,
            ", ".join(ep.parameters) or "-",
        )
    console.print(table)


@memory_app.command("show")
def memory_show(
    user_id: Annotated[
        str, typer.Option("--user", "-u", help="Analyst user ID.")
    ] = "default_analyst",
    query: Annotated[str, typer.Option("--query", "-q", help="Optional recall query.")] = "",
) -> None:
    """Display saved analyst preferences, human feedback, and Q&A history."""
    settings = get_settings()
    store = create_memory_store(settings.memory_db)
    try:
        mgr = AriaMemoryManager(store)
        ctx = mgr.recall_context(user_id, query, limit=10)
    finally:
        if isinstance(store, SqliteStore):
            store.close()

    console.print(
        Panel(
            json.dumps(ctx.preferences, indent=2) if ctx.preferences else "No saved preferences.",
            title=f"Preferences ({user_id})",
            border_style="cyan",
        )
    )
    if ctx.feedback_notes:
        console.print(
            Panel(
                "\n".join(f"• {n}" for n in ctx.feedback_notes),
                title="Human Feedback Memory",
                border_style="yellow",
            )
        )
    if ctx.historic_qa:
        lines = [f"• [bold]{h['query']}[/bold]\n  {h['summary']}" for h in ctx.historic_qa]
        console.print(
            Panel(
                "\n".join(lines),
                title=f"Historic Q&A ({len(ctx.historic_qa)})",
                border_style="green",
            )
        )


@memory_app.command("set-pref")
def memory_set_pref(
    user_id: Annotated[
        str, typer.Option("--user", "-u", help="Analyst user ID.")
    ] = "default_analyst",
    preferred_format: Annotated[
        str | None,
        typer.Option("--format", help="Preferred output style, e.g. concise_bullet_table."),
    ] = None,
    preferred_metrics: Annotated[
        str | None,
        typer.Option("--metrics", help="Preferred metrics, e.g. 'Sharpe, Sortino, Max Drawdown'."),
    ] = None,
) -> None:
    """Save analyst preferences in long-term BaseStore memory."""
    settings = get_settings()
    store = create_memory_store(settings.memory_db)
    try:
        mgr = AriaMemoryManager(store)
        merged = mgr.update_preferences(
            user_id,
            {
                "preferred_format": preferred_format,
                "preferred_metrics": preferred_metrics,
            },
        )
    finally:
        if isinstance(store, SqliteStore):
            store.close()
    console.print(f"[green]OK[/green] Updated preferences for {user_id}: {merged}")


@app.command("graph-diagram")
def graph_diagram() -> None:
    """Print the compiled LangGraph Mermaid topology including nested subgraphs."""
    settings = get_settings()
    graph = build_aria_graph(
        model_factory=ModelFactory(settings),
        registry=StructuredConnectorRegistry.from_settings(settings),
        api_registry=APIConnectorRegistry.from_settings(settings),
        checkpointer=create_checkpointer(None),
        store=create_memory_store(None),
    )
    console.print(graph.get_graph(xray=True).draw_mermaid())


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Start the Ask ARIA FastAPI streaming backend server."""
    import uvicorn

    console.print(
        f"[bold cyan]Starting Ask ARIA API[/bold cyan] at http://{host}:{port} "
        "(docs at /docs)"
    )
    uvicorn.run("aria.api.app:create_app", factory=True, host=host, port=port, reload=reload)


@app.command()
def ask(
    query: str = typer.Argument(..., help="Natural-language investment research question."),
    user_id: str = typer.Option(
        "default_analyst",
        "--user",
        "-u",
        help="Analyst user ID for long-term memory personalization.",
    ),
    thread_id: str | None = typer.Option(
        None,
        "--thread",
        "-t",
        help="Conversation thread ID for persistent checkpointing.",
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        "-s",
        help="Structured data source name from datasources.yaml.",
    ),
    confirm_sql: bool = typer.Option(
        False,
        "--confirm-sql",
        help="Pause for human confirmation before executing generated SQL.",
    ),
    review_results: bool = typer.Option(
        False,
        "--review-results",
        help="Pause for human review of intermediate tool outputs before synthesis.",
    ),
    reflect: bool = typer.Option(
        True,
        "--reflect/--no-reflect",
        help="Run LLM-as-a-judge reflection verification before delivering answer.",
    ),
    summarize: bool = typer.Option(
        True,
        "--summarize/--no-summarize",
        help="Summarize turn and save to long-term BaseStore memory.",
    ),
    preset: str | None = typer.Option(
        None,
        "--preset",
        "-p",
        help="Override model preset from configs/models.yaml.",
    ),
    show_sql: bool = typer.Option(True, "--show-sql/--no-sql", help="Display generated SQL."),
    save_chart: Annotated[
        Path | None,
        typer.Option(
            "--save-chart",
            help="Optional JSON file path to save generated Vega-Lite chart spec(s).",
        ),
    ] = None,
    show_trace: bool = typer.Option(
        False,
        "--trace/--no-trace",
        help="Display LangGraph node execution trace.",
    ),
) -> None:
    """Ask ARIA an investment research question using the LangGraph orchestrator."""
    settings = get_settings()
    if preset:
        settings.model_preset = preset
    factory = ModelFactory(settings)
    registry = StructuredConnectorRegistry.from_settings(settings)
    doc_store = HybridDocumentStore.from_settings(settings)
    api_registry = APIConnectorRegistry.from_settings(settings)
    checkpointer = create_checkpointer(settings.checkpoint_db)
    store = create_memory_store(settings.memory_db)
    tracer = LocalTraceRecorder(
        settings.traces_path,
        langfuse_public_key=settings.langfuse_public_key,
        langfuse_secret_key=settings.langfuse_secret_key,
        langfuse_host=settings.langfuse_host,
    )
    started_at = time.monotonic()
    last_tick = started_at
    recorded_nodes: list[NodeTraceRecord] = []
    try:
        graph = build_aria_graph(
            model_factory=factory,
            registry=registry,
            doc_store=doc_store,
            api_registry=api_registry,
            checkpointer=checkpointer,
            store=store,
            enable_reflection=reflect,
            enable_summarization=summarize,
        )

        tid = thread_id or str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": tid}}
        next_input: Any = {
            "messages": [HumanMessage(content=query)],
            "user_id": user_id,
            "thread_id": tid,
            "user_query": query,
            "selected_source": source or registry.default_source,
            "hitl_confirm_sql": confirm_sql,
            "hitl_review_results": review_results,
            "enable_reflection": reflect,
            "enable_summarization": summarize,
            "clarification_resolved": False,
        }

        while True:
            interrupt_payload: Any = None
            for update in graph.stream(next_input, config=config, stream_mode="updates"):
                now = time.monotonic()
                step_ms = int((now - last_tick) * 1000)
                last_tick = now
                if "__interrupt__" in update and update["__interrupt__"]:
                    interrupt_payload = update["__interrupt__"][0]
                    continue
                for node_name in update:
                    recorded_nodes.append(NodeTraceRecord(node=str(node_name), elapsed_ms=step_ms))
                    console.print(f"[dim]• completed node:[/dim] [cyan]{node_name}[/cyan]")

            if interrupt_payload is None:
                break

            value = getattr(interrupt_payload, "value", interrupt_payload)
            kind = value.get("type") if isinstance(value, dict) else None

            if kind == "clarification_needed":
                console.print(
                    Panel(
                        str(value.get("question", "Please clarify your request.")),
                        title="Clarification Needed",
                        border_style="yellow",
                    )
                )
                answer = typer.prompt("Your clarification")
                next_input = Command(resume=answer)
            elif kind == "toolcall_userconfirm":
                console.print(
                    Panel(
                        Syntax(str(value.get("sql", "")), "sql", theme="monokai", word_wrap=True),
                        title=f"Confirm SQL ({value.get('source_name', '')})",
                        subtitle=str(value.get("explanation", "")),
                        border_style="cyan",
                    )
                )
                choice = typer.prompt("Execute this SQL? [y/n/edit]", default="y").strip().lower()
                if choice in {"e", "edit"}:
                    edited = typer.prompt("Enter edited SQL")
                    next_input = Command(resume={"approved": True, "edited_sql": edited})
                elif choice in {"y", "yes"}:
                    next_input = Command(resume={"approved": True})
                else:
                    next_input = Command(resume={"approved": False, "reason": "Declined via CLI."})
            elif kind == "toolresult_userreview":
                preview_parts = [
                    f"{k}: {v}"
                    for k, v in value.items()
                    if k != "type" and v
                ]
                console.print(
                    Panel(
                        "\n\n".join(preview_parts) or "Tool execution completed.",
                        title="Review Intermediate Tool Results",
                        border_style="yellow",
                    )
                )
                fb = typer.prompt(
                    "Proceed with these results? [y/feedback]",
                    default="y",
                ).strip()
                if fb.lower() in {"y", "yes", ""}:
                    next_input = Command(resume={"approved": True})
                else:
                    next_input = Command(resume={"approved": True, "feedback": fb})
            elif kind == "human_review":
                console.print(
                    Panel(
                        f"Score: {value.get('score')}\n"
                        f"Reason: {value.get('reason')}\n"
                        f"Critique: {value.get('critique')}\n\n"
                        f"Draft Answer:\n{value.get('draft_answer')}",
                        title="Human Specialist Review Escalation",
                        border_style="red",
                    )
                )
                choice = (
                    typer.prompt("Action? [approve/edit/reject]", default="approve")
                    .strip()
                    .lower()
                )
                if choice in {"e", "edit"}:
                    edited_ans = typer.prompt("Enter revised final answer")
                    next_input = Command(
                        resume={"approved": True, "edited_answer": edited_ans}
                    )
                elif choice in {"a", "approve", "y", "yes"}:
                    next_input = Command(resume={"approved": True})
                else:
                    next_input = Command(
                        resume={"approved": False, "feedback": "Rejected by specialist."}
                    )
            else:
                reply = typer.prompt(f"Input required ({value})")
                next_input = Command(resume=reply)

        snapshot = graph.get_state(config)
        result: dict[str, Any] = dict(snapshot.values)
        total_ms = int((time.monotonic() - started_at) * 1000)
        structured_res = result.get("structured_result") or {}
        rag_res = result.get("rag_result") or {}
        analytics_res = result.get("analytics_result") or {}
        refl_res = result.get("reflection") or {}
        tracer.record(
            RunTraceRecord(
                source="cli",
                thread_id=tid,
                user_id=user_id,
                preset=factory.active_preset_name,
                query=query,
                route=result.get("route"),
                status="completed",
                total_ms=total_ms,
                nodes=recorded_nodes,
                reflection_score=refl_res.get("overall_score"),
                reflection_passed=refl_res.get("passed"),
                sql_executed=structured_res.get("sql"),
                tools_used=list(analytics_res.get("tools_used") or []),
                citations_count=len(rag_res.get("citations") or []),
                artifacts_count=len(result.get("artifacts") or []),
            )
        )
    except Exception as exc:
        tracer.record(
            RunTraceRecord(
                source="cli",
                thread_id=thread_id or "cli-error",
                user_id=user_id,
                preset=factory.active_preset_name,
                query=query,
                status="error",
                total_ms=int((time.monotonic() - started_at) * 1000),
                nodes=recorded_nodes,
                error=str(exc),
            )
        )
        raise
    finally:
        doc_store.close()
        if isinstance(store, SqliteStore):
            store.close()

    structured = result.get("structured_result") or {}
    if show_sql and structured.get("sql"):
        console.print(
            Panel(
                Syntax(str(structured["sql"]), "sql", theme="monokai", word_wrap=True),
                title=(
                    f"Executed SQL ({structured.get('source_name', '')}, "
                    f"{structured.get('row_count', 0)} row(s))"
                ),
                border_style="blue",
            )
        )

    rag = result.get("rag_result") or {}
    citations = rag.get("citations") or []
    if citations:
        cite_lines = [
            f"• {escape(str(c['citation_tag']))} "
            f"({c['doc_type']}, score={c['score']}): {escape(str(c['excerpt']))}"
            for c in citations
        ]
        console.print(
            Panel(
                "\n".join(cite_lines),
                title=f"Retrieved Documents ({len(citations)} passage(s))",
                border_style="magenta",
            )
        )

    analytics = result.get("analytics_result") or {}
    artifacts = result.get("artifacts") or []
    if analytics or artifacts:
        tools_used = ", ".join(analytics.get("tools_used") or []) or "none"
        chart_titles = [
            str(a.get("spec", {}).get("title", "Chart"))
            for a in artifacts
            if a.get("type") == "vegalite_chart"
        ]
        lines = [f"• Tools invoked: {tools_used}"]
        if chart_titles:
            lines.append(f"• Charts generated ({len(chart_titles)}): {', '.join(chart_titles)}")
        if save_chart and artifacts:
            save_chart.parent.mkdir(parents=True, exist_ok=True)
            payload_to_save = (
                artifacts[0]["spec"]
                if len(artifacts) == 1
                else [a["spec"] for a in artifacts]
            )
            save_chart.write_text(json.dumps(payload_to_save, indent=2), encoding="utf-8")
            lines.append(f"• Saved chart spec(s) to: {save_chart}")
        console.print(
            Panel(
                "\n".join(lines),
                title="Analytics & Visualization",
                border_style="cyan",
            )
        )

    reflection = result.get("reflection") or {}
    if reflection and not reflection.get("skipped"):
        status_label = "PASSED" if reflection.get("passed") else "FLAGGED"
        console.print(
            Panel(
                f"Status: {status_label} | Score: {reflection.get('overall_score')} | "
                f"Retries: {result.get('reflection_retry_count', 0)}\n"
                f"Critique: {reflection.get('critique', '')}",
                title="Quality & Reflection Judge",
                border_style="green" if reflection.get("passed") else "red",
            )
        )

    console.print(
        Panel(
            str(result.get("final_answer") or "No answer generated."),
            title=f"Ask ARIA (thread={tid[:8]})",
            border_style="green",
        )
    )

    if show_trace:
        console.print("[bold]Trace Events:[/bold]")
        for event in result.get("trace_events", []):
            console.print(f"  • {event}")


@app.command("traces")
def traces_cmd(
    limit: Annotated[int, typer.Option("--limit", "-n", help="Recent traces to show.")] = 15,
    stats: Annotated[bool, typer.Option("--stats", help="Show aggregate latency stats.")] = False,
) -> None:
    """Inspect local JSONL run traces and latency/reflection statistics."""
    settings = get_settings()
    tracer = LocalTraceRecorder(settings.traces_path)
    if stats:
        st = tracer.summary_stats()
        console.print(
            Panel(
                f"Total runs: {st.total_runs} (completed={st.completed_runs}, "
                f"interrupted={st.interrupted_runs}, error={st.error_runs})\n"
                f"Avg latency: {st.avg_latency_ms:.1f} ms | "
                f"P95 latency: {st.p95_latency_ms:.1f} ms\n"
                f"Avg reflection score: {st.avg_reflection_score}\n"
                f"Routes: {st.route_counts}",
                title=f"Observability Summary ({settings.traces_path})",
                border_style="cyan",
            )
        )
        return

    items = tracer.list_recent(limit=limit)
    if not items:
        console.print(f"[yellow]No traces recorded yet at {settings.traces_path}.[/yellow]")
        return

    table = Table(title=f"Recent Runs (showing {len(items)})")
    table.add_column("Run", style="cyan")
    table.add_column("Source", style="blue")
    table.add_column("Route", style="magenta")
    table.add_column("Status")
    table.add_column("Latency", justify="right")
    table.add_column("Refl", justify="right")
    table.add_column("Query")
    for item in items:
        refl_str = (
            f"{item.reflection_score:.2f}" if item.reflection_score is not None else "—"
        )
        table.add_row(
            item.run_id[:8],
            item.source,
            item.route or "—",
            item.status,
            f"{item.total_ms}ms",
            refl_str,
            item.query[:60],
        )
    console.print(table)


@app.command("eval")
def eval_cmd(
    mode: Annotated[
        Literal["subsystem", "live"],
        typer.Option("--mode", help="Run deterministic subsystem checks or full live graph."),
    ] = "subsystem",
    dataset: Annotated[
        Path,
        typer.Option("--dataset", help="Path to golden benchmark JSON."),
    ] = Path("evals/golden_dataset.json"),
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="Preset name for live evaluation."),
    ] = None,
    category: Annotated[
        list[str] | None,
        typer.Option("--category", "-c", help="Filter to one or more categories."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Maximum number of cases to execute."),
    ] = None,
    min_score: Annotated[
        float,
        typer.Option("--min-score", help="Minimum pass rate [0..1] required to succeed."),
    ] = 0.8,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Write raw JSON eval report to path."),
    ] = Path("evals/results/latest_eval.json"),
    md_out: Annotated[
        Path | None,
        typer.Option("--md-out", help="Write Markdown eval report to path."),
    ] = Path("evals/EVAL_REPORT.md"),
) -> None:
    """Run Ask ARIA's automated evaluation suite against the golden dataset."""
    settings = get_settings()
    cat_set = set(category) if category else None
    if mode == "live":
        summary = run_live_evals(
            dataset_path=dataset,
            settings=settings,
            preset=preset,
            categories=cat_set,
            limit=limit,
        )
    else:
        summary = run_subsystem_evals(
            dataset_path=dataset,
            settings=settings,
            categories=cat_set,
            limit=limit,
        )

    table = Table(title=f"Ask ARIA Evaluation ({summary.mode} | preset={summary.preset})")
    table.add_column("Category", style="cyan")
    table.add_column("Passed", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Avg Latency", justify="right")
    for cat, stats in sorted(summary.category_breakdown.items()):
        table.add_row(
            cat,
            str(stats["passed"]),
            str(stats["total"]),
            f"{stats['pass_rate'] * 100:.1f}%",
            f"{stats['avg_score']:.3f}",
            f"{stats['avg_latency_ms']:.1f}ms",
        )
    console.print(table)
    console.print(
        f"[bold]Overall:[/bold] {summary.passed_cases}/{summary.total_cases} passed "
        f"({summary.pass_rate * 100:.1f}%), avg_score={summary.avg_score:.3f}, "
        f"avg_latency={summary.avg_latency_ms:.1f}ms"
    )

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    if md_out:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(format_eval_markdown(summary), encoding="utf-8")
        console.print(f"[dim]Report written to {md_out}[/dim]")

    if summary.pass_rate < min_score:
        console.print(
            f"[red]Eval pass rate {summary.pass_rate:.2%} below threshold {min_score:.2%}[/red]"
        )
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
