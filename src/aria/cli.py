"""CLI entrypoints for Ask ARIA setup, seeding, and local diagnostics."""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal

import duckdb
import typer
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import Command
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from aria.connectors.structured import StructuredConnectorRegistry
from aria.core.config import get_settings
from aria.core.models import AgentRole, ModelFactory
from aria.graphs import build_aria_graph
from aria.memory import create_checkpointer
from aria.seed import seed_all

app = typer.Typer(name="aria", help="Ask ARIA - Multi-agent investment research CLI.")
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
def ask(
    query: str = typer.Argument(..., help="Natural-language investment research question."),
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
    preset: str | None = typer.Option(
        None,
        "--preset",
        "-p",
        help="Override model preset from configs/models.yaml.",
    ),
    show_sql: bool = typer.Option(True, "--show-sql/--no-sql", help="Display generated SQL."),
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
    checkpointer = create_checkpointer(settings.checkpoint_db)
    graph = build_aria_graph(
        model_factory=factory,
        registry=registry,
        checkpointer=checkpointer,
    )

    tid = thread_id or str(uuid.uuid4())
    config: RunnableConfig = {"configurable": {"thread_id": tid}}
    next_input: Any = {
        "messages": [HumanMessage(content=query)],
        "user_query": query,
        "selected_source": source or registry.default_source,
        "hitl_confirm_sql": confirm_sql,
        "clarification_resolved": False,
    }

    while True:
        interrupt_payload: Any = None
        for update in graph.stream(next_input, config=config, stream_mode="updates"):
            if "__interrupt__" in update and update["__interrupt__"]:
                interrupt_payload = update["__interrupt__"][0]
                continue
            for node_name in update:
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
        else:
            reply = typer.prompt(f"Input required ({value})")
            next_input = Command(resume=reply)

    snapshot = graph.get_state(config)
    result: dict[str, Any] = dict(snapshot.values)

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


if __name__ == "__main__":
    app()
