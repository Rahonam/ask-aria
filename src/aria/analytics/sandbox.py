"""Restricted subprocess Python sandbox for quantitative modeling."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_ALLOWED_IMPORTS = frozenset(
    {
        "collections",
        "datetime",
        "functools",
        "itertools",
        "json",
        "math",
        "numpy",
        "pandas",
        "statistics",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)


class SandboxSecurityError(ValueError):
    """Raised when sandboxed Python code violates AST security constraints."""


class SandboxResult(BaseModel):
    """Output captured from executing Python analytics in the sandbox."""

    ok: bool
    stdout: str = ""
    result: Any = None
    chart_spec: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: int = 0


def validate_python_code(code: str) -> None:
    """Perform static AST validation to block unsafe imports, builtins, and dunder access."""
    if not code.strip():
        raise SandboxSecurityError("Python code cannot be empty.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Python syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS:
                    raise SandboxSecurityError(f"Import '{alias.name}' is not allowed in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod not in _ALLOWED_IMPORTS:
                raise SandboxSecurityError(
                    f"Import from '{node.module}' is not allowed in sandbox."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(
                    f"Builtin call '{node.func.id}()' is not allowed in sandbox."
                )
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxSecurityError(
                f"Dunder attribute access '{node.attr}' is not allowed in sandbox."
            )


def run_sandboxed_python(
    code: str,
    *,
    data: Any = None,
    timeout_s: float = 10.0,
) -> SandboxResult:
    """Validate and execute Python analytics code inside a temporary isolated subprocess."""
    validate_python_code(code)

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="aria_sandbox_") as tmpdir:
        tmp = Path(tmpdir)
        input_path = tmp / "input.json"
        output_path = tmp / "output.json"
        script_path = tmp / "run_analytics.py"

        input_path.write_text(json.dumps(data if data is not None else []), encoding="utf-8")

        wrapper = textwrap.dedent(
            f"""
            import json
            import math
            import statistics
            import numpy as np
            import pandas as pd

            with open({str(input_path)!r}, "r", encoding="utf-8") as _f:
                data = json.load(_f)

            df = pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame()
            result = None
            chart = None

            {textwrap.indent(code, "            ").lstrip()}

            def _to_json_safe(obj):
                if isinstance(obj, pd.DataFrame):
                    return obj.to_dict(orient="records")
                if isinstance(obj, pd.Series):
                    return obj.to_dict()
                if hasattr(obj, "item"):
                    return obj.item()
                if isinstance(obj, dict):
                    return {{str(k): _to_json_safe(v) for k, v in obj.items()}}
                if isinstance(obj, (list, tuple)):
                    return [_to_json_safe(v) for v in obj]
                return obj

            _payload = {{
                "result": _to_json_safe(result),
                "chart": _to_json_safe(chart) if isinstance(chart, dict) else None,
            }}
            with open({str(output_path)!r}, "w", encoding="utf-8") as _out:
                json.dump(_payload, _out, default=str)
            """
        )
        script_path.write_text(wrapper, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env={"PATH": "", "HOME": tmpdir, "MPLBACKEND": "Agg"},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed = int((time.monotonic() - started) * 1000)
            return SandboxResult(
                ok=False,
                error=f"Execution timed out after {timeout_s:.1f}s.",
                duration_ms=elapsed,
            )

        elapsed = int((time.monotonic() - started) * 1000)
        if proc.returncode != 0:
            err_text = (proc.stderr or proc.stdout or "Sandbox execution failed.").strip()
            return SandboxResult(
                ok=False,
                stdout=proc.stdout.strip(),
                error=err_text[-1200:],
                duration_ms=elapsed,
            )

        parsed_result: Any = None
        parsed_chart: dict[str, Any] | None = None
        if output_path.exists():
            raw_out = json.loads(output_path.read_text(encoding="utf-8"))
            parsed_result = raw_out.get("result")
            parsed_chart = raw_out.get("chart")

        return SandboxResult(
            ok=True,
            stdout=proc.stdout.strip()[:2000],
            result=parsed_result,
            chart_spec=parsed_chart,
            duration_ms=elapsed,
        )
