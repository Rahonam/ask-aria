"""OpenAPI 3.x spec parser that exposes read-only REST endpoints as LangChain tools."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, create_model

from aria.core.config import AriaSettings, get_settings

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_]+")


class APISpecConfig(BaseModel):
    """Configuration for a registered OpenAPI specification."""

    name: str
    spec_path: Path | None = None
    spec_url: str | None = None
    base_url: str | None = None
    auth_env_var: str | None = None
    auth_header: str | None = None
    auth_prefix: str | None = None
    allowed_methods: list[str] = Field(default_factory=lambda: ["GET"])
    include_tags: list[str] | None = None
    timeout_s: float = 10.0


class APIEndpointInfo(BaseModel):
    """Metadata describing an exposed OpenAPI LangChain tool."""

    api_name: str
    tool_name: str
    method: str
    path: str
    summary: str
    parameters: list[str] = Field(default_factory=list)


def _sanitize_tool_name(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", raw).strip("_").lower()
    return cleaned[:64] or "api_endpoint"


def _openapi_type_to_python(schema: dict[str, Any] | None) -> type[Any]:
    if not schema:
        return str
    t = str(schema.get("type", "string")).lower()
    if t == "integer":
        return int
    if t == "number":
        return float
    if t == "boolean":
        return bool
    return str


def load_openapi_spec(
    config: APISpecConfig,
    *,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Load an OpenAPI 3.x JSON or YAML document from local file or URL."""
    raw_text = ""
    if config.spec_path is not None:
        path = Path(config.spec_path)
        if not path.exists():
            raise FileNotFoundError(f"OpenAPI spec file not found: '{path}'")
        raw_text = path.read_text(encoding="utf-8")
    elif config.spec_url:
        parsed_url = urlparse(config.spec_url)
        if parsed_url.scheme not in {"http", "https"}:
            raise ValueError(f"Unsafe OpenAPI spec URL scheme: {config.spec_url!r}")
        if http_client is not None:
            resp = http_client.get(config.spec_url, timeout=config.timeout_s)
        else:
            resp = httpx.get(config.spec_url, timeout=config.timeout_s)
        resp.raise_for_status()
        raw_text = resp.text
    else:
        raise ValueError(f"APISpecConfig '{config.name}' requires spec_path or spec_url.")

    try:
        loaded = json.loads(raw_text)
    except json.JSONDecodeError:
        loaded = yaml.safe_load(raw_text)

    if not isinstance(loaded, dict) or "paths" not in loaded:
        raise ValueError(f"Invalid OpenAPI spec for '{config.name}': missing 'paths'.")
    return loaded


def build_tools_from_openapi(
    config: APISpecConfig,
    spec: dict[str, Any],
    *,
    http_client: httpx.Client | None = None,
) -> tuple[list[BaseTool], list[APIEndpointInfo]]:
    """Convert allowed OpenAPI path operations into LangChain StructuredTools."""
    servers = spec.get("servers") or []
    default_server = (
        str(servers[0].get("url", ""))
        if servers and isinstance(servers[0], dict)
        else ""
    )
    base_url = (config.base_url or default_server).rstrip("/")
    parsed_base = urlparse(base_url)
    if parsed_base.scheme not in {"http", "https"} or not parsed_base.netloc:
        raise ValueError(
            f"API '{config.name}' requires a valid http/https base_url (got {base_url!r})."
        )

    allowed = {m.upper() for m in config.allowed_methods}
    allowed_tags = {t.lower() for t in config.include_tags} if config.include_tags else None
    resolved_auth_header = config.auth_header
    resolved_auth_prefix = config.auth_prefix
    if resolved_auth_header is None:
        schemes = (spec.get("components") or {}).get("securitySchemes") or {}
        for scheme in schemes.values():
            if (
                isinstance(scheme, dict)
                and str(scheme.get("type", "")).lower() == "apikey"
                and str(scheme.get("in", "")).lower() == "header"
                and scheme.get("name")
            ):
                resolved_auth_header = str(scheme["name"])
                if resolved_auth_prefix is None:
                    resolved_auth_prefix = ""
                break
    resolved_auth_header = resolved_auth_header or "Authorization"
    if resolved_auth_prefix is None:
        resolved_auth_prefix = "Bearer"

    tools: list[BaseTool] = []
    endpoints: list[APIEndpointInfo] = []

    paths = spec.get("paths", {})
    if not isinstance(paths, dict):
        return tools, endpoints

    for path_template, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue
        shared_params = path_item.get("parameters") or []
        for method, operation in path_item.items():
            method_upper = str(method).upper()
            if method_upper not in allowed or not isinstance(operation, dict):
                continue
            if allowed_tags is not None:
                op_tags = {str(t).lower() for t in (operation.get("tags") or [])}
                if not (op_tags & allowed_tags):
                    continue

            op_id = operation.get("operationId") or f"{method_upper.lower()}_{path_template}"
            tool_name = _sanitize_tool_name(f"api_{config.name}_{op_id}")
            summary = str(
                operation.get("summary")
                or operation.get("description")
                or f"{method_upper} {path_template}"
            ).strip()

            merged_params: list[dict[str, Any]] = [
                p
                for p in [*shared_params, *(operation.get("parameters") or [])]
                if isinstance(p, dict) and "name" in p
            ]

            field_defs: dict[str, Any] = {}
            path_param_names: set[str] = set()
            query_param_names: set[str] = set()

            for param in merged_params:
                p_name = str(param["name"])
                p_in = str(param.get("in", "query")).lower()
                if p_in == "path":
                    path_param_names.add(p_name)
                elif p_in == "query":
                    query_param_names.add(p_name)
                else:
                    continue
                p_type = _openapi_type_to_python(param.get("schema"))
                required = bool(param.get("required", p_in == "path"))
                desc = str(param.get("description", f"{p_in} parameter '{p_name}'"))
                if required:
                    field_defs[p_name] = (p_type, Field(description=desc))
                else:
                    field_defs[p_name] = (p_type | None, Field(default=None, description=desc))

            args_model = create_model(f"{tool_name}_Args", **field_defs)

            def _make_caller(
                _method: str = method_upper,
                _path_tpl: str = str(path_template),
                _path_params: set[str] = path_param_names,
                _query_params: set[str] = query_param_names,
            ) -> Any:
                def _call_api(**kwargs: Any) -> str:
                    rendered_path = _path_tpl
                    for key in _path_params:
                        val = kwargs.get(key)
                        if val is None:
                            raise ValueError(f"Missing required path parameter '{key}'.")
                        rendered_path = rendered_path.replace(f"{{{key}}}", str(val))

                    query_dict = {
                        k: kwargs[k]
                        for k in _query_params
                        if kwargs.get(k) is not None
                    }
                    url = f"{base_url}/{rendered_path.lstrip('/')}"
                    headers: dict[str, str] = {"Accept": "application/json"}
                    if config.auth_env_var:
                        token = os.getenv(config.auth_env_var)
                        if token:
                            prefix = f"{resolved_auth_prefix} " if resolved_auth_prefix else ""
                            headers[resolved_auth_header] = f"{prefix}{token}".strip()

                    if http_client is not None:
                        resp = http_client.request(
                            _method,
                            url,
                            params=query_dict,
                            headers=headers,
                            timeout=config.timeout_s,
                        )
                    else:
                        resp = httpx.request(
                            _method,
                            url,
                            params=query_dict,
                            headers=headers,
                            timeout=config.timeout_s,
                        )
                    resp.raise_for_status()
                    text = resp.text.strip()
                    return text[:4000] + ("..." if len(text) > 4000 else "")

                return _call_api

            tool = StructuredTool.from_function(
                func=_make_caller(),
                name=tool_name,
                description=f"[{config.name}] {summary}",
                args_schema=args_model,
            )
            tools.append(tool)
            endpoints.append(
                APIEndpointInfo(
                    api_name=config.name,
                    tool_name=tool_name,
                    method=method_upper,
                    path=str(path_template),
                    summary=summary,
                    parameters=[str(p["name"]) for p in merged_params],
                )
            )

    return tools, endpoints


class APIConnectorRegistry:
    """Registry managing user-connected OpenAPI specs and generated LangChain tools."""

    def __init__(self) -> None:
        self._configs: dict[str, APISpecConfig] = {}
        self._tools: dict[str, list[BaseTool]] = {}
        self._endpoints: dict[str, list[APIEndpointInfo]] = {}

    @classmethod
    def from_settings(cls, settings: AriaSettings | None = None) -> APIConnectorRegistry:
        cfg = settings or get_settings()
        raw = cfg.load_datasources_yaml()
        apis_cfg = raw.get("apis", {})
        registry = cls()
        for item in apis_cfg.get("specs", []) or []:
            if not isinstance(item, dict):
                continue
            spec_cfg = APISpecConfig.model_validate(item)
            registry.register_spec(spec_cfg)
        return registry

    def register_spec(
        self,
        config: APISpecConfig,
        *,
        spec_dict: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> list[APIEndpointInfo]:
        """Register an OpenAPI spec and build read-only LangChain tools."""
        spec = (
            spec_dict
            if spec_dict is not None
            else load_openapi_spec(config, http_client=http_client)
        )
        tools, endpoints = build_tools_from_openapi(
            config,
            spec,
            http_client=http_client,
        )
        self._configs[config.name] = config
        self._tools[config.name] = tools
        self._endpoints[config.name] = endpoints
        return endpoints

    def get_all_tools(self) -> list[BaseTool]:
        """Return all registered OpenAPI LangChain tools."""
        result: list[BaseTool] = []
        for api_tools in self._tools.values():
            result.extend(api_tools)
        return result

    def list_endpoints(self) -> list[APIEndpointInfo]:
        """Return metadata for all registered API endpoints."""
        result: list[APIEndpointInfo] = []
        for eps in self._endpoints.values():
            result.extend(eps)
        return result
