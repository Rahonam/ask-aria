"""Vega-Lite v5 chart specification builders for Ask ARIA."""

from __future__ import annotations

from typing import Any

_VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"


def build_vegalite_line_chart(
    *,
    title: str,
    records: list[dict[str, Any]],
    x_field: str = "date",
    y_field: str = "indexed_nav",
    color_field: str | None = "ticker",
    x_title: str = "Date",
    y_title: str = "Indexed Value (Base 100)",
) -> dict[str, Any]:
    """Build a Vega-Lite v5 multi-series line chart specification."""
    encoding: dict[str, Any] = {
        "x": {"field": x_field, "type": "temporal", "title": x_title},
        "y": {"field": y_field, "type": "quantitative", "title": y_title},
        "tooltip": [
            {"field": x_field, "type": "temporal"},
            {"field": y_field, "type": "quantitative", "format": ".2f"},
        ],
    }
    if color_field:
        encoding["color"] = {"field": color_field, "type": "nominal", "title": "Series"}
        encoding["tooltip"].insert(0, {"field": color_field, "type": "nominal"})

    return {
        "$schema": _VEGA_LITE_SCHEMA,
        "title": title,
        "width": 640,
        "height": 320,
        "data": {"values": records},
        "mark": {"type": "line", "point": False, "strokeWidth": 2},
        "encoding": encoding,
    }


def build_vegalite_bar_chart(
    *,
    title: str,
    records: list[dict[str, Any]],
    x_field: str,
    y_field: str,
    color_field: str | None = None,
    x_title: str = "",
    y_title: str = "",
) -> dict[str, Any]:
    """Build a Vega-Lite v5 bar chart specification."""
    encoding: dict[str, Any] = {
        "x": {"field": x_field, "type": "nominal", "title": x_title or x_field, "sort": "-y"},
        "y": {"field": y_field, "type": "quantitative", "title": y_title or y_field},
        "tooltip": [
            {"field": x_field, "type": "nominal"},
            {"field": y_field, "type": "quantitative", "format": ".2f"},
        ],
    }
    if color_field:
        encoding["color"] = {"field": color_field, "type": "nominal"}

    return {
        "$schema": _VEGA_LITE_SCHEMA,
        "title": title,
        "width": 560,
        "height": 300,
        "data": {"values": records},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": encoding,
    }


def build_vegalite_scatter_chart(
    *,
    title: str,
    records: list[dict[str, Any]],
    x_field: str = "annualized_volatility_pct",
    y_field: str = "cagr_pct",
    label_field: str = "ticker",
    x_title: str = "Annualized Volatility (%)",
    y_title: str = "CAGR (%)",
) -> dict[str, Any]:
    """Build a Vega-Lite v5 risk-return scatter plot specification."""
    return {
        "$schema": _VEGA_LITE_SCHEMA,
        "title": title,
        "width": 560,
        "height": 320,
        "data": {"values": records},
        "layer": [
            {
                "mark": {"type": "point", "filled": True, "size": 110},
                "encoding": {
                    "x": {"field": x_field, "type": "quantitative", "title": x_title},
                    "y": {"field": y_field, "type": "quantitative", "title": y_title},
                    "color": {"field": label_field, "type": "nominal"},
                    "tooltip": [
                        {"field": label_field, "type": "nominal"},
                        {"field": x_field, "type": "quantitative", "format": ".2f"},
                        {"field": y_field, "type": "quantitative", "format": ".2f"},
                    ],
                },
            },
            {
                "mark": {"type": "text", "align": "left", "dx": 7, "dy": -5},
                "encoding": {
                    "x": {"field": x_field, "type": "quantitative"},
                    "y": {"field": y_field, "type": "quantitative"},
                    "text": {"field": label_field, "type": "nominal"},
                },
            },
        ],
    }
