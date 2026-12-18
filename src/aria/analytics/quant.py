"""Deterministic quantitative finance calculations backed by structured fund data."""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field

from aria.connectors.structured import StructuredConnectorRegistry

_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")


def _sanitize_identifier(identifier: str) -> str:
    cleaned = identifier.strip().upper()
    if not _IDENT_RE.match(cleaned):
        raise ValueError(f"Invalid fund identifier or ticker: {identifier!r}")
    return cleaned


class FundRiskMetrics(BaseModel):
    """Comprehensive risk-adjusted performance and benchmark analytics for a fund."""

    fund_id: str
    ticker: str
    fund_name: str
    benchmark_name: str
    months_analyzed: int
    cumulative_return_pct: float
    cagr_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float
    peak_date: str
    trough_date: str
    alpha_ann_pct: float
    beta: float
    tracking_error_pct: float
    information_ratio: float


class ExposureBucket(BaseModel):
    """Single sector or region active weight row."""

    bucket: str
    fund_weight_pct: float
    benchmark_weight_pct: float
    active_weight_pct: float


class ExposureAttribution(BaseModel):
    """Sector and regional active weight breakdown for a fund."""

    fund_id: str
    ticker: str
    fund_name: str
    active_share_sector_pct: float
    sector_breakdown: list[ExposureBucket] = Field(default_factory=list)
    region_breakdown: list[ExposureBucket] = Field(default_factory=list)


def compute_risk_metrics_from_series(
    *,
    fund_id: str,
    ticker: str,
    fund_name: str,
    benchmark_name: str,
    dates: list[str],
    monthly_returns_pct: list[float],
    benchmark_returns_pct: list[float],
    risk_free_annual: float = 0.042,
) -> FundRiskMetrics:
    """Compute deterministic risk-adjusted metrics from monthly return percentages."""
    n = len(monthly_returns_pct)
    if n < 2 or n != len(benchmark_returns_pct) or n != len(dates):
        raise ValueError("Need at least 2 aligned monthly return observations.")

    rets = [r / 100.0 for r in monthly_returns_pct]
    b_rets = [b / 100.0 for b in benchmark_returns_pct]

    cum = math.prod(1.0 + r for r in rets) - 1.0
    cagr = (1.0 + cum) ** (12.0 / n) - 1.0

    mean_r = sum(rets) / n
    mean_b = sum(b_rets) / n
    var_r = sum((r - mean_r) ** 2 for r in rets) / (n - 1)
    vol_ann = math.sqrt(var_r) * math.sqrt(12.0)

    sharpe = (cagr - risk_free_annual) / vol_ann if vol_ann > 1e-9 else 0.0

    rf_m = (1.0 + risk_free_annual) ** (1.0 / 12.0) - 1.0
    downside_sq = [min(0.0, r - rf_m) ** 2 for r in rets]
    downside_dev = math.sqrt(sum(downside_sq) / n) * math.sqrt(12.0)
    sortino = (cagr - risk_free_annual) / downside_dev if downside_dev > 1e-9 else 0.0

    # Max drawdown + peak/trough dates
    wealth = 100.0
    peak_wealth = 100.0
    candidate_peak_date = dates[0]
    peak_date = dates[0]
    trough_date = dates[0]
    max_dd = 0.0
    for dt, r in zip(dates, rets, strict=True):
        wealth *= 1.0 + r
        if wealth >= peak_wealth:
            peak_wealth = wealth
            candidate_peak_date = dt
        dd = (wealth - peak_wealth) / peak_wealth
        if dd < max_dd:
            max_dd = dd
            peak_date = candidate_peak_date
            trough_date = dt

    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    # Benchmark regression (Beta, Jensen's Alpha, Tracking Error, Information Ratio)
    var_b = sum((b - mean_b) ** 2 for b in b_rets) / (n - 1)
    cov_rb = sum((r - mean_r) * (b - mean_b) for r, b in zip(rets, b_rets, strict=True)) / (n - 1)
    beta = cov_rb / var_b if var_b > 1e-12 else 0.0
    alpha_ann = ((mean_r - rf_m) - beta * (mean_b - rf_m)) * 12.0

    active_rets = [r - b for r, b in zip(rets, b_rets, strict=True)]
    mean_active = sum(active_rets) / n
    var_active = sum((a - mean_active) ** 2 for a in active_rets) / (n - 1)
    tracking_error = math.sqrt(var_active) * math.sqrt(12.0)
    info_ratio = (mean_active * 12.0) / tracking_error if tracking_error > 1e-9 else 0.0

    return FundRiskMetrics(
        fund_id=fund_id,
        ticker=ticker,
        fund_name=fund_name,
        benchmark_name=benchmark_name,
        months_analyzed=n,
        cumulative_return_pct=round(cum * 100.0, 2),
        cagr_pct=round(cagr * 100.0, 2),
        annualized_volatility_pct=round(vol_ann * 100.0, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        calmar_ratio=round(calmar, 3),
        peak_date=peak_date,
        trough_date=trough_date,
        alpha_ann_pct=round(alpha_ann * 100.0, 2),
        beta=round(beta, 3),
        tracking_error_pct=round(tracking_error * 100.0, 2),
        information_ratio=round(info_ratio, 3),
    )


class QuantEngine:
    """Queries structured fund data and runs deterministic financial analytics."""

    def __init__(
        self,
        registry: StructuredConnectorRegistry,
        source_name: str | None = None,
    ) -> None:
        self.registry = registry
        self.source_name = source_name

    def _resolve_fund(self, ticker_or_id: str) -> dict[str, Any]:
        ident = _sanitize_identifier(ticker_or_id)
        src = self.registry.get(self.source_name)
        sql = (
            "SELECT fund_id, ticker, fund_name, benchmark_name, asset_class, "
            "expense_ratio_pct, aum_millions, status "
            f"FROM funds WHERE UPPER(ticker) = '{ident}' OR UPPER(fund_id) = '{ident}' LIMIT 1"
        )
        res = src.execute_read_only(sql, max_rows=1)
        if not res.rows:
            raise ValueError(f"Fund not found for identifier '{ticker_or_id}'.")
        return res.rows[0]

    def get_fund_risk_metrics(self, ticker_or_id: str, *, months: int = 36) -> FundRiskMetrics:
        """Compute full risk-adjusted and benchmark metrics over the trailing N months."""
        months = max(2, min(120, int(months)))
        fund = self._resolve_fund(ticker_or_id)
        src = self.registry.get(self.source_name)
        sql = (
            "SELECT as_of_date, monthly_return_pct, benchmark_return_pct "
            f"FROM fund_performance_history WHERE fund_id = '{fund['fund_id']}' "
            f"ORDER BY as_of_date DESC LIMIT {months}"
        )
        res = src.execute_read_only(sql, max_rows=months)
        rows = list(reversed(res.rows))
        return compute_risk_metrics_from_series(
            fund_id=str(fund["fund_id"]),
            ticker=str(fund["ticker"]),
            fund_name=str(fund["fund_name"]),
            benchmark_name=str(fund["benchmark_name"]),
            dates=[str(r["as_of_date"]) for r in rows],
            monthly_returns_pct=[float(r["monthly_return_pct"]) for r in rows],
            benchmark_returns_pct=[float(r["benchmark_return_pct"]) for r in rows],
        )

    def compare_funds(self, tickers: list[str], *, months: int = 36) -> list[FundRiskMetrics]:
        """Compute side-by-side risk metrics for multiple funds."""
        return [self.get_fund_risk_metrics(t, months=months) for t in tickers]

    def get_performance_series(
        self,
        tickers: list[str],
        *,
        months: int = 36,
    ) -> list[dict[str, Any]]:
        """Build normalized base-100 cumulative return and drawdown series for charting."""
        months = max(2, min(120, int(months)))
        src = self.registry.get(self.source_name)
        records: list[dict[str, Any]] = []

        for ident in tickers:
            fund = self._resolve_fund(ident)
            sql = (
                "SELECT as_of_date, monthly_return_pct "
                f"FROM fund_performance_history WHERE fund_id = '{fund['fund_id']}' "
                f"ORDER BY as_of_date DESC LIMIT {months}"
            )
            res = src.execute_read_only(sql, max_rows=months)
            rows = list(reversed(res.rows))
            wealth = 100.0
            peak = 100.0
            for row in rows:
                ret = float(row["monthly_return_pct"]) / 100.0
                wealth *= 1.0 + ret
                peak = max(peak, wealth)
                dd_pct = ((wealth - peak) / peak) * 100.0
                records.append(
                    {
                        "date": str(row["as_of_date"]),
                        "ticker": str(fund["ticker"]),
                        "fund_name": str(fund["fund_name"]),
                        "monthly_return_pct": float(row["monthly_return_pct"]),
                        "indexed_nav": round(wealth, 2),
                        "cumulative_return_pct": round(wealth - 100.0, 2),
                        "drawdown_pct": round(dd_pct, 2),
                    }
                )
        return records

    def get_exposure_attribution(self, ticker_or_id: str) -> ExposureAttribution:
        """Compute sector and regional active weights relative to the fund's benchmark."""
        fund = self._resolve_fund(ticker_or_id)
        src = self.registry.get(self.source_name)
        sql = (
            "SELECT exposure_type, bucket_name, weight_pct, benchmark_weight_pct "
            f"FROM fund_holdings_exposure WHERE fund_id = '{fund['fund_id']}' "
            "ORDER BY exposure_type, weight_pct DESC"
        )
        res = src.execute_read_only(sql, max_rows=100)
        sectors: list[ExposureBucket] = []
        regions: list[ExposureBucket] = []
        for row in res.rows:
            w = float(row["weight_pct"])
            bw = float(row["benchmark_weight_pct"])
            bucket = ExposureBucket(
                bucket=str(row["bucket_name"]),
                fund_weight_pct=round(w, 2),
                benchmark_weight_pct=round(bw, 2),
                active_weight_pct=round(w - bw, 2),
            )
            if str(row["exposure_type"]).lower() == "sector":
                sectors.append(bucket)
            else:
                regions.append(bucket)

        active_share = 0.5 * sum(abs(b.active_weight_pct) for b in sectors)
        return ExposureAttribution(
            fund_id=str(fund["fund_id"]),
            ticker=str(fund["ticker"]),
            fund_name=str(fund["fund_name"]),
            active_share_sector_pct=round(active_share, 2),
            sector_breakdown=sectors,
            region_breakdown=regions,
        )
