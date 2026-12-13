"""Deterministic generator for 2,500+ funds (DuckDB) and 100+ unstructured research docs."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
from fpdf import FPDF
from pydantic import BaseModel

ASSET_CLASSES: dict[str, list[tuple[str, str]]] = {
    "Equity": [
        ("US Large Cap Growth", "S&P 500"),
        ("US Large Cap Value", "Russell 1000 Value"),
        ("Global Technology", "MSCI ACWI Information Tech"),
        ("Emerging Markets Equity", "MSCI Emerging Markets"),
        ("International Developed", "MSCI EAFE"),
        ("US Small Cap Core", "Russell 2000"),
    ],
    "Fixed Income": [
        ("US Aggregate Bond", "Bloomberg US Agg"),
        ("Short Duration Treasury", "ICE BofA 1-3Y Treasury"),
        ("Investment Grade Corporate", "Bloomberg US Corporate"),
        ("High Yield Credit", "ICE BofA US High Yield"),
        ("Municipal Bond", "Bloomberg Municipal Bond"),
    ],
    "Multi-Asset": [
        ("Global Balanced 60/40", "60% MSCI ACWI / 40% Agg"),
        ("Target Risk Moderate", "Morningstar Mod Target Risk"),
        ("Income & Growth", "50% S&P 500 / 50% US HY"),
    ],
    "Alternatives": [
        ("Private Credit", "S&P LSTA Leveraged Loan"),
        ("Long/Short Equity", "HFRI Equity Hedge"),
        ("Global Macro", "HFRI Macro Index"),
        ("Infrastructure & Real Assets", "FTSE Global Core Infra"),
    ],
    "ESG": [
        ("Global Sustainable Leaders", "MSCI ACWI ESG Leaders"),
        ("Clean Energy Transition", "S&P Global Clean Energy"),
        ("Low Carbon Core Equity", "MSCI World Low Carbon"),
    ],
}

MANAGERS = [
    "Aria Capital Management",
    "Vanguard Institutional",
    "BlackRock Systematic",
    "Fidelity Research Partners",
    "T. Rowe Price Associates",
    "PIMCO Advisory",
    "Dimensional Quantitative",
    "Wellington Global",
    "J.P. Morgan Asset Mgmt",
    "AQR Quantitative",
]

FLAGSHIP_FUNDS: list[tuple[str, str, str, str, str]] = [
    ("AGTG", "Aria Global Tech Growth Fund", "Equity", "Global Technology", "Active"),
    ("AUSV", "Aria US Core Value ETF", "Equity", "US Large Cap Value", "Factor"),
    ("ASDT", "Aria Short Duration Treasury Fund", "Fixed Income", "Short Duration Treasury", "Passive"),  # noqa: E501
    ("AIGC", "Aria Investment Grade Credit Fund", "Fixed Income", "Investment Grade Corporate", "Active"),  # noqa: E501
    ("AESG", "Aria Global Sustainable Leaders Fund", "ESG", "Global Sustainable Leaders", "Active"),
    ("AEME", "Aria Emerging Markets Alpha Fund", "Equity", "Emerging Markets Equity", "Active"),
    ("APCR", "Aria Private Credit Opportunities", "Alternatives", "Private Credit", "Active"),
    ("AGBL", "Aria Global Balanced 60/40 Fund", "Multi-Asset", "Global Balanced 60/40", "Passive"),
    ("ALCE", "Aria Low Carbon Core Equity ETF", "ESG", "Low Carbon Core Equity", "Factor"),
    ("AQGM", "Aria Quant Global Macro Fund", "Alternatives", "Global Macro", "Quant"),
]

SECTORS = ["Technology", "Financials", "Healthcare", "Industrials", "Consumer", "Energy"]
REGIONS = ["North America", "Europe", "Asia Pacific", "Emerging Markets"]
STATUSES = ["Open", "Open", "Open", "Open", "Soft Closed", "Watchlist", "Hard Closed"]
ESG_RATINGS = ["AAA", "AA", "A", "BBB", "BB"]


class SeedSummary(BaseModel):
    """Summary statistics produced after seeding structured and unstructured data."""

    duckdb_path: Path
    docs_dir: Path
    funds_count: int
    performance_rows: int
    holdings_rows: int
    status_history_rows: int
    documents_count: int


@dataclass(frozen=True)
class _FundSpec:
    fund_id: str
    ticker: str
    fund_name: str
    asset_class: str
    sub_category: str
    benchmark_name: str
    expense_ratio_pct: float # in basis points, 3-5 bps for passive, 15-48 bps for factor, 35-135 bps for active
    aum_millions: float
    inception_date: date
    domicile: str
    manager_name: str
    strategy_style: str # "Active", "Passive", "Factor", "Quant"
    status: str
    esg_rating: str
    mu_monthly: float # monthly expected return
    sigma_monthly: float # monthly volatility


def _generate_month_ends(months: int = 36, end_year: int = 2026, end_month: int = 11) -> list[date]:
    """Generate a list of month-end dates."""
    result: list[date] = []
    y, m = end_year, end_month
    for _ in range(months):
        if m in (1, 3, 5, 7, 8, 10, 12):
            d = 31
        elif m in (4, 6, 9, 11):
            d = 30
        else:
            d = 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28
        result.append(date(y, m, d))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    result.reverse()
    return result


def _make_ticker(idx: int, used: set[str], rng: random.Random) -> str:
    """Make a ticker for a fund."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    while True:
        if idx < 26 * 26:
            candidate = f"A{letters[idx // 26]}{letters[idx % 26]}F"
        else:
            candidate = "".join(rng.choices(letters, k=4))
        if candidate not in used:
            used.add(candidate)
            return candidate


def _write_pdf(path: Path, title: str, lines: list[str]) -> None:
    """Write a PDF file with the given title and lines."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, title)
    pdf.ln(3)
    pdf.set_font("Helvetica", size=10)
    for line in lines:
        safe = line.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 6, safe)
        pdf.ln(1)
    pdf.output(str(path))


def _build_fund_specs(num_funds: int, rng: random.Random) -> list[_FundSpec]:
    """Build a list of fund specs."""
    specs: list[_FundSpec] = []
    used_tickers: set[str] = set()
    domiciles = ["US", "US", "US", "LU", "IE", "UK"]

    for i in range(1, num_funds + 1):
        fund_id = f"ARIA-{i:04d}"
        if i <= len(FLAGSHIP_FUNDS):
            ticker, fund_name, asset_class, sub_cat, style = FLAGSHIP_FUNDS[i - 1]
            used_tickers.add(ticker)
            benchmark = dict(ASSET_CLASSES[asset_class])[sub_cat]
            manager = "Aria Capital Management"
            status = "Watchlist" if ticker in {"AEME", "APCR"} else "Open"
        else:
            asset_class = rng.choice(list(ASSET_CLASSES.keys()))
            sub_cat, benchmark = rng.choice(ASSET_CLASSES[asset_class])
            style = rng.choice(["Active", "Passive", "Factor", "Quant"])
            manager = rng.choice(MANAGERS)
            ticker = _make_ticker(i, used_tickers, rng)
            short_mgr = manager.split()[0]
            fund_name = f"{short_mgr} {sub_cat} {style} Fund #{i}"
            status = rng.choice(STATUSES)

        if style == "Passive":
            expense_bps = rng.randint(3, 25)
        elif style == "Factor":
            expense_bps = rng.randint(15, 48)
        else:
            expense_bps = rng.randint(35, 135)

        if asset_class == "Fixed Income":
            mu_m, sigma_m = rng.uniform(0.0025, 0.0055), rng.uniform(0.006, 0.022)
        elif asset_class == "Alternatives":
            mu_m, sigma_m = rng.uniform(0.0045, 0.0095), rng.uniform(0.015, 0.042)
        elif asset_class == "Multi-Asset":
            mu_m, sigma_m = rng.uniform(0.0045, 0.0080), rng.uniform(0.018, 0.032)
        else:
            mu_m, sigma_m = rng.uniform(0.0055, 0.0125), rng.uniform(0.028, 0.058)

        specs.append(
            _FundSpec(
                fund_id=fund_id,
                ticker=ticker,
                fund_name=fund_name,
                asset_class=asset_class,
                sub_category=sub_cat,
                benchmark_name=benchmark,
                expense_ratio_pct=round(expense_bps / 100.0, 2),
                aum_millions=round(rng.uniform(45.0, 18500.0), 2),
                inception_date=date(rng.randint(2008, 2022), rng.randint(1, 12), 1),
                domicile=rng.choice(domiciles),
                manager_name=manager,
                strategy_style=style,
                status=status,
                esg_rating=rng.choice(ESG_RATINGS),
                mu_monthly=mu_m,
                sigma_monthly=sigma_m,
            )
        )
    return specs


def _seed_duckdb(
    duckdb_path: Path,
    specs: list[_FundSpec],
    rng: random.Random,
) -> tuple[int, int, int]:
    """Seed the DuckDB database with fund data. Returns the number of rows inserted into each table."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if duckdb_path.exists():
        duckdb_path.unlink()

    con = duckdb.connect(str(duckdb_path))
    try:
        con.execute(
            """
            CREATE TABLE funds (
                fund_id VARCHAR PRIMARY KEY,
                ticker VARCHAR NOT NULL UNIQUE,
                fund_name VARCHAR NOT NULL,
                asset_class VARCHAR NOT NULL,
                sub_category VARCHAR NOT NULL,
                benchmark_name VARCHAR NOT NULL,
                expense_ratio_pct DOUBLE NOT NULL,
                aum_millions DOUBLE NOT NULL,
                inception_date DATE NOT NULL,
                domicile VARCHAR NOT NULL,
                manager_name VARCHAR NOT NULL,
                strategy_style VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                esg_rating VARCHAR NOT NULL,
                return_1y_pct DOUBLE NOT NULL,
                return_3y_ann_pct DOUBLE NOT NULL,
                volatility_3y_pct DOUBLE NOT NULL,
                sharpe_3y DOUBLE NOT NULL,
                max_drawdown_3y_pct DOUBLE NOT NULL
            );

            CREATE TABLE fund_performance_history (
                fund_id VARCHAR NOT NULL,
                as_of_date DATE NOT NULL,
                nav DOUBLE NOT NULL,
                monthly_return_pct DOUBLE NOT NULL,
                benchmark_return_pct DOUBLE NOT NULL,
                excess_return_pct DOUBLE NOT NULL,
                aum_millions DOUBLE NOT NULL,
                PRIMARY KEY (fund_id, as_of_date)
            );

            CREATE TABLE fund_holdings_exposure (
                fund_id VARCHAR NOT NULL,
                as_of_date DATE NOT NULL,
                exposure_type VARCHAR NOT NULL,
                bucket_name VARCHAR NOT NULL,
                weight_pct DOUBLE NOT NULL,
                benchmark_weight_pct DOUBLE NOT NULL
            );

            CREATE TABLE fund_status_history (
                fund_id VARCHAR NOT NULL,
                changed_at DATE NOT NULL,
                previous_status VARCHAR NOT NULL,
                new_status VARCHAR NOT NULL,
                reason VARCHAR NOT NULL,
                reviewed_by VARCHAR NOT NULL
            );
            """
        )

        month_ends = _generate_month_ends(months=36)
        # Shared macro/market factor per month for realistic correlation
        market_shocks = [rng.gauss(0.0, 1.0) for _ in month_ends]

        fund_rows: list[tuple[object, ...]] = []
        perf_rows: list[tuple[object, ...]] = []
        holdings_rows: list[tuple[object, ...]] = []
        status_rows: list[tuple[object, ...]] = []

        rf_annual = 0.042

        for spec in specs:
            nav = 100.0
            peak_nav = 100.0
            max_dd = 0.0
            monthly_returns: list[float] = []
            aum = spec.aum_millions

            for idx, dt in enumerate(month_ends):
                idio = rng.gauss(0.0, 1.0)
                ret = spec.mu_monthly + spec.sigma_monthly * (
                    0.65 * market_shocks[idx] + 0.76 * idio
                )
                ret = max(-0.22, min(0.22, ret))
                bench_ret = spec.mu_monthly * 0.92 + spec.sigma_monthly * 0.65 * market_shocks[idx]
                excess = ret - bench_ret

                nav *= 1.0 + ret
                peak_nav = max(peak_nav, nav)
                dd = (nav - peak_nav) / peak_nav
                max_dd = min(max_dd, dd)

                aum = max(10.0, aum * (1.0 + ret * 0.5 + rng.uniform(-0.01, 0.015)))
                monthly_returns.append(ret)

                perf_rows.append(
                    (
                        spec.fund_id,
                        dt,
                        round(nav, 4),
                        round(ret * 100.0, 3),
                        round(bench_ret * 100.0, 3),
                        round(excess * 100.0, 3),
                        round(aum, 2),
                    )
                )

            ret_1y = math.prod(1.0 + r for r in monthly_returns[-12:]) - 1.0
            ret_3y_total = math.prod(1.0 + r for r in monthly_returns) - 1.0
            ret_3y_ann = (1.0 + ret_3y_total) ** (1.0 / 3.0) - 1.0
            mean_m = sum(monthly_returns) / len(monthly_returns)
            var_m = sum((r - mean_m) ** 2 for r in monthly_returns) / (len(monthly_returns) - 1)
            vol_3y = math.sqrt(var_m) * math.sqrt(12.0)
            sharpe_3y = (ret_3y_ann - rf_annual) / vol_3y if vol_3y > 1e-6 else 0.0

            fund_rows.append(
                (
                    spec.fund_id,
                    spec.ticker,
                    spec.fund_name,
                    spec.asset_class,
                    spec.sub_category,
                    spec.benchmark_name,
                    spec.expense_ratio_pct,
                    round(aum, 2),
                    spec.inception_date,
                    spec.domicile,
                    spec.manager_name,
                    spec.strategy_style,
                    spec.status,
                    spec.esg_rating,
                    round(ret_1y * 100.0, 2),
                    round(ret_3y_ann * 100.0, 2),
                    round(vol_3y * 100.0, 2),
                    round(sharpe_3y, 3),
                    round(max_dd * 100.0, 2),
                )
            )

            # Sector & Region exposures (as of latest month_end)
            latest_dt = month_ends[-1]
            raw_sec = [rng.uniform(0.5, 3.0) for _ in SECTORS]
            if "Technology" in spec.sub_category:
                raw_sec[0] += 8.0
            sec_sum = sum(raw_sec)
            bench_sec = [100.0 / len(SECTORS)] * len(SECTORS)
            for s_name, w, bw in zip(SECTORS, raw_sec, bench_sec, strict=True):
                holdings_rows.append(
                    (
                        spec.fund_id,
                        latest_dt,
                        "Sector",
                        s_name,
                        round((w / sec_sum) * 100.0, 2),
                        round(bw, 2),
                    )
                )

            raw_reg = [rng.uniform(0.5, 3.0) for _ in REGIONS]
            reg_sum = sum(raw_reg)
            bench_reg = [55.0, 20.0, 15.0, 10.0]
            for r_name, w, bw in zip(REGIONS, raw_reg, bench_reg, strict=True):
                holdings_rows.append(
                    (
                        spec.fund_id,
                        latest_dt,
                        "Region",
                        r_name,
                        round((w / reg_sum) * 100.0, 2),
                        bw,
                    )
                )

            if spec.status != "Open":
                status_rows.append(
                    (
                        spec.fund_id,
                        date(2026, rng.randint(1, 10), rng.randint(1, 28)),
                        "Open",
                        spec.status,
                        f"IC review triggered on liquidity monitoring for {spec.ticker}.",
                        "Investment Committee",
                    )
                )

        con.executemany(
            "INSERT INTO funds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            fund_rows,
        )
        con.executemany(
            "INSERT INTO fund_performance_history VALUES (?, ?, ?, ?, ?, ?, ?)",
            perf_rows,
        )
        con.executemany(
            "INSERT INTO fund_holdings_exposure VALUES (?, ?, ?, ?, ?, ?)",
            holdings_rows,
        )
        if status_rows:
            con.executemany(
                "INSERT INTO fund_status_history VALUES (?, ?, ?, ?, ?, ?)",
                status_rows,
            )

        return len(perf_rows), len(holdings_rows), len(status_rows)
    finally:
        con.close()


def _seed_documents(docs_dir: Path, specs: list[_FundSpec], rng: random.Random) -> int:
    """Seed the documents directory with fund documents. Returns the number of documents created."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("one_pagers", "meeting_notes", "emails", "macro_briefs"):
        (docs_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, str]] = []
    focus_funds = specs[:30]

    # 1. 30 Fund One-Pagers (PDF)
    for spec in focus_funds:
        pdf_path = docs_dir / "one_pagers" / f"{spec.ticker}_one_pager.pdf"
        lines = [
            f"Fund ID: {spec.fund_id} | Ticker: {spec.ticker} | Manager: {spec.manager_name}",
            f"Category: {spec.asset_class} / {spec.sub_category} | Style: {spec.strategy_style}",
            f"Benchmark: {spec.benchmark_name} | Domicile: {spec.domicile} | Status: {spec.status}",
            (
                f"Expense Ratio: {spec.expense_ratio_pct:.2f}% | "
                f"AUM: ${spec.aum_millions:,.1f}M | ESG: {spec.esg_rating}"
            ),
            "",
            "Investment Thesis:",
            (
                f"{spec.fund_name} targets risk-adjusted outperformance versus "
                f"{spec.benchmark_name} through disciplined {spec.strategy_style.lower()} "
                f"security selection within {spec.sub_category}."
            ),
            "",
            "Key Risk Considerations:",
            (
                "Primary tracking-error drivers include factor dispersion, liquidity in "
                f"stressed regimes, and top sector concentration. Status is {spec.status}."
            ),
        ]
        _write_pdf(pdf_path, f"Ask ARIA Fund One-Pager: {spec.fund_name}", lines)
        manifest.append(
            {
                "path": str(pdf_path.relative_to(docs_dir)),
                "fund_id": spec.fund_id,
                "ticker": spec.ticker,
                "doc_type": "one_pager",
                "date": "2026-11-30",
                "title": f"{spec.fund_name} One-Pager",
            }
        )

    # 2. 30 IC Meeting Notes (Markdown)
    concerns = [
        "elevated concentration in mega-cap semiconductors (>28% active overweight)",
        "redemption liquidity buffer slipping below the 5% internal committee guideline",
        "key-person risk following senior co-PM sabbatical announcement",
        "fee competitiveness relative to low-cost factor ETF peers",
        "tracking error drifting above 4.5% annualized target band",
    ]
    for idx, spec in enumerate(focus_funds):
        md_path = docs_dir / "meeting_notes" / f"IC_2026_Q3_{spec.ticker}.md"
        concern = concerns[idx % len(concerns)]
        q_date = f"2026-{((idx % 3) + 7):02d}-{rng.randint(10, 26):02d}"
        content = (
            f"# Investment Committee Meeting Notes — {spec.fund_name} ({spec.ticker})\n\n"
            f"- **Fund ID:** {spec.fund_id}\n"
            f"- **Meeting Date:** {q_date}\n"
            f"- **Current Status:** {spec.status}\n"
            f"- **Attendees:** Senior Analyst, Fixed Income Lead, Risk Officer\n\n"
            f"## Discussion Summary\n"
            f"The committee reviewed Q3 attribution for {spec.ticker}. While long-term alpha "
            f"remains constructive, members flagged {concern}. Action item: request monthly "
            f"liquidity stress-test reporting from {spec.manager_name} prior to adding risk.\n"
        )
        md_path.write_text(content, encoding="utf-8")
        manifest.append(
            {
                "path": str(md_path.relative_to(docs_dir)),
                "fund_id": spec.fund_id,
                "ticker": spec.ticker,
                "doc_type": "meeting_notes",
                "date": q_date,
                "title": f"IC Q3 Notes — {spec.ticker}",
            }
        )

    # 3. 30 Analyst Emails (.eml)
    for idx, spec in enumerate(focus_funds):
        eml_path = docs_dir / "emails" / f"update_{spec.ticker}_{idx + 1:02d}.eml"
        e_date = f"2026-10-{rng.randint(1, 28):02d}"
        fee_note = (
            f"Manager offered a 7 bps institutional fee rebate lowering net fee from "
            f"{spec.expense_ratio_pct:.2f}% for tickets above $50M."
        )
        eml_body = (
            f"From: research-desk@ask-aria.local\n"
            f"To: advisory-team@ask-aria.local\n"
            f"Date: {e_date}\n"
            f"Subject: [{spec.ticker} / {spec.fund_id}] Manager Call & Fee Update\n\n"
            f"Team,\n\n"
            f"Follow-up from today's due-diligence call with {spec.manager_name} regarding "
            f"{spec.fund_name} ({spec.ticker}).\n"
            f"- {fee_note}\n"
            f"- Portfolio turnover ticked up 12% QoQ due to defensive sector rotation.\n"
            f"- Committee status remains '{spec.status}'.\n\n"
            f"Best,\nResearch Desk\n"
        )
        eml_path.write_text(eml_body, encoding="utf-8")
        manifest.append(
            {
                "path": str(eml_path.relative_to(docs_dir)),
                "fund_id": spec.fund_id,
                "ticker": spec.ticker,
                "doc_type": "email",
                "date": e_date,
                "title": f"Manager Call Update — {spec.ticker}",
            }
        )

    # 4. 15 Macro & Sector Briefs (Markdown)
    themes = [
        "AI Infrastructure Capex & Semiconductor Valuations",
        "Federal Reserve Rate Path & Short Duration Positioning",
        "Investment Grade Credit Spreads vs Historical Quartiles",
        "Emerging Markets Currency Carry & Local Sovereign Yields",
        "Private Credit Covenant Quality & Default Recovery Trends",
        "ESG Regulatory Convergence Across EU SFDR and US Disclosures",
        "Factor Rotation: Quality vs Momentum in Late-Cycle Regimes",
        "Liquidity Stress Testing for Open-Ended Alternative Funds",
        "Fee Compression Trends Across Active vs Smart-Beta ETFs",
        "European Equities Valuation Discount & Industrial Recovery",
        "Municipal Bond Tax-Equivalent Yield Opportunities",
        "Commodities & Real Assets as Inflation Hedges",
        "Global Macro Dispersion & Trend-Following Allocation",
        "Concentration Risk in Market-Cap Weighted Benchmarks",
        "2027 Multi-Asset Capital Market Assumptions Summary",
    ]
    for idx, theme in enumerate(themes, start=1):
        brief_path = docs_dir / "macro_briefs" / f"macro_brief_{idx:02d}.md"
        brief_path.write_text(
            f"# Macro & Strategy Brief #{idx}: {theme}\n\n"
            f"**Date:** 2026-11-{min(28, idx + 10):02d}\n\n"
            f"## Key Takeaways\n"
            f"- Valuation dispersion remains elevated across {theme.lower()}.\n"
            f"- Advisors should evaluate fund-level active share, fee drag, and drawdown "
            f"sensitivity before rebalancing client model portfolios.\n",
            encoding="utf-8",
        )
        manifest.append(
            {
                "path": str(brief_path.relative_to(docs_dir)),
                "fund_id": "MACRO",
                "ticker": "MACRO",
                "doc_type": "macro_brief",
                "date": f"2026-11-{min(28, idx + 10):02d}",
                "title": theme,
            }
        )

    (docs_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return len(manifest)


def seed_all(
    *,
    duckdb_path: Path,
    docs_dir: Path,
    num_funds: int = 2500,
    seed: int = 42,
) -> SeedSummary:
    """Generate deterministic structured DuckDB tables and unstructured research documents."""
    rng = random.Random(seed)
    specs = _build_fund_specs(num_funds=num_funds, rng=rng)
    perf_rows, holdings_rows, status_rows = _seed_duckdb(
        duckdb_path=duckdb_path, specs=specs, rng=rng
    )
    doc_count = _seed_documents(docs_dir=docs_dir, specs=specs, rng=rng)
    return SeedSummary(
        duckdb_path=duckdb_path,
        docs_dir=docs_dir,
        funds_count=len(specs),
        performance_rows=perf_rows,
        holdings_rows=holdings_rows,
        status_history_rows=status_rows,
        documents_count=doc_count,
    )
