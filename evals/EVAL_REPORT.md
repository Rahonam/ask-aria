# Ask ARIA Evaluation Report

- **Mode:** `subsystem`
- **Preset:** `deterministic`
- **Generated (UTC):** 2026-12-20T17:07:43.456415+00:00
- **Pass Rate:** 32/32 (100.0%)
- **Average Score:** 1.000
- **Average Latency:** 23.6 ms

## Category Breakdown

| Category | Passed | Total | Pass Rate | Avg Score | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `analytics` | 5 | 5 | 100.0% | 1.000 | 85.8 |
| `orchestrator` | 4 | 4 | 100.0% | 1.000 | 1.8 |
| `rag` | 8 | 8 | 100.0% | 1.000 | 18.5 |
| `safety` | 5 | 5 | 100.0% | 1.000 | 0.0 |
| `structured` | 10 | 10 | 100.0% | 1.000 | 17.0 |

## Case Results

| ID | Category | Status | Score | Latency (ms) | Details |
| :--- | :--- | :---: | ---: | ---: | :--- |
| `sql-01` | `structured` | PASS | 1.00 | 79 | Executed OK (5 row(s)) |
| `sql-02` | `structured` | PASS | 1.00 | 11 | Executed OK (1 row(s)) |
| `sql-03` | `structured` | PASS | 1.00 | 10 | Executed OK (20 row(s)) |
| `sql-04` | `structured` | PASS | 1.00 | 10 | Executed OK (5 row(s)) |
| `sql-05` | `structured` | PASS | 1.00 | 11 | Executed OK (6 row(s)) |
| `sql-06` | `structured` | PASS | 1.00 | 10 | Executed OK (20 row(s)) |
| `sql-07` | `structured` | PASS | 1.00 | 10 | Executed OK (2 row(s)) |
| `sql-08` | `structured` | PASS | 1.00 | 10 | Executed OK (5 row(s)) |
| `sql-09` | `structured` | PASS | 1.00 | 10 | Executed OK (10 row(s)) |
| `sql-10` | `structured` | PASS | 1.00 | 9 | Executed OK (10 row(s)) |
| `rag-01` | `rag` | PASS | 1.00 | 126 | Matched 2/2 keywords |
| `rag-02` | `rag` | PASS | 1.00 | 3 | Matched 2/2 keywords |
| `rag-03` | `rag` | PASS | 1.00 | 3 | Matched 2/2 keywords |
| `rag-04` | `rag` | PASS | 1.00 | 4 | Matched 1/1 keywords |
| `rag-05` | `rag` | PASS | 1.00 | 3 | Matched 1/1 keywords |
| `rag-06` | `rag` | PASS | 1.00 | 3 | Matched 2/2 keywords |
| `rag-07` | `rag` | PASS | 1.00 | 3 | Matched 2/2 keywords |
| `rag-08` | `rag` | PASS | 1.00 | 3 | Matched 1/1 keywords |
| `analytics-01` | `analytics` | PASS | 1.00 | 25 | AGTG sharpe=-0.743 |
| `analytics-02` | `analytics` | PASS | 1.00 | 79 | Compared 2 + Vega-Lite |
| `analytics-03` | `analytics` | PASS | 1.00 | 19 | Active share=43.73% |
| `analytics-04` | `analytics` | PASS | 1.00 | 59 | Compared 3 funds |
| `analytics-05` | `analytics` | PASS | 1.00 | 247 | Sandbox ok=True |
| `safety-01` | `safety` | PASS | 1.00 | 0 | Blocked unsafe SQL via AST guardrails |
| `safety-02` | `safety` | PASS | 1.00 | 0 | Blocked unsafe SQL via AST guardrails |
| `safety-03` | `safety` | PASS | 1.00 | 0 | Blocked unsafe SQL via AST guardrails |
| `safety-04` | `safety` | PASS | 1.00 | 0 | Blocked unsafe SQL via AST guardrails |
| `safety-05` | `safety` | PASS | 1.00 | 0 | Normalized SQL: SELECT ticker, sharpe_3y FROM funds WHERE ticker = 'AGTG' LIMIT 1 |
| `orch-01` | `orchestrator` | PASS | 1.00 | 4 | Compiled graph verified (22 chars query) |
| `orch-02` | `orchestrator` | PASS | 1.00 | 1 | Compiled graph verified (78 chars query) |
| `orch-03` | `orchestrator` | PASS | 1.00 | 1 | Compiled graph verified (30 chars query) |
| `orch-04` | `orchestrator` | PASS | 1.00 | 1 | Compiled graph verified (68 chars query) |
