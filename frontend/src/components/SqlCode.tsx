"use client";

import { useState, type ReactNode } from "react";
import { Check, Copy } from "lucide-react";

const SQL_KEYWORDS = new Set([
  "SELECT",
  "FROM",
  "WHERE",
  "AND",
  "OR",
  "NOT",
  "IN",
  "IS",
  "NULL",
  "AS",
  "JOIN",
  "INNER",
  "LEFT",
  "RIGHT",
  "FULL",
  "CROSS",
  "OUTER",
  "ON",
  "USING",
  "GROUP",
  "BY",
  "ORDER",
  "ASC",
  "DESC",
  "NULLS",
  "FIRST",
  "LAST",
  "HAVING",
  "LIMIT",
  "OFFSET",
  "DISTINCT",
  "UNION",
  "INTERSECT",
  "EXCEPT",
  "ALL",
  "CASE",
  "WHEN",
  "THEN",
  "ELSE",
  "END",
  "WITH",
  "RECURSIVE",
  "LIKE",
  "ILIKE",
  "BETWEEN",
  "EXISTS",
  "OVER",
  "PARTITION",
  "ROWS",
  "RANGE",
  "TRUE",
  "FALSE",
  "CAST",
  "FILTER",
  "QUALIFY",
]);

const SQL_FUNCTIONS = new Set([
  "COUNT",
  "SUM",
  "AVG",
  "MIN",
  "MAX",
  "ROUND",
  "COALESCE",
  "NULLIF",
  "LOWER",
  "UPPER",
  "TRIM",
  "SUBSTR",
  "SUBSTRING",
  "LENGTH",
  "CONCAT",
  "DATE_TRUNC",
  "DATE_PART",
  "EXTRACT",
  "STRFTIME",
  "CURRENT_DATE",
  "ROW_NUMBER",
  "RANK",
  "DENSE_RANK",
  "LAG",
  "LEAD",
  "STDDEV",
  "STDDEV_SAMP",
  "VARIANCE",
  "ABS",
  "CEIL",
  "FLOOR",
  "POWER",
  "SQRT",
]);

const TOKEN_RE =
  /(--[^\n]*|\/\*[\s\S]*?\*\/|'(?:''|[^'])*'|"(?:""|[^"])*"|\b\d+(?:\.\d+)?\b|[A-Za-z_][A-Za-z0-9_]*|[(),.*;=<>!+\-/]+|\s+|.)/g;

function highlightSqlLine(line: string, lineIdx: number): ReactNode[] {
  const nodes: ReactNode[] = [];
  let match: RegExpExecArray | null;
  let tokenIdx = 0;
  TOKEN_RE.lastIndex = 0;

  while ((match = TOKEN_RE.exec(line)) !== null) {
    const token = match[0];
    const key = `${lineIdx}-${tokenIdx++}`;

    if (token.startsWith("--") || token.startsWith("/*")) {
      nodes.push(
        <span key={key} className="italic text-slate-500">
          {token}
        </span>
      );
    } else if (token.startsWith("'")) {
      nodes.push(
        <span key={key} className="text-emerald-300">
          {token}
        </span>
      );
    } else if (token.startsWith('"')) {
      nodes.push(
        <span key={key} className="text-cyan-300">
          {token}
        </span>
      );
    } else if (/^\d/.test(token)) {
      nodes.push(
        <span key={key} className="text-orange-300">
          {token}
        </span>
      );
    } else if (/^[A-Za-z_]/.test(token)) {
      const upper = token.toUpperCase();
      const rest = line.slice(match.index + token.length);
      const isCall = /^\s*\(/.test(rest);
      if (SQL_FUNCTIONS.has(upper) && isCall) {
        nodes.push(
          <span key={key} className="text-amber-300">
            {token}
          </span>
        );
      } else if (SQL_KEYWORDS.has(upper)) {
        nodes.push(
          <span key={key} className="font-semibold text-violet-400">
            {token}
          </span>
        );
      } else if (isCall) {
        nodes.push(
          <span key={key} className="text-amber-200">
            {token}
          </span>
        );
      } else {
        nodes.push(
          <span key={key} className="text-sky-200">
            {token}
          </span>
        );
      }
    } else if (/^[(),.*;=<>!+\-/]+$/.test(token)) {
      nodes.push(
        <span key={key} className="text-slate-400">
          {token}
        </span>
      );
    } else {
      nodes.push(token);
    }
  }

  return nodes;
}

interface SqlCodeProps {
  sql: string;
  dialect?: string;
  className?: string;
}

export function SqlCode({ sql, dialect = "SQL", className = "" }: SqlCodeProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(sql);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard may be unavailable in restricted contexts.
    }
  };

  const lines = sql.split("\n");

  return (
    <div
      className={`overflow-hidden rounded-lg border border-slate-800 bg-[#070b14] ${className}`}
    >
      <div className="flex items-center justify-between border-b border-slate-800/90 bg-slate-900/80 px-3 py-1 text-[11px]">
        <span className="font-mono uppercase tracking-wider text-slate-400">
          {dialect}
        </span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-emerald-400" />
              <span className="text-emerald-300">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" />
              Copy SQL
            </>
          )}
        </button>
      </div>
      <div className="overflow-x-auto p-3 font-mono text-xs leading-5">
        <table className="w-full border-collapse">
          <tbody>
            {lines.map((line, idx) => (
              <tr key={idx}>
                <td className="w-7 select-none pr-3 text-right text-[11px] text-slate-600 align-top">
                  {idx + 1}
                </td>
                <td className="whitespace-pre text-slate-200">
                  {line ? highlightSqlLine(line, idx) : " "}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
