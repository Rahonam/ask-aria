"use client";

import { useState } from "react";
import { Activity, CheckCircle2, Clock, GitBranch, ShieldCheck, XCircle } from "lucide-react";
import { MermaidViewer } from "@/components/MermaidViewer";
import { API_BASE } from "@/lib/sse";
import type { NodeTraceStep, ReflectionInfo } from "@/lib/types";

interface InspectorPanelProps {
  threadId: string | null;
  status: "idle" | "streaming" | "interrupted" | "completed" | "error";
  route: string | null;
  steps: NodeTraceStep[];
  reflection: ReflectionInfo | null;
  totalMs?: number;
}

export function InspectorPanel({
  threadId,
  status,
  route,
  steps,
  reflection,
  totalMs,
}: InspectorPanelProps) {
  const [mermaidText, setMermaidText] = useState<string | null>(null);
  const [showDiagram, setShowDiagram] = useState(false);

  const loadDiagram = async () => {
    if (showDiagram) {
      setShowDiagram(false);
      return;
    }
    if (!mermaidText) {
      const res = await fetch(`${API_BASE}/api/graph/diagram`);
      if (res.ok) {
        const json = (await res.json()) as { mermaid: string };
        setMermaidText(json.mermaid);
      }
    }
    setShowDiagram(true);
  };

  const badgeClass =
    status === "streaming"
      ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
      : status === "interrupted"
      ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
      : status === "completed"
      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
      : status === "error"
      ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
      : "bg-slate-800 text-slate-400 border-slate-700";

  return (
    <aside className="flex h-full flex-col gap-4 border-l border-slate-800/80 bg-slate-950/60 p-4 overflow-y-auto">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Activity className="h-4 w-4 text-cyan-400" />
          LangGraph Inspector
        </div>
        <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${badgeClass}`}>
          {status}
        </span>
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-xs space-y-1.5">
        <div className="flex justify-between text-slate-400">
          <span>Thread</span>
          <span className="font-mono text-slate-200">{threadId ? threadId.slice(0, 8) : "—"}</span>
        </div>
        <div className="flex justify-between text-slate-400">
          <span>Subgraph</span>
          <span className="font-mono text-cyan-300">
            {route ? `${route}_flow` : "—"}
          </span>
        </div>
        <div className="flex justify-between text-slate-400">
          <span>Total Latency</span>
          <span className="font-mono text-slate-200">
            {typeof totalMs === "number" ? `${(totalMs / 1000).toFixed(2)}s` : "—"}
          </span>
        </div>
      </div>

      <div>
        <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-400">
          <span>Execution Trace ({steps.length})</span>
          <button
            type="button"
            onClick={() => void loadDiagram()}
            className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
          >
            <GitBranch className="h-3 w-3" />
            {showDiagram ? "Hide Topology" : "View Topology"}
          </button>
        </div>

        {showDiagram && mermaidText && (
          <MermaidViewer chart={mermaidText} title="LangGraph Topology" />
        )}

        {steps.length === 0 ? (
          <p className="rounded-lg border border-dashed border-slate-800 p-3 text-xs text-slate-500">
            Send a research query to stream live LangGraph node transitions.
          </p>
        ) : (
          <ol className="space-y-1.5">
            {steps.map((step, i) => (
              <li
                key={`${step.node}-${i}`}
                className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-900/50 px-2.5 py-1.5 text-xs"
              >
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                  <span className="font-mono text-slate-200">{step.node}</span>
                </div>
                <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
                  <Clock className="h-3 w-3" />
                  {step.elapsed_ms}ms
                </span>
              </li>
            ))}
          </ol>
        )}
      </div>

      {reflection && !reflection.skipped && (
        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 text-xs">
          <div className="mb-2 flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-semibold text-slate-200">
              {reflection.passed ? (
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
              ) : (
                <XCircle className="h-4 w-4 text-rose-400" />
              )}
              Reflection Judge
            </span>
            <span
              className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${
                reflection.passed
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-rose-500/20 text-rose-300"
              }`}
            >
              {typeof reflection.overall_score === "number"
                ? reflection.overall_score.toFixed(2)
                : "N/A"}
            </span>
          </div>
          {reflection.critique && (
            <p className="text-[11px] leading-relaxed text-slate-400">{reflection.critique}</p>
          )}
        </div>
      )}
    </aside>
  );
}
