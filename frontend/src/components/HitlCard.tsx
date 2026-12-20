"use client";

import { useState } from "react";
import { AlertTriangle, Check, Edit3, HelpCircle, ShieldAlert, X } from "lucide-react";
import { SqlCode } from "@/components/SqlCode";
import type { InterruptPayload } from "@/lib/types";

interface HitlCardProps {
  interrupt: InterruptPayload;
  disabled?: boolean;
  onResume: (resumeValue: unknown) => void;
}

export function HitlCard({ interrupt, disabled, onResume }: HitlCardProps) {
  const [textInput, setTextInput] = useState(
    interrupt.type === "toolcall_userconfirm"
      ? interrupt.sql || ""
      : interrupt.type === "human_review"
      ? interrupt.draft_answer || ""
      : ""
  );
  const [editing, setEditing] = useState(false);

  if (interrupt.type === "clarification_needed") {
    return (
      <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-4">
        <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-amber-300">
          <HelpCircle className="h-4 w-4" />
          Clarification Needed
        </div>
        <p className="mb-3 text-sm text-slate-200">
          {interrupt.question || "Please clarify which funds or metrics you want to research."}
        </p>
        <div className="flex gap-2">
          <input
            type="text"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && textInput.trim()) onResume(textInput.trim());
            }}
            placeholder="Type your clarification..."
            disabled={disabled}
            className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-slate-100 outline-none focus:border-amber-400"
          />
          <button
            type="button"
            disabled={disabled || !textInput.trim()}
            onClick={() => onResume(textInput.trim())}
            className="rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-50"
          >
            Continue
          </button>
        </div>
      </div>
    );
  }

  if (interrupt.type === "toolcall_userconfirm") {
    return (
      <div className="rounded-xl border border-cyan-500/40 bg-cyan-950/25 p-4">
        <div className="mb-1 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-cyan-300">
            <ShieldAlert className="h-4 w-4" />
            Confirm SQL Execution ({interrupt.source_name || "database"})
          </div>
          <button
            type="button"
            onClick={() => setEditing((v) => !v)}
            className="inline-flex items-center gap-1 text-xs text-slate-300 hover:text-cyan-300"
          >
            <Edit3 className="h-3 w-3" />
            {editing ? "Lock" : "Edit SQL"}
          </button>
        </div>
        {interrupt.explanation && (
          <p className="mb-2 text-xs text-slate-400">{interrupt.explanation}</p>
        )}
        {editing ? (
          <textarea
            rows={5}
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            className="mb-3 w-full rounded-lg border border-cyan-500/50 bg-[#070b14] p-3 font-mono text-xs leading-5 text-sky-200 outline-none focus:border-cyan-400"
          />
        ) : (
          <SqlCode
            sql={textInput}
            dialect={interrupt.dialect || "sql"}
            className="mb-3"
          />
        )}
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={disabled}
            onClick={() =>
              onResume(
                editing && textInput.trim() !== (interrupt.sql || "").trim()
                  ? { approved: true, edited_sql: textInput }
                  : { approved: true }
              )
            }
            className="inline-flex items-center gap-1 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
          >
            <Check className="h-3.5 w-3.5" />
            {editing ? "Run Edited SQL" : "Approve & Execute"}
          </button>
          <button
            type="button"
            disabled={disabled}
            onClick={() => onResume({ approved: false, reason: "Declined in Web UI." })}
            className="inline-flex items-center gap-1 rounded-lg border border-rose-500/50 px-3 py-1.5 text-xs font-semibold text-rose-300 hover:bg-rose-950/50 disabled:opacity-50"
          >
            <X className="h-3.5 w-3.5" />
            Decline
          </button>
        </div>
      </div>
    );
  }

  if (interrupt.type === "toolresult_userreview") {
    return (
      <div className="rounded-xl border border-amber-500/40 bg-slate-900/90 p-4">
        <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-amber-300">
          <AlertTriangle className="h-4 w-4" />
          Review Intermediate Tool Results
        </div>
        <div className="mb-3 space-y-2 text-xs text-slate-300">
          {interrupt.structured_summary && (
            <div className="rounded border border-slate-800 bg-slate-950 p-2">
              <div className="font-semibold text-blue-300">Structured Summary</div>
              <p className="mt-1 whitespace-pre-wrap">{interrupt.structured_summary}</p>
            </div>
          )}
          {interrupt.analytics_summary && (
            <div className="rounded border border-slate-800 bg-slate-950 p-2">
              <div className="font-semibold text-cyan-300">Analytics Summary</div>
              <p className="mt-1 whitespace-pre-wrap">{interrupt.analytics_summary}</p>
            </div>
          )}
          {interrupt.rag_summary && (
            <div className="rounded border border-slate-800 bg-slate-950 p-2">
              <div className="font-semibold text-purple-300">Document Research Summary</div>
              <p className="mt-1 whitespace-pre-wrap">{interrupt.rag_summary}</p>
            </div>
          )}
        </div>
        <input
          type="text"
          value={textInput}
          onChange={(e) => setTextInput(e.target.value)}
          placeholder="Optional feedback note for synthesis (leave blank to approve as-is)..."
          disabled={disabled}
          className="mb-3 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 outline-none focus:border-amber-400"
        />
        <button
          type="button"
          disabled={disabled}
          onClick={() =>
            onResume(
              textInput.trim()
                ? { approved: true, feedback: textInput.trim() }
                : { approved: true }
            )
          }
          className="rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
        >
          Proceed to Synthesis
        </button>
      </div>
    );
  }

  // human_review escalation
  return (
    <div className="rounded-xl border border-rose-500/40 bg-rose-950/25 p-4">
      <div className="mb-1 flex items-center justify-between text-sm font-semibold text-rose-300">
        <span className="inline-flex items-center gap-2">
          <AlertTriangle className="h-4 w-4" />
          Human Specialist Review Escalation
        </span>
        {typeof interrupt.score === "number" && (
          <span className="rounded bg-rose-900/60 px-2 py-0.5 text-xs">
            Score: {interrupt.score.toFixed(2)}
          </span>
        )}
      </div>
      <p className="mb-2 text-xs text-slate-300">
        {interrupt.reason} {interrupt.critique ? `— ${interrupt.critique}` : ""}
      </p>
      <textarea
        rows={5}
        value={textInput}
        onChange={(e) => setTextInput(e.target.value)}
        disabled={disabled}
        className="mb-3 w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs text-slate-100 outline-none focus:border-rose-400"
      />
      <div className="flex gap-2">
        <button
          type="button"
          disabled={disabled}
          onClick={() =>
            onResume({
              approved: true,
              edited_answer: textInput.trim() || interrupt.draft_answer,
              feedback: "Reviewed in Web UI.",
            })
          }
          className="rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
        >
          Approve / Save Edit
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => onResume({ approved: false, feedback: "Rejected by reviewer." })}
          className="rounded-lg border border-rose-500/50 px-3 py-1.5 text-xs font-semibold text-rose-300 hover:bg-rose-950/50 disabled:opacity-50"
        >
          Reject
        </button>
      </div>
    </div>
  );
}
