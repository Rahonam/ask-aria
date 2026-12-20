"use client";

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ChevronDown,
  ChevronRight,
  Database,
  FileText,
  Send,
  Settings,
  Sparkles,
  Wrench,
} from "lucide-react";
import { ConnectionsDrawer } from "@/components/ConnectionsDrawer";
import { HitlCard } from "@/components/HitlCard";
import { InspectorPanel } from "@/components/InspectorPanel";
import { SettingsDrawer } from "@/components/SettingsDrawer";
import { SqlCode } from "@/components/SqlCode";
import { VegaChart } from "@/components/VegaChart";
import { resumeChat, streamChat } from "@/lib/sse";
import { API_BASE } from "@/lib/sse";
import type {
  AnalystUsersResponse,
  ChatMessage,
  InterruptPayload,
  NodeTraceStep,
  ReflectionInfo,
} from "@/lib/types";

const SAMPLE_PROMPTS = [
  "List the top 5 Equity funds by 3-year Sharpe ratio with expense ratio under 0.5%",
  "What concerns did the IC raise about AGTG in Q3 meeting notes?",
  "Compare AGTG and AUSV over 24 months on Sortino, alpha, and max drawdown, and plot drawdown",
  "Show AGTG's 3-year Sharpe ratio and summarize recent IC meeting notes for AGTG",
];

function StructuredDetails({ msg }: { msg: ChatMessage }) {
  const [open, setOpen] = useState(false);
  if (!msg.structured?.sql) return null;
  const rows = msg.structured.rows || [];
  const cols = msg.structured.columns || [];

  return (
    <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-blue-300 hover:bg-slate-900/70"
      >
        <span className="inline-flex items-center gap-1.5 font-medium">
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          Executed SQL ({msg.structured.source_name}, {msg.structured.row_count} row(s))
        </span>
      </button>
      {open && (
        <div className="border-t border-slate-800 p-3 space-y-3">
          <SqlCode sql={msg.structured.sql} dialect={msg.structured.source_name || "sql"} />
          {rows.length > 0 && cols.length > 0 && (
            <div className="max-h-56 overflow-auto rounded border border-slate-800">
              <table className="w-full text-left text-[11px]">
                <thead className="bg-slate-900 text-slate-400">
                  <tr>
                    {cols.map((c) => (
                      <th key={c} className="px-2 py-1.5 font-mono">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-slate-300">
                  {rows.slice(0, 15).map((r, i) => (
                    <tr key={i}>
                      {cols.map((c) => (
                        <td key={c} className="px-2 py-1 font-mono whitespace-nowrap">
                          {String(r[c] ?? "")}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function RagDetails({ msg }: { msg: ChatMessage }) {
  const [open, setOpen] = useState(false);
  const citations = msg.rag?.citations || [];
  if (citations.length === 0) return null;

  return (
    <div className="mt-2 rounded-lg border border-slate-800 bg-slate-950/70 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-purple-300 hover:bg-slate-900/70"
      >
        <span className="inline-flex items-center gap-1.5 font-medium">
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          <FileText className="h-3.5 w-3.5" />
          Retrieved Documents ({citations.length} passage(s))
        </span>
      </button>
      {open && (
        <div className="border-t border-slate-800 p-3 space-y-2">
          {citations.map((c, idx) => (
            <div key={idx} className="rounded border border-slate-800 bg-slate-900/50 p-2">
              <div className="flex justify-between text-[11px] font-medium text-purple-300">
                <span>{c.citation_tag}</span>
                <span className="font-mono text-slate-400">
                  {c.doc_type} | score {c.score}
                </span>
              </div>
              <p className="mt-1 text-[11px] text-slate-300">{c.excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function HomePage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [userId, setUserId] = useState("default_analyst");
  const [users, setUsers] = useState<string[]>(["default_analyst"]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [confirmSql, setConfirmSql] = useState(false);
  const [reviewResults, setReviewResults] = useState(false);
  const [reflect, setReflect] = useState(true);

  const [status, setStatus] = useState<
    "idle" | "streaming" | "interrupted" | "completed" | "error"
  >("idle");
  const [route, setRoute] = useState<string | null>(null);
  const [steps, setSteps] = useState<NodeTraceStep[]>([]);
  const [reflection, setReflection] = useState<ReflectionInfo | null>(null);
  const [totalMs, setTotalMs] = useState<number | undefined>(undefined);
  const [activeInterrupt, setActiveInterrupt] = useState<InterruptPayload | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [showConnections, setShowConnections] = useState(false);
  const [showSettings, setShowSettings] = useState(false);

  useEffect(() => {
    async function loadUsers() {
      try {
        const res = await fetch(`${API_BASE}/api/memory/users`);
        if (!res.ok) return;
        const data = (await res.json()) as AnalystUsersResponse;
        if (data.users.length > 0) {
          setUsers(data.users);
          setUserId((prev) => (data.users.includes(prev) ? prev : data.users[0]));
        }
      } catch {
        // Keep default_analyst if backend isn't reachable on initial load.
      }
    }
    void loadUsers();
  }, []);

  const handleSSE = (
    ev: Parameters<Parameters<typeof streamChat>[1]>[0]
  ) => {
    if (ev.event === "run_started") {
      setThreadId(ev.data.thread_id);
      setStatus("streaming");
    } else if (ev.event === "node_update") {
      if (ev.data.route) setRoute(ev.data.route);
      if (ev.data.reflection) setReflection(ev.data.reflection);
      setSteps((prev) => [
        ...prev,
        {
          node: ev.data.node,
          elapsed_ms: ev.data.elapsed_ms,
          route: ev.data.route,
        },
      ]);
    } else if (ev.event === "interrupt") {
      setActiveInterrupt(ev.data.interrupt);
      setStatus("interrupted");
    } else if (ev.event === "completed") {
      setStatus("completed");
      setActiveInterrupt(null);
      setRoute(ev.data.route || null);
      setReflection(ev.data.reflection || null);
      setTotalMs(ev.data.total_ms);
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-assistant`,
          role: "assistant",
          content: ev.data.final_answer || "Completed.",
          structured: ev.data.structured_result,
          rag: ev.data.rag_result,
          analytics: ev.data.analytics_result,
          artifacts: ev.data.artifacts,
          reflection: ev.data.reflection,
          route: ev.data.route,
          totalMs: ev.data.total_ms,
        },
      ]);
    } else if (ev.event === "error") {
      setStatus("error");
      setErrorMsg(ev.data.detail);
    }
  };

  const sendQuery = async (queryText?: string) => {
    const q = (queryText ?? input).trim();
    if (!q || status === "streaming") return;

    setInput("");
    setErrorMsg(null);
    setActiveInterrupt(null);
    setSteps([]);
    setReflection(null);
    setTotalMs(undefined);
    setMessages((prev) => [
      ...prev,
      { id: `${Date.now()}-user`, role: "user", content: q },
    ]);
    setStatus("streaming");

    try {
      await streamChat(
        {
          query: q,
          user_id: userId,
          confirm_sql: confirmSql,
          review_results: reviewResults,
          reflect,
          summarize: true,
        },
        handleSSE
      );
    } catch (err) {
      setStatus("error");
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleResume = async (resumeValue: unknown) => {
    if (!threadId) return;
    setActiveInterrupt(null);
    setStatus("streaming");
    setErrorMsg(null);
    try {
      await resumeChat(threadId, resumeValue, handleSSE);
    } catch (err) {
      setStatus("error");
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#090d16]">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-slate-950/90 px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h1 className="text-sm font-semibold text-slate-100">
              Ask ARIA{" "}
              <span className="font-normal text-slate-400">
                — Analytics, Research & Insights Assistant
              </span>
            </h1>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={confirmSql}
              onChange={(e) => setConfirmSql(e.target.checked)}
              className="accent-cyan-400"
            />
            Confirm SQL
          </label>
          <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={reviewResults}
              onChange={(e) => setReviewResults(e.target.checked)}
              className="accent-amber-400"
            />
            Review Results
          </label>
          <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={reflect}
              onChange={(e) => setReflect(e.target.checked)}
              className="accent-emerald-400"
            />
            Reflection Judge
          </label>

          <select
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
            title="Analyst Profile"
            aria-label="Analyst Profile"
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 outline-none hover:border-purple-500/60"
          >
            {users.map((u) => (
              <option key={u} value={u}>
                {u}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setShowConnections(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 hover:border-cyan-500/60"
          >
            <Database className="h-3.5 w-3.5 text-cyan-400" />
            Data & APIs
          </button>
          <button
            type="button"
            onClick={() => setShowSettings(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 hover:border-purple-500/60"
          >
            <Settings className="h-3.5 w-3.5 text-purple-400" />
            Models & Memory
          </button>
        </div>
      </header>

      <div className="grid flex-1 grid-cols-1 overflow-hidden lg:grid-cols-4">
        <main className="flex flex-col overflow-hidden lg:col-span-3">
          <div className="flex-1 overflow-y-auto p-5 space-y-4">
            {messages.length === 0 && (
              <div className="mx-auto mt-10 max-w-2xl space-y-5">
                <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-6">
                  <h2 className="text-base font-semibold text-slate-100">
                    Multi-Agent Investment Research Terminal
                  </h2>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">
                    Ask natural-language questions spanning your structured fund database,
                    research memos & emails, quantitative risk models, Vega-Lite charts, and
                    connected OpenAPI tools.
                  </p>
                  <div className="mt-4 grid gap-2 sm:grid-cols-2">
                    {SAMPLE_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => void sendQuery(prompt)}
                        className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left text-xs text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-200"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`max-w-3xl rounded-2xl px-4 py-3 text-sm ${
                    msg.role === "user"
                      ? "bg-cyan-600/20 border border-cyan-500/30 text-slate-100"
                      : "w-full border border-slate-800 bg-slate-900/70 text-slate-200"
                  }`}
                >
                  <div className="markdown-body leading-relaxed">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                  </div>

                  {msg.analytics?.tools_used && msg.analytics.tools_used.length > 0 && (
                    <div className="mt-2 inline-flex items-center gap-1.5 rounded bg-cyan-950/50 px-2 py-1 text-[11px] text-cyan-300 border border-cyan-500/30">
                      <Wrench className="h-3 w-3" />
                      Tools: {msg.analytics.tools_used.join(", ")}
                    </div>
                  )}

                  {msg.artifacts?.map(
                    (art, idx) =>
                      art.type === "vegalite_chart" && (
                        <VegaChart key={idx} spec={art.spec} />
                      )
                  )}

                  <StructuredDetails msg={msg} />
                  <RagDetails msg={msg} />
                </div>
              </div>
            ))}

            {activeInterrupt && (
              <HitlCard
                interrupt={activeInterrupt}
                disabled={status === "streaming"}
                onResume={(val) => void handleResume(val)}
              />
            )}

            {errorMsg && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
                Error: {errorMsg}
              </div>
            )}
          </div>

          <div className="border-t border-slate-800/80 bg-slate-950/80 p-4">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void sendQuery();
              }}
              className="mx-auto flex max-w-4xl gap-2"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                disabled={status === "streaming" || status === "interrupted"}
                placeholder={
                  status === "interrupted"
                    ? "Resolve the HITL prompt above to continue..."
                    : "Ask about fund performance, IC notes, risk attribution, or macro APIs..."
                }
                className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-cyan-400 disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!input.trim() || status === "streaming" || status === "interrupted"}
                className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                {status === "streaming" ? "Running..." : "Ask"}
              </button>
            </form>
          </div>
        </main>

        <div className="hidden lg:block h-full overflow-hidden">
          <InspectorPanel
            threadId={threadId}
            status={status}
            route={route}
            steps={steps}
            reflection={reflection}
            totalMs={totalMs}
          />
        </div>
      </div>

      <ConnectionsDrawer
        open={showConnections}
        onClose={() => setShowConnections(false)}
      />
      <SettingsDrawer
        open={showSettings}
        userId={userId}
        users={users}
        onSelectUser={setUserId}
        onUsersChange={setUsers}
        onClose={() => setShowSettings(false)}
      />
    </div>
  );
}
