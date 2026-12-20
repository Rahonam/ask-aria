"use client";

import { useEffect, useState } from "react";
import { Database, FileText, Globe, Search, Upload, X } from "lucide-react";
import { API_BASE } from "@/lib/sse";
import type { APIEndpointInfo, SourceInfo } from "@/lib/types";

interface ConnectionsDrawerProps {
  open: boolean;
  onClose: () => void;
}

export function ConnectionsDrawer({ open, onClose }: ConnectionsDrawerProps) {
  const [tab, setTab] = useState<"sources" | "docs" | "apis">("sources");
  const [sources, setSources] = useState<SourceInfo[]>([]);
  const [docStats, setDocStats] = useState<{ documents: number; parent_chunks: number } | null>(null);
  const [apis, setApis] = useState<APIEndpointInfo[]>([]);
  const [apiFilter, setApiFilter] = useState("");
  const [docQuery, setDocQuery] = useState("");
  const [docHits, setDocHits] = useState<
    { citation_tag: string; doc_type: string; score: number; excerpt: string }[]
  >([]);
  const [uploadTicker, setUploadTicker] = useState("");
  const [uploadDocType, setUploadDocType] = useState("meeting_notes");
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const refresh = async () => {
    const [srcRes, docRes, apiRes] = await Promise.all([
      fetch(`${API_BASE}/api/sources`),
      fetch(`${API_BASE}/api/documents/stats`),
      fetch(`${API_BASE}/api/apis?limit=50&filter=${encodeURIComponent(apiFilter)}`),
    ]);
    if (srcRes.ok) {
      const data = (await srcRes.json()) as { sources: SourceInfo[] };
      setSources(data.sources);
    }
    if (docRes.ok) {
      const data = (await docRes.json()) as {
        stats: { documents: number; parent_chunks: number };
      };
      setDocStats(data.stats);
    }
    if (apiRes.ok) {
      const data = (await apiRes.json()) as { endpoints: APIEndpointInfo[] };
      setApis(data.endpoints);
    }
  };

  useEffect(() => {
    if (open) void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, apiFilter]);

  if (!open) return null;

  const handleCsvUpload = async (file: File | undefined) => {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API_BASE}/api/sources/upload-csv`, {
      method: "POST",
      body: form,
    });
    const json = await res.json();
    if (res.ok) {
      setStatusMsg(`Uploaded structured dataset '${json.name}'.`);
      await refresh();
    } else {
      setStatusMsg(`Error: ${json.detail || "Upload failed"}`);
    }
  };

  const handleDocUpload = async (file: File | undefined) => {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    if (uploadTicker.trim()) form.append("ticker", uploadTicker.trim().toUpperCase());
    if (uploadDocType) form.append("doc_type", uploadDocType);
    const res = await fetch(`${API_BASE}/api/documents/upload`, {
      method: "POST",
      body: form,
    });
    const json = await res.json();
    if (res.ok) {
      setStatusMsg(
        `Indexed '${json.filename}' (${json.summary.parent_chunks} sections, ${json.summary.child_chunks} chunks).`
      );
      await refresh();
    } else {
      setStatusMsg(`Error: ${json.detail || "Upload failed"}`);
    }
  };

  const runDocSearch = async () => {
    if (!docQuery.trim()) return;
    const res = await fetch(`${API_BASE}/api/documents/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: docQuery, top_k: 4 }),
    });
    if (res.ok) {
      const json = await res.json();
      setDocHits(json.passages || []);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-xl flex-col border-l border-slate-800 bg-slate-950 p-5">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-100">
            Data Sources, Documents & APIs
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mb-4 flex gap-2 border-b border-slate-800 pb-2 text-xs font-medium">
          <button
            type="button"
            onClick={() => setTab("sources")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 ${
              tab === "sources" ? "bg-cyan-500/20 text-cyan-300" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Structured ({sources.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("docs")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 ${
              tab === "docs" ? "bg-purple-500/20 text-purple-300" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <FileText className="h-3.5 w-3.5" />
            Documents ({docStats?.documents ?? 0})
          </button>
          <button
            type="button"
            onClick={() => setTab("apis")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 ${
              tab === "apis" ? "bg-emerald-500/20 text-emerald-300" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Globe className="h-3.5 w-3.5" />
            OpenAPI Tools ({apis.length})
          </button>
        </div>

        {statusMsg && (
          <div className="mb-3 rounded-lg border border-cyan-500/30 bg-cyan-950/30 px-3 py-2 text-xs text-cyan-200">
            {statusMsg}
          </div>
        )}

        <div className="flex-1 overflow-y-auto space-y-4 pr-1 text-xs">
          {tab === "sources" && (
            <>
              <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-slate-700 bg-slate-900/60 p-4 text-slate-300 hover:border-cyan-500">
                <Upload className="h-4 w-4 text-cyan-400" />
                <span>Upload CSV or Parquet to query with SQL</span>
                <input
                  type="file"
                  accept=".csv,.parquet"
                  className="hidden"
                  onChange={(e) => void handleCsvUpload(e.target.files?.[0])}
                />
              </label>

              {sources.map((src) => (
                <div key={src.name} className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-cyan-300">{src.name}</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                      {src.type}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-400">{src.description}</p>
                  <div className="mt-2 space-y-1.5">
                    {src.tables.map((t) => (
                      <div key={t.name} className="rounded border border-slate-800 bg-slate-950 p-2">
                        <div className="flex justify-between font-mono text-slate-200">
                          <span>{t.name}</span>
                          <span className="text-slate-400">{t.row_count.toLocaleString()} rows</span>
                        </div>
                        <div className="mt-1 text-[11px] text-slate-500">
                          {t.columns.map((c) => c.name).join(", ")}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </>
          )}

          {tab === "docs" && (
            <>
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3 space-y-2.5">
                <div className="grid grid-cols-2 gap-2">
                  <input
                    type="text"
                    value={uploadTicker}
                    onChange={(e) => setUploadTicker(e.target.value)}
                    placeholder="Optional ticker (e.g. AGTG)"
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 outline-none"
                  />
                  <select
                    value={uploadDocType}
                    onChange={(e) => setUploadDocType(e.target.value)}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 outline-none"
                  >
                    <option value="meeting_notes">meeting_notes</option>
                    <option value="one_pager">one_pager</option>
                    <option value="email">email</option>
                    <option value="macro_brief">macro_brief</option>
                    <option value="uploaded_doc">uploaded_doc</option>
                  </select>
                </div>
                <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-slate-700 bg-slate-950 p-3 text-slate-300 hover:border-purple-400">
                  <Upload className="h-4 w-4 text-purple-400" />
                  <span>Upload PDF, DOCX, MD, TXT, or EML</span>
                  <input
                    type="file"
                    accept=".pdf,.docx,.md,.txt,.eml"
                    className="hidden"
                    onChange={(e) => void handleDocUpload(e.target.files?.[0])}
                  />
                </label>
              </div>

              <div className="flex gap-2">
                <input
                  type="text"
                  value={docQuery}
                  onChange={(e) => setDocQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && void runDocSearch()}
                  placeholder="Test hybrid vector + BM25 search..."
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-100 outline-none"
                />
                <button
                  type="button"
                  onClick={() => void runDocSearch()}
                  className="inline-flex items-center gap-1 rounded-lg bg-purple-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-purple-400"
                >
                  <Search className="h-3.5 w-3.5" />
                  Search
                </button>
              </div>

              {docHits.map((hit, idx) => (
                <div key={idx} className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                  <div className="mb-1 flex justify-between text-purple-300 font-medium">
                    <span>{hit.citation_tag}</span>
                    <span className="font-mono text-slate-400">score {hit.score}</span>
                  </div>
                  <p className="text-slate-300">{hit.excerpt}</p>
                </div>
              ))}
            </>
          )}

          {tab === "apis" && (
            <>
              <input
                type="text"
                value={apiFilter}
                onChange={(e) => setApiFilter(e.target.value)}
                placeholder="Filter OpenAPI endpoints (e.g. macro, yield, index-funds)..."
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-100 outline-none"
              />
              <div className="space-y-2">
                {apis.map((ep) => (
                  <div
                    key={ep.tool_name}
                    className="rounded-lg border border-slate-800 bg-slate-900/50 p-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-emerald-300">{ep.path}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {ep.method}
                      </span>
                    </div>
                    <div className="mt-1 text-slate-200">{ep.summary}</div>
                    {ep.parameters.length > 0 && (
                      <div className="mt-1 font-mono text-[10px] text-slate-500">
                        params: {ep.parameters.join(", ")}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
