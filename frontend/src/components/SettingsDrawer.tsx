"use client";

import { useEffect, useState } from "react";
import { Brain, Cpu, Plus, RefreshCw, Save, X } from "lucide-react";
import { API_BASE } from "@/lib/sse";
import type {
  AnalystUsersResponse,
  MemoryContext,
  ModelDiscovery,
  ModelsResponse,
} from "@/lib/types";

interface SettingsDrawerProps {
  open: boolean;
  userId: string;
  users: string[];
  onSelectUser: (userId: string) => void;
  onUsersChange: (users: string[]) => void;
  onClose: () => void;
}

export function SettingsDrawer({
  open,
  userId,
  users,
  onSelectUser,
  onUsersChange,
  onClose,
}: SettingsDrawerProps) {
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [selectedPreset, setSelectedPreset] = useState("local-default");
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [customMode, setCustomMode] = useState<Record<string, boolean>>({});
  const [discoveryUrl, setDiscoveryUrl] = useState("http://localhost:11434");
  const [discovery, setDiscovery] = useState<ModelDiscovery | null>(null);
  const [scanningModels, setScanningModels] = useState(false);
  const [memory, setMemory] = useState<MemoryContext | null>(null);
  const [prefFormat, setPrefFormat] = useState("");
  const [prefMetrics, setPrefMetrics] = useState("");
  const [newUserId, setNewUserId] = useState("");
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    async function load() {
      const [mRes, memRes, usersRes] = await Promise.all([
        fetch(`${API_BASE}/api/models`),
        fetch(`${API_BASE}/api/memory/${encodeURIComponent(userId)}`),
        fetch(`${API_BASE}/api/memory/users`),
      ]);
      if (mRes.ok) {
        const mJson = (await mRes.json()) as ModelsResponse;
        setModels(mJson);
        setSelectedPreset(mJson.active_preset);
        setOverrides(mJson.overrides || {});
        if (mJson.discovery) {
          setDiscovery(mJson.discovery);
          if (mJson.discovery.source_url) {
            setDiscoveryUrl(mJson.discovery.source_url);
          }
        } else if (mJson.ollama_base_url) {
          setDiscoveryUrl(mJson.ollama_base_url);
        }
      }
      if (memRes.ok) {
        const memJson = (await memRes.json()) as MemoryContext;
        setMemory(memJson);
        setPrefFormat(String(memJson.preferences.preferred_format || ""));
        setPrefMetrics(String(memJson.preferences.preferred_metrics || ""));
      }
      if (usersRes.ok) {
        const usersJson = (await usersRes.json()) as AnalystUsersResponse;
        if (usersJson.users.length > 0) {
          onUsersChange(usersJson.users);
        }
      }
    }
    void load();
  }, [open, userId, onUsersChange]);

  if (!open) return null;

  const saveModels = async () => {
    setErrorMsg(null);
    const res = await fetch(`${API_BASE}/api/models/preset`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: selectedPreset, overrides }),
    });
    if (res.ok) {
      const mJson = (await res.json()) as ModelsResponse;
      setModels(mJson);
      setOverrides(mJson.overrides || {});
      setStatusMsg("Model preset and agent overrides updated.");
    } else {
      const body = (await res.json().catch(() => ({}))) as { detail?: string };
      setErrorMsg(body.detail || "Failed to update model config.");
    }
  };

  const scanModels = async () => {
    const trimmed = discoveryUrl.trim();
    if (!trimmed) return;
    setScanningModels(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await fetch(`${API_BASE}/api/models/discover`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_url: trimmed }),
      });
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { detail?: string };
        setErrorMsg(body.detail || "Failed to probe model endpoint.");
        return;
      }
      const data = (await res.json()) as {
        discovery: ModelDiscovery;
        catalog_models: string[];
      };
      setDiscovery(data.discovery);
      setModels((prev) =>
        prev
          ? {
              ...prev,
              discovery: data.discovery,
              catalog_models: data.catalog_models,
            }
          : prev
      );
      if (data.discovery.reachable) {
        setStatusMsg(
          `Detected ${data.discovery.models.length} model(s) from ${data.discovery.source_url}.`
        );
      } else {
        setErrorMsg(
          `Could not list models at ${data.discovery.source_url}: ${
            data.discovery.error || "unreachable"
          }`
        );
      }
    } finally {
      setScanningModels(false);
    }
  };

  const savePreferences = async () => {
    setErrorMsg(null);
    const res = await fetch(
      `${API_BASE}/api/memory/${encodeURIComponent(userId)}/preferences`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preferred_format: prefFormat.trim() || null,
          preferred_metrics: prefMetrics.trim() || null,
        }),
      }
    );
    if (res.ok) {
      setStatusMsg(`Saved long-term preferences for '${userId}'.`);
    }
  };

  const createProfile = async () => {
    const trimmed = newUserId.trim();
    if (!trimmed) return;
    setErrorMsg(null);
    setStatusMsg(null);
    const res = await fetch(`${API_BASE}/api/memory/users`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: trimmed }),
    });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { detail?: string };
      setErrorMsg(body.detail || `Failed to create analyst profile '${trimmed}'.`);
      return;
    }
    const data = (await res.json()) as { user_id: string; users: string[] };
    onUsersChange(data.users);
    onSelectUser(data.user_id);
    setNewUserId("");
    setStatusMsg(`Created analyst profile '${data.user_id}' and set as active.`);
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-xl flex-col border-l border-slate-800 bg-slate-950 p-5 overflow-y-auto">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-100">
            Model Routing & Long-Term Memory
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {statusMsg && (
          <div className="mb-4 rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-200">
            {statusMsg}
          </div>
        )}
        {errorMsg && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}

        <section className="mb-6 rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-xs space-y-3">
          <div className="flex items-center gap-2 font-semibold text-cyan-300">
            <Cpu className="h-4 w-4" />
            Per-Agent Model Preset & Overrides
          </div>

          {models && (
            <>
              <div>
                <label className="mb-1 block text-slate-400">Active Preset</label>
                <select
                  value={selectedPreset}
                  onChange={(e) => setSelectedPreset(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100 outline-none"
                >
                  {Object.entries(models.presets).map(([name, desc]) => (
                    <option key={name} value={name}>
                      {name} — {desc}
                    </option>
                  ))}
                </select>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-slate-300">
                    Model Source (Ollama or OpenAI-compatible `/v1`)
                  </span>
                  {discovery && (
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        discovery.reachable
                          ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                          : "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                      }`}
                    >
                      {discovery.reachable
                        ? `${discovery.source_kind}: ${discovery.models.length} found`
                        : "Not detected"}
                    </span>
                  )}
                </div>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={discoveryUrl}
                    onChange={(e) => setDiscoveryUrl(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void scanModels();
                      }
                    }}
                    placeholder="http://localhost:11434 or http://localhost:1234/v1"
                    className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-100 outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => void scanModels()}
                    disabled={scanningModels || !discoveryUrl.trim()}
                    className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
                  >
                    <RefreshCw
                      className={`h-3 w-3 ${scanningModels ? "animate-spin" : ""}`}
                    />
                    Detect
                  </button>
                </div>
                {discovery && !discovery.reachable && (
                  <p className="text-[11px] text-slate-400">
                    Specify where Ollama or an OpenAI-compatible server is running and click{" "}
                    <span className="text-slate-200">Detect</span>, or select from the Preset
                    Catalog / Custom option below.
                  </p>
                )}
              </div>

              <div className="space-y-2">
                {Object.entries(models.agents).map(([role, spec]) => {
                  const detectedModels =
                    discovery?.models && discovery.models.length > 0
                      ? discovery.models
                      : (models.ollama_models || []).map((m) => `ollama/${m}`);
                  const catalogModels = (models.catalog_models || []).filter(
                    (m) => !detectedModels.includes(m)
                  );
                  const currentVal = overrides[role] ?? "";
                  const isKnown =
                    currentVal === "" ||
                    detectedModels.includes(currentVal) ||
                    catalogModels.includes(currentVal);
                  const showCustomInput = Boolean(customMode[role]) || !isKnown;
                  const selectVal = showCustomInput ? "__custom__" : currentVal;

                  return (
                    <div key={role} className="space-y-1">
                      <div className="grid grid-cols-3 items-center gap-2">
                        <span className="font-mono text-slate-300">{role}</span>
                        <select
                          value={selectVal}
                          aria-label={`${role} model selection`}
                          onChange={(e) => {
                            const val = e.target.value;
                            if (val === "__custom__") {
                              setCustomMode((prev) => ({ ...prev, [role]: true }));
                              return;
                            }
                            setCustomMode((prev) => ({ ...prev, [role]: false }));
                            setOverrides((prev) => ({ ...prev, [role]: val }));
                          }}
                          className="col-span-2 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-100 outline-none"
                        >
                          <option value="">
                            {currentVal
                              ? "Use preset default"
                              : `Preset default (${spec.provider}/${spec.model})`}
                          </option>
                          {detectedModels.length > 0 && (
                            <optgroup label={`Detected (${discovery?.source_url || "Ollama"})`}>
                              {detectedModels.map((m) => (
                                <option key={m} value={m}>
                                  {m}
                                </option>
                              ))}
                            </optgroup>
                          )}
                          {catalogModels.length > 0 && (
                            <optgroup label="Preset Catalog">
                              {catalogModels.map((m) => (
                                <option key={m} value={m}>
                                  {m}
                                </option>
                              ))}
                            </optgroup>
                          )}
                          <option value="__custom__">Custom provider/model...</option>
                        </select>
                      </div>
                      {showCustomInput && (
                        <div className="grid grid-cols-3 gap-2">
                          <span />
                          <input
                            type="text"
                            value={currentVal}
                            onChange={(e) =>
                              setOverrides((prev) => ({ ...prev, [role]: e.target.value }))
                            }
                            placeholder="provider/model (e.g. ollama/qwen3.5:4b-mlx)"
                            className="col-span-2 rounded-lg border border-cyan-500/40 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-100 outline-none"
                          />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => void saveModels()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-cyan-400"
              >
                <Save className="h-3.5 w-3.5" />
                Apply Model Config
              </button>
            </>
          )}
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-xs space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-semibold text-purple-300">
              <Brain className="h-4 w-4" />
              Long-Term Memory
            </div>
            <select
              value={userId}
              onChange={(e) => onSelectUser(e.target.value)}
              aria-label="Inspect Analyst Profile"
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 outline-none"
            >
              {users.map((u) => (
                <option key={u} value={u}>
                  {u}
                </option>
              ))}
            </select>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={newUserId}
              onChange={(e) => setNewUserId(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void createProfile();
                }
              }}
              placeholder="New analyst ID (e.g. equity_pm)"
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 outline-none"
            />
            <button
              type="button"
              onClick={() => void createProfile()}
              disabled={!newUserId.trim()}
              className="inline-flex items-center gap-1 rounded-lg border border-purple-500/50 bg-purple-500/20 px-3 py-1.5 font-semibold text-purple-200 hover:bg-purple-500/30 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
              Create Profile
            </button>
          </div>

          <div className="grid gap-2">
            <input
              type="text"
              value={prefFormat}
              onChange={(e) => setPrefFormat(e.target.value)}
              placeholder="Preferred format (e.g. concise_bullet_table)"
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 outline-none"
            />
            <input
              type="text"
              value={prefMetrics}
              onChange={(e) => setPrefMetrics(e.target.value)}
              placeholder="Preferred metrics (e.g. Sharpe, Sortino, Max Drawdown)"
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 outline-none"
            />
            <button
              type="button"
              onClick={() => void savePreferences()}
              className="w-fit inline-flex items-center gap-1.5 rounded-lg bg-purple-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-purple-400"
            >
              <Save className="h-3.5 w-3.5" />
              Save Preferences
            </button>
          </div>

          {memory && memory.feedback_notes.length > 0 && (
            <div>
              <div className="mb-1 font-semibold text-amber-300">Human Feedback Notes</div>
              <ul className="space-y-1 text-slate-300">
                {memory.feedback_notes.map((n, i) => (
                  <li key={i} className="rounded border border-slate-800 bg-slate-950 p-2">
                    {n}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {memory && memory.historic_qa.length > 0 && (
            <div>
              <div className="mb-1 font-semibold text-emerald-300">
                Historic Q&A ({memory.historic_qa.length})
              </div>
              <div className="space-y-1.5">
                {memory.historic_qa.map((item, i) => (
                  <div key={i} className="rounded border border-slate-800 bg-slate-950 p-2">
                    <div className="font-medium text-slate-200">{item.query}</div>
                    <div className="mt-0.5 text-slate-400">{item.summary}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
