"use client";

import { useEffect, useId, useState } from "react";
import {
  Code,
  Maximize2,
  Minimize2,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

interface MermaidViewerProps {
  chart: string;
  title?: string;
}

export function MermaidViewer({
  chart,
  title = "LangGraph Topology",
}: MermaidViewerProps) {
  const reactId = useId().replace(/:/g, "");
  const [svg, setSvg] = useState<string>("");
  const [renderError, setRenderError] = useState<string | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [showSource, setShowSource] = useState(false);
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    let cancelled = false;

    async function renderMermaid() {
      if (!chart.trim()) {
        setSvg("");
        return;
      }
      try {
        setRenderError(null);
        const mermaid = (await import("mermaid")).default;
        mermaid.initialize({
          startOnLoad: false,
          theme: "dark",
          securityLevel: "loose",
          flowchart: {
            curve: "basis",
          },
          themeVariables: {
            darkMode: true,
            background: "#020617",
            primaryColor: "#0f172a",
            primaryTextColor: "#e2e8f0",
            primaryBorderColor: "#38bdf8",
            lineColor: "#64748b",
            secondaryColor: "#1e293b",
            tertiaryColor: "#0f172a",
          },
        });
        const renderId = `aria_mermaid_${reactId}_${Date.now()}`;
        const result = await mermaid.render(renderId, chart);
        if (!cancelled) {
          setSvg(result.svg);
        }
      } catch (err) {
        if (!cancelled) {
          setRenderError(err instanceof Error ? err.message : String(err));
        }
      }
    }

    void renderMermaid();
    return () => {
      cancelled = true;
    };
  }, [chart, reactId]);

  useEffect(() => {
    if (!isFullscreen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setIsFullscreen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isFullscreen]);

  const zoomOut = () => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
  const zoomIn = () => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))));
  const resetZoom = () => setZoom(1);

  return (
    <>
      <div className="mb-3 overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
        <div className="flex items-center justify-between border-b border-slate-800/80 bg-slate-900/70 px-2.5 py-1.5 text-[11px]">
          <span className="font-medium text-slate-300">{title}</span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setShowSource((v) => !v)}
              title={showSource ? "Show diagram" : "Show Mermaid source"}
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <Code className="h-3 w-3" />
              {showSource ? "Diagram" : "Source"}
            </button>
            <button
              type="button"
              onClick={() => setIsFullscreen(true)}
              title="Open full screen"
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-cyan-300 hover:bg-slate-800 hover:text-cyan-200"
            >
              <Maximize2 className="h-3 w-3" />
              Full Screen
            </button>
          </div>
        </div>

        {showSource || renderError ? (
          <div className="max-h-56 overflow-auto p-2.5">
            {renderError && (
              <div className="mb-2 rounded border border-amber-500/30 bg-amber-950/30 px-2 py-1 text-[10px] text-amber-200">
                Mermaid render error: {renderError}
              </div>
            )}
            <pre className="font-mono text-[10px] text-slate-300 whitespace-pre">
              {chart}
            </pre>
          </div>
        ) : svg ? (
          <div
            onClick={() => setIsFullscreen(true)}
            title="Click to expand full screen"
            className="max-h-60 cursor-zoom-in overflow-auto p-2.5 [&>svg]:h-auto [&>svg]:w-full [&>svg]:max-w-full"
            dangerouslySetInnerHTML={{ __html: svg }}
          />
        ) : (
          <div className="p-3 text-[11px] text-slate-500">Rendering diagram...</div>
        )}
      </div>

      {isFullscreen && (
        <div className="fixed inset-0 z-50 flex flex-col bg-slate-950/95 backdrop-blur-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-950 px-5 py-3">
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-slate-100">{title}</span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-400">
                {Math.round(zoom * 100)}%
              </span>
            </div>

            <div className="flex items-center gap-2 text-xs">
              <button
                type="button"
                onClick={zoomOut}
                title="Zoom out"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200 hover:border-cyan-500/60"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={zoomIn}
                title="Zoom in"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200 hover:border-cyan-500/60"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={resetZoom}
                title="Reset zoom"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200 hover:border-cyan-500/60"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
              <button
                type="button"
                onClick={() => setShowSource((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200 hover:border-cyan-500/60"
              >
                <Code className="h-3.5 w-3.5" />
                {showSource ? "Diagram" : "Source"}
              </button>
              <button
                type="button"
                onClick={() => setIsFullscreen(false)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1 font-semibold text-slate-950 hover:bg-cyan-400"
              >
                <Minimize2 className="h-3.5 w-3.5" />
                Exit Full Screen
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-auto p-6">
            {showSource || renderError ? (
              <pre className="mx-auto max-w-5xl rounded-xl border border-slate-800 bg-slate-900/70 p-4 font-mono text-xs text-slate-200 whitespace-pre overflow-auto">
                {chart}
              </pre>
            ) : svg ? (
              <div className="flex min-h-full items-start justify-center">
                <div
                  style={{ width: `${Math.round(zoom * 100)}%` }}
                  className="rounded-xl border border-slate-800/80 bg-slate-900/40 p-6 [&>svg]:!max-w-none [&>svg]:w-full [&>svg]:h-auto"
                  dangerouslySetInnerHTML={{ __html: svg }}
                />
              </div>
            ) : (
              <div className="text-center text-sm text-slate-400">Rendering diagram...</div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
