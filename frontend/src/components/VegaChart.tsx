"use client";

import { useEffect, useRef } from "react";
import { Download } from "lucide-react";

interface VegaChartProps {
  spec: Record<string, unknown>;
}

export function VegaChart({ spec }: VegaChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    let finalize: (() => void) | undefined;

    async function render() {
      if (!containerRef.current) return;
      const vegaEmbed = (await import("vega-embed")).default;
      if (cancelled || !containerRef.current) return;

      const themedSpec = {
        ...spec,
        width: "container",
        height: 260,
        background: "transparent",
        config: {
          axis: {
            labelColor: "#94a3b8",
            titleColor: "#cbd5e1",
            gridColor: "#1e293b",
            domainColor: "#334155",
          },
          legend: {
            labelColor: "#cbd5e1",
            titleColor: "#e2e8f0",
          },
          title: {
            color: "#f1f5f9",
            fontSize: 13,
          },
          view: { stroke: "transparent" },
        },
      };

      const res = await vegaEmbed(
        containerRef.current,
        themedSpec as unknown as Parameters<typeof vegaEmbed>[1],
        { actions: false, renderer: "svg" }
      );
      finalize = () => res.finalize();
    }

    void render();
    return () => {
      cancelled = true;
      if (finalize) finalize();
    };
  }, [spec]);

  const handleDownload = () => {
    const blob = new Blob([JSON.stringify(spec, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "aria-chart.vl.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span className="font-medium text-cyan-300">
          {typeof spec.title === "string" ? spec.title : "Interactive Chart"}
        </span>
        <button
          type="button"
          onClick={handleDownload}
          className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800"
        >
          <Download className="h-3 w-3" />
          Vega-Lite JSON
        </button>
      </div>
      <div ref={containerRef} className="w-full" />
    </div>
  );
}
