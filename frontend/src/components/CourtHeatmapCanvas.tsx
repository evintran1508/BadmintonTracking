import React, { useEffect, useMemo, useRef, useState } from "react";
import type { MatchDocument } from "../types/match";
import { buildPlayerColorMap } from "../lib/matchAnalytics";

declare global {
  interface Window {
    __heatmapDrawn?: boolean;
  }
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "").trim();
  if (clean.length === 3) {
    const r = parseInt(clean[0] + clean[0], 16);
    const g = parseInt(clean[1] + clean[1], 16);
    const b = parseInt(clean[2] + clean[2], 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    if (!Number.isNaN(r) && !Number.isNaN(g) && !Number.isNaN(b)) {
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
  }
  return `rgba(37, 99, 235, ${alpha})`;
}

const SHOT_CHAR: Record<string, string> = {
  Smash: "S",
  Net: "N",
  Drop: "D",
  Clear: "C",
  Drive: "V",
  Serve: "F",
  Lift: "L",
};

export function CourtHeatmapCanvas({
  matchData,
  initialMode = "positions",
  compact = false,
  onJumpToFrame,
}: {
  matchData: MatchDocument;
  initialMode?: "positions" | "landing";
  compact?: boolean;
  onJumpToFrame?: (frame: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [layerMode, setLayerMode] = useState<"positions" | "landing">(initialMode);
  const [selectedPlayerId, setSelectedPlayerId] = useState<string>("all");
  const playerColorMap = useMemo(() => buildPlayerColorMap(matchData.players || []), [matchData.players]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !matchData?.court?.dims_m) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const pad = compact ? 10 : 18;
    const cw = w - pad * 2;
    const ch = h - pad * 2;
    const courtW = matchData.court.dims_m.width || 6.1;
    const courtL = matchData.court.dims_m.length || 13.4;

    // Bright clean court surface
    ctx.fillStyle = "#F8FAFC";
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "#ECFDF5";
    ctx.fillRect(pad, pad, cw, ch);

    // Court markings
    ctx.strokeStyle = "#10B981";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(pad, pad, cw, ch);

    const toPx = (xm: number, ym: number): [number, number] => [
      pad + Math.max(0, Math.min(1, xm / courtW)) * cw,
      pad + Math.max(0, Math.min(1, ym / courtL)) * ch,
    ];

    // Doubles alleys / singles side lines
    const alleyOff = (0.46 / courtW) * cw;
    ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad + alleyOff, pad);
    ctx.lineTo(pad + alleyOff, pad + ch);
    ctx.moveTo(pad + cw - alleyOff, pad);
    ctx.lineTo(pad + cw - alleyOff, pad + ch);
    // Short service lines & back service lines
    const yNet = pad + (6.7 / courtL) * ch;
    const yShortTop = pad + ((6.7 - 1.98) / courtL) * ch;
    const yShortBot = pad + ((6.7 + 1.98) / courtL) * ch;
    ctx.moveTo(pad, yShortTop);
    ctx.lineTo(pad + cw, yShortTop);
    ctx.moveTo(pad, yShortBot);
    ctx.lineTo(pad + cw, yShortBot);
    ctx.moveTo(pad + cw / 2, pad);
    ctx.lineTo(pad + cw / 2, yShortTop);
    ctx.moveTo(pad + cw / 2, yShortBot);
    ctx.lineTo(pad + cw / 2, pad + ch);
    ctx.stroke();

    // Net line
    ctx.strokeStyle = "#0F172A";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(pad, yNet);
    ctx.lineTo(pad + cw, yNet);
    ctx.stroke();
    ctx.setLineDash([]);

    if (layerMode === "positions") {
      for (const fr of matchData.frames || []) {
        for (const p of matchData.players || []) {
          if (selectedPlayerId !== "all" && p.id !== selectedPlayerId) continue;
          const pf = fr.players?.[p.id];
          if (!pf?.foot_court_m) continue;
          const [px, py] = toPx(pf.foot_court_m[0], pf.foot_court_m[1]);
          const pCol = playerColorMap[p.id] || "#2563EB";
          ctx.fillStyle = hexToRgba(pCol, 0.11);
          ctx.beginPath();
          ctx.arc(px, py, compact ? 7 : 10, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    } else {
      for (const s of matchData.shots || []) {
        if (selectedPlayerId !== "all" && s.player_id !== selectedPlayerId) continue;
        if (!s.to_court_m) continue;
        const [px, py] = toPx(s.to_court_m[0], s.to_court_m[1]);
        const pCol = playerColorMap[s.player_id] || "#2563EB";
        const isSmash = s.shot_type === "Smash";

        // Draw faint trajectory path from hitter position to landing point
        if (s.from_court_m) {
          const [fx, fy] = toPx(s.from_court_m[0], s.from_court_m[1]);
          ctx.strokeStyle = hexToRgba(pCol, isSmash ? 0.45 : 0.24);
          ctx.lineWidth = isSmash ? 1.5 : 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(fx, fy);
          ctx.lineTo(px, py);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Glow halo in player's own color
        ctx.fillStyle = hexToRgba(pCol, isSmash ? 0.34 : 0.22);
        ctx.beginPath();
        ctx.arc(px, py, isSmash ? 11 : 8, 0, Math.PI * 2);
        ctx.fill();

        if (isSmash) {
          ctx.strokeStyle = "#DC2626";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(px, py, 7.5, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = pCol;
        ctx.beginPath();
        ctx.arc(px, py, isSmash ? 5.2 : 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1;
        ctx.stroke();

        const ch = SHOT_CHAR[s.shot_type || "Drive"] || "";
        if (ch && !compact) {
          ctx.fillStyle = "#0F172A";
          ctx.font = '700 8px "Be Vietnam Pro", sans-serif';
          ctx.fillText(ch, px + 6, py + 3);
        }
      }
    }

    // Court side labels
    ctx.fillStyle = "#64748B";
    ctx.font = '600 10px "Be Vietnam Pro", sans-serif';
    ctx.fillText("Sân xa (Đội B)", pad + 4, pad + 12);
    ctx.fillText("Sân gần (Đội A)", pad + 4, pad + ch - 5);

    window.__heatmapDrawn = true;
  }, [matchData, layerMode, selectedPlayerId, compact, playerColorMap]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onJumpToFrame || layerMode !== "landing") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const pad = compact ? 10 : 18;
    const cw = canvas.width - pad * 2;
    const ch = canvas.height - pad * 2;
    const courtW = matchData.court.dims_m.width || 6.1;
    const courtL = matchData.court.dims_m.length || 13.4;

    let bestFrame: number | null = null;
    let bestD = 22;
    for (const s of matchData.shots || []) {
      if (selectedPlayerId !== "all" && s.player_id !== selectedPlayerId) continue;
      if (!s.to_court_m) continue;
      const px = pad + (s.to_court_m[0] / courtW) * cw;
      const py = pad + (s.to_court_m[1] / courtL) * ch;
      const d = Math.hypot(px - cx, py - cy);
      if (d < bestD) {
        bestD = d;
        bestFrame = s.frame;
      }
    }
    if (bestFrame !== null) onJumpToFrame(bestFrame);
  };

  return (
    <div className="flex flex-col gap-3">
      {!compact ? (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex rounded-lg bg-slate-100 p-0.5 border border-slate-200">
            <button
              type="button"
              onClick={() => setLayerMode("positions")}
              className={`px-2.5 py-1 text-xs font-medium rounded-md transition ${
                layerMode === "positions" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Bản đồ vị trí
            </button>
            <button
              type="button"
              onClick={() => setLayerMode("landing")}
              className={`px-2.5 py-1 text-xs font-medium rounded-md transition ${
                layerMode === "landing" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Điểm rơi cầu
            </button>
          </div>

          <select
            aria-label="Lọc người chơi trên bản đồ sân"
            value={selectedPlayerId}
            onChange={(e) => setSelectedPlayerId(e.target.value)}
            className="text-xs bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-700"
          >
            <option value="all">Tất cả VĐV</option>
            {matchData.players.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} (Đội {p.team})
              </option>
            ))}
          </select>
        </div>
      ) : null}

      <div className="flex justify-center">
        <canvas
          id="heatmap-canvas"
          ref={canvasRef}
          width={compact ? 180 : 230}
          height={compact ? 300 : 380}
          onClick={handleCanvasClick}
          className="rounded-xl border border-slate-200 bg-slate-50 cursor-pointer max-w-full h-auto"
          title={layerMode === "landing" ? "Nhấp vào điểm rơi để nhảy tới khung hình" : "Mật độ di chuyển trên sân"}
        />
      </div>

      {!compact ? (
        <div className="flex flex-wrap items-center justify-center gap-2 text-[11px] text-slate-700">
          {matchData.players.map((p) => {
            const pCol = playerColorMap[p.id] || "#2563EB";
            const active = selectedPlayerId === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => setSelectedPlayerId((prev) => (prev === p.id ? "all" : p.id))}
                className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border transition ${
                  active ? "bg-slate-900 text-white border-slate-900" : "bg-white border-slate-200 hover:bg-slate-50"
                }`}
              >
                <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: pCol }} />
                {p.name}
              </button>
            );
          })}
          {layerMode === "landing" ? (
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-red-50 border border-red-200 text-red-700">
              <span className="w-2.5 h-2.5 rounded-full border-2 border-red-600" /> Viền đỏ: Smash
            </span>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
