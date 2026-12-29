import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChevronRight, Play, Trophy } from "lucide-react";
import type { MatchDocument } from "../types/match";
import { formatShortClock, SHOT_COPY } from "../lib/domainCopy";
import { SHOT_TYPE_META, type MatchAnalyticsResult } from "../lib/matchAnalytics";
import { RacketSmashIcon, RallyExchangeIcon } from "./BadmintonIcons";
import { Card } from "./ui";

export function GroupACharts({
  matchData,
  analytics,
  onJumpToFrame,
}: {
  matchData?: MatchDocument;
  analytics: MatchAnalyticsResult;
  onJumpToFrame?: (frame: number) => void;
  onEditRally?: (rallyId: number, patch: any) => void;
  editable?: boolean;
}) {
  const best = analytics.bestShot;
  const playerMap = Object.fromEntries((analytics.players || []).map((p) => [p.id, p]));
  const fps = matchData?.video?.fps || 30;
  const startFrame = matchData?.video?.start_frame || 0;

  const teamALabel =
    (analytics.players || [])
      .filter((p) => p.team === "A")
      .map((p) => p.name)
      .join(" / ") || "Đội A";
  const teamBLabel =
    (analytics.players || [])
      .filter((p) => p.team === "B")
      .map((p) => p.name)
      .join(" / ") || "Đội B";

  const shotSpeedTimeline = (matchData?.shots || [])
    .filter((s) => s.speed_kmh !== null && s.speed_kmh !== undefined)
    .map((s) => ({
      idx: `#${s.idx}`,
      frame: s.frame,
      speedKmh: Math.round(Number(s.speed_kmh)),
      shotType: SHOT_COPY[s.shot_type || ""]?.shortLabel || s.shot_type || "Đánh cầu",
      player: playerMap[s.player_id]?.name || "VĐV",
      isSmash: s.shot_type === "Smash",
    }));

  // Technical Split Comparison Bars (Team A vs Team B across real detected shot types)
  const techRows = ["Smash", "Drop", "Clear", "Net", "Drive", "Lift", "Serve"].map((tKey) => {
    const found = analytics.shotDistribution.find((d) => d.type === tKey);
    const aCount = found?.A || 0;
    const bCount = found?.B || 0;
    return {
      key: tKey,
      label: SHOT_COPY[tKey]?.upperLabel || SHOT_TYPE_META[tKey]?.label || tKey,
      a: aCount,
      b: bCount,
      total: aCount + bCount,
    };
  });

  // Rally Duration Distribution (%) from real computed rallies
  const rTotal = Math.max(1, analytics.ralliesCount);
  const shortRallies = analytics.rallies.filter((r) => r.shotCount <= 4).length;
  const midRallies = analytics.rallies.filter((r) => r.shotCount >= 5 && r.shotCount <= 10).length;
  const longRallies = analytics.rallies.filter((r) => r.shotCount > 10).length;
  const rallyDistRows = [
    {
      label: "Ngắn (1 – 4 cú)",
      count: shortRallies,
      pct: analytics.ralliesCount > 0 ? Math.round((shortRallies * 100) / rTotal) : 0,
      barCls: "bg-red-600",
    },
    {
      label: "Trung bình (5 – 10 cú)",
      count: midRallies,
      pct: analytics.ralliesCount > 0 ? Math.round((midRallies * 100) / rTotal) : 0,
      barCls: "bg-red-500",
    },
    {
      label: "Bền bỉ (> 10 cú)",
      count: longRallies,
      pct: analytics.ralliesCount > 0 ? Math.round((longRallies * 100) / rTotal) : 0,
      barCls: "bg-slate-600",
    },
  ];

  // Key Moments (top speed Smashes + longest rally + fastest overall shot)
  const keyMoments: Array<{ title: string; sub: string; frame: number; icon: "smash" | "rally" }> = [];
  if (best) {
    const bestLabel = SHOT_COPY[best.shotType]?.shortLabel || best.shotType;
    keyMoments.push({
      title: best.speedKmh !== null ? `Pha ${bestLabel} ${Math.round(best.speedKmh)} km/h` : `Chạm nổi bật #${best.idx}`,
      sub: `${formatShortClock(best.timeSec)} · ${best.playerName}`,
      frame: best.frame,
      icon: "smash",
    });
  }
  const topSmashes = (matchData?.shots || [])
    .filter((s) => s.shot_type === "Smash" && (!best || s.idx !== best.idx))
    .sort((a, b) => (b.speed_kmh || 0) - (a.speed_kmh || 0))
    .slice(0, 2);
  topSmashes.forEach((s) => {
    const p = playerMap[s.player_id];
    const tSec = (startFrame + s.frame) / fps;
    keyMoments.push({
      title: s.speed_kmh ? `Đập cầu ${Math.round(s.speed_kmh)} km/h` : `Pha đập cầu #${s.idx}`,
      sub: `${formatShortClock(tSec)} · ${p?.name || "VĐV"}`,
      frame: s.frame,
      icon: "smash",
    });
  });
  if (analytics.longestRally) {
    keyMoments.push({
      title: `Pha cầu dài nhất ${analytics.longestRally.shotCount} cú đánh`,
      sub: `Pha #${analytics.longestRally.id} · ${analytics.longestRally.durationSec}s`,
      frame: analytics.longestRally.startFrame,
      icon: "rally",
    });
  }

  return (
    <div className="flex flex-col gap-4">
      {/* Row 1: SmashLog Technical Split Comparison (Left 7) + Rally Distribution & Key Moments (Right 5) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <Card className="p-4 sm:p-5 lg:col-span-7 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Chỉ số kỹ thuật &amp; Loại cú đánh</h3>
              <p className="text-[11px] text-slate-500">
                So sánh số lượng cú đánh theo đội từ dữ liệu phân tích
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px] font-semibold">
              <span className="inline-flex items-center gap-1.5 text-slate-700">
                <span className="w-2 h-2 rounded-full bg-red-600" /> {teamALabel}
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-500">
                <span className="w-2 h-2 rounded-full bg-slate-600" /> {teamBLabel}
              </span>
            </div>
          </div>

          <div className="flex flex-col gap-3 pt-1">
            {techRows.map((row) => {
              const denom = Math.max(1, row.total);
              const aShare = Math.round((row.a / denom) * 100);
              const bShare = row.total > 0 ? 100 - aShare : 0;
              return (
                <div key={row.key} className="flex flex-col gap-1">
                  <div className="grid grid-cols-3 items-center text-xs">
                    <span className="font-num text-sm font-bold text-red-600">{row.a}</span>
                    <span className="text-[10px] font-bold tracking-wide text-slate-500 text-center uppercase truncate">
                      {row.label}
                    </span>
                    <span className="font-num text-sm font-bold text-slate-800 text-right">{row.b}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-1 h-1.5">
                    <div className="bg-slate-100 rounded-l-full overflow-hidden flex justify-end">
                      <div className="bg-red-600 h-full rounded-l-full" style={{ width: `${aShare}%` }} />
                    </div>
                    <div className="bg-slate-100 rounded-r-full overflow-hidden flex justify-start">
                      <div className="bg-slate-600 h-full rounded-r-full" style={{ width: `${bShare}%` }} />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </Card>

        <div className="lg:col-span-5 flex flex-col gap-4">
          {/* Phân bố độ dài pha cầu */}
          <Card className="p-4 flex flex-col gap-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Phân bố độ dài pha cầu</h3>
              <p className="text-[11px] text-slate-500">
                Trung bình {analytics.avgShotsPerRally} cú / pha · Tổng {analytics.ralliesCount} pha cầu
              </p>
            </div>
            <div className="flex flex-col gap-2.5">
              {rallyDistRows.map((item) => (
                <div key={item.label} className="flex flex-col gap-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-700">{item.label}</span>
                    <span className="tabular-nums text-slate-600">
                      <b className="text-slate-900">{item.pct}%</b> ({item.count} pha)
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div className={`h-full rounded-full ${item.barCls}`} style={{ width: `${item.pct}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </Card>

          {/* Khoảnh khắc nổi bật */}
          <Card className="p-4 flex flex-col gap-2.5 flex-1">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900">Khoảnh khắc nổi bật</h3>
                <p className="text-[11px] text-slate-500">Các pha cầu đáng chú ý trong trận đấu</p>
              </div>
              <RacketSmashIcon className="w-4 h-4 text-red-600" />
            </div>

            {keyMoments.length === 0 ? (
              <div className="py-4 text-center text-xs text-slate-500 bg-slate-50 rounded-xl border border-slate-100">
                Chưa phát hiện khoảnh khắc nổi bật.
              </div>
            ) : (
              <div className="flex flex-col gap-2">
                {keyMoments.slice(0, 4).map((km, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => onJumpToFrame?.(km.frame)}
                    className="w-full flex items-center justify-between gap-2.5 p-2 rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-red-50 hover:border-red-200 text-left transition group"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span className="w-7 h-7 rounded-lg bg-red-100 text-red-600 flex items-center justify-center shrink-0">
                        {km.icon === "smash" ? <RacketSmashIcon className="w-3.5 h-3.5" /> : <RallyExchangeIcon className="w-3.5 h-3.5" />}
                      </span>
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-900 truncate">{km.title}</div>
                        <div className="text-[11px] text-slate-500 truncate">{km.sub}</div>
                      </div>
                    </div>
                    <ChevronRight className="w-4 h-4 text-slate-400 group-hover:text-red-600 shrink-0" />
                  </button>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>

      {/* Row 2: Shot Speed Timeline BarChart & Rally Details List */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4 flex flex-col gap-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Biểu đồ tốc độ cầu theo từng cú đánh (km/h)</h3>
            <p className="text-xs text-slate-500">
              Tổng {analytics.shotsCount} chạm cầu · Cột vàng cam là cú Smash
            </p>
          </div>
          {shotSpeedTimeline.length > 0 ? (
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shotSpeedTimeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="idx" tick={{ fontSize: 11, fill: "#64748B" }} />
                  <YAxis width={42} tick={{ fontSize: 11, fill: "#64748B" }} />
                  <Tooltip
                    formatter={(value: any, _name: any, props: any) => [
                      `${value} km/h (${props?.payload?.shotType || ""} · ${props?.payload?.player || ""})`,
                      "Tốc độ cầu",
                    ]}
                  />
                  <Bar dataKey="speedKmh" name="Tốc độ (km/h)" radius={[5, 5, 0, 0]} isAnimationActive={false}>
                    {shotSpeedTimeline.map((entry, idx) => (
                      <Cell key={idx} fill={entry.isSmash ? "#F59E0B" : "#DC2626"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-52 rounded-lg bg-slate-50 border border-slate-200 flex items-center justify-center text-xs text-slate-500 px-4 text-center">
              Chưa ghi nhận tốc độ từng cú đánh từ video này.
            </div>
          )}
        </Card>

        <Card className="p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
              <Trophy className="w-4 h-4 text-red-600" />
              Chi tiết từng pha cầu ({analytics.ralliesCount})
            </h3>
            {analytics.longestRally ? (
              <span className="text-xs font-medium text-red-700 bg-red-50 border border-red-200 px-2 py-0.5 rounded-md">
                Dài nhất: Pha #{analytics.longestRally.id} ({analytics.longestRally.shotCount} cú)
              </span>
            ) : null}
          </div>
          <div className="max-h-52 overflow-y-auto divide-y divide-slate-100 border border-slate-200 rounded-lg">
            {analytics.rallies.length === 0 ? (
              <div className="p-4 text-xs text-slate-500 text-center">Chưa có pha cầu nào được ghi nhận.</div>
            ) : (
              analytics.rallies.map((r) => {
                const startClock = formatShortClock((startFrame + r.startFrame) / fps);
                const endClock = formatShortClock((startFrame + r.endFrame) / fps);
                return (
                  <div key={r.id} className="p-2.5 flex flex-wrap items-center justify-between gap-2 text-xs hover:bg-slate-50">
                    <div className="flex items-center gap-2.5">
                      <span className="font-semibold text-slate-800">Pha #{r.id}</span>
                      <span className="text-slate-600 tabular-nums">
                        {r.shotCount} cú chạm · {r.durationSec}s
                      </span>
                      <span className="text-[11px] text-slate-400 tabular-nums">
                        {startClock}–{endClock}
                      </span>
                    </div>

                    {onJumpToFrame ? (
                      <button
                        type="button"
                        onClick={() => onJumpToFrame(r.startFrame)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-red-50 hover:text-red-700 font-medium text-slate-800"
                      >
                        <Play className="w-3 h-3" /> Xem pha cầu
                      </button>
                    ) : null}
                  </div>
                );
              })
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
