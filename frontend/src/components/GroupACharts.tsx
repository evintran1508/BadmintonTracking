import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Play, Flame, Trophy } from "lucide-react";
import type { EndReason, MatchAnalyticsResult } from "../lib/matchAnalytics";
import { Card, ConfidenceBadge } from "./ui";

const REASON_LABELS: Record<EndReason, string> = {
  winner: "Winner (Ghi điểm trực tiếp)",
  unforced_error: "Lỗi tự đánh hỏng",
  forced_error: "Lỗi do ép cầu",
  unknown: "Chưa rõ",
};

export function GroupACharts({
  analytics,
  onJumpToFrame,
  onEditRally,
  editable = true,
}: {
  analytics: MatchAnalyticsResult;
  onJumpToFrame?: (frame: number) => void;
  onEditRally?: (rallyId: number, patch: { winner_team?: "A" | "B"; end_reason?: EndReason }) => void;
  editable?: boolean;
}) {
  const best = analytics.bestShot;
  const outcomeRows = [
    {
      category: "Winner",
      teamA: analytics.outcomes.A.winner,
      teamB: analytics.outcomes.B.winner,
    },
    {
      category: "Lỗi tự hỏng",
      teamA: analytics.outcomes.A.unforced_error,
      teamB: analytics.outcomes.B.unforced_error,
    },
    {
      category: "Lỗi ép cầu",
      teamA: analytics.outcomes.A.forced_error,
      teamB: analytics.outcomes.B.forced_error,
    },
  ];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {/* Score Progression & Streaks */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Diễn biến điểm theo pha cầu</h3>
            <p className="text-xs text-slate-500">
              Chuỗi thắng dài nhất: Đội A {analytics.streaks.maxStreakA} điểm · Đội B {analytics.streaks.maxStreakB} điểm
            </p>
          </div>
          <ConfidenceBadge tier={analytics.confidence.winnerError} />
        </div>
        <div className="h-52 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={analytics.scoreTimeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#64748B" }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#64748B" }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Line
                type="stepAfter"
                dataKey="teamA"
                name="Đội A"
                stroke="#2563EB"
                strokeWidth={2.5}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
              <Line
                type="stepAfter"
                dataKey="teamB"
                name="Đội B"
                stroke="#EC4899"
                strokeWidth={2.5}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {/* Smash Speeds & Best Shot */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Thống kê Smash & Tốc độ cầu</h3>
            <p className="text-xs text-slate-500">
              Tổng Smash: {analytics.smashCount} (A: {analytics.smashByTeam.A} · B: {analytics.smashByTeam.B})
              {analytics.avgSmashKmh !== null ? ` · TB ${analytics.avgSmashKmh} km/h` : ""}
            </p>
          </div>
          <ConfidenceBadge tier={analytics.confidence.shuttleSpeed} />
        </div>

        {best ? (
          <div className="flex items-center justify-between gap-3 bg-orange-50 border border-orange-200 rounded-xl px-3.5 py-2.5">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-lg bg-orange-500 text-white flex items-center justify-center shrink-0">
                <Flame className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-semibold text-slate-900 truncate">
                  Cú đánh nổi bật: {best.playerName} (Đội {best.team}) · {best.shotType}
                </div>
                <div className="text-[11px] text-slate-600">
                  Chạm #{best.idx} · {best.timeSec}s
                </div>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <div className="text-right">
                <div className="font-num text-2xl font-bold text-orange-600 leading-none">
                  {best.speedKmh !== null ? Math.round(best.speedKmh) : "—"}
                </div>
                <div className="text-[10px] font-medium text-slate-500">
                  {best.speedKmh !== null ? "km/h" : "Chưa đo được"}
                </div>
              </div>
              {onJumpToFrame ? (
                <button
                  type="button"
                  onClick={() => onJumpToFrame(best.frame)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium bg-white border border-orange-200 text-orange-700 rounded-lg hover:bg-orange-100"
                >
                  <Play className="w-3 h-3" /> Xem
                </button>
              ) : null}
            </div>
          </div>
        ) : null}

        {analytics.smashSpeedSeries.length > 0 ? (
          <div className="h-36 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.smashSpeedSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="player" tick={{ fontSize: 11, fill: "#64748B" }} />
                <YAxis width={40} tick={{ fontSize: 10.5, fill: "#64748B" }} />
                <Tooltip />
                <Bar dataKey="speedKmh" name="Tốc độ Smash (km/h)" radius={[6, 6, 0, 0]} isAnimationActive={false}>
                  {analytics.smashSpeedSeries.map((entry, idx) => (
                    <Cell key={idx} fill={entry.team === "A" ? "#2563EB" : "#EC4899"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="h-36 rounded-lg bg-slate-50 border border-slate-200 flex items-center justify-center text-xs text-slate-500 px-4 text-center">
            Chưa đo được tốc độ Smash từ video (hệ thống giữ null theo quy tắc minh bạch).
          </div>
        )}
      </Card>

      {/* Winner vs Unforced Error & Rally Length Histogram */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Winner & Lỗi (Ước lượng + Sửa tay)</h3>
            <p className="text-xs text-slate-500">
              Cần xác nhận thủ công ở bảng pha cầu bên cạnh để tăng độ tin cậy
            </p>
          </div>
          <ConfidenceBadge tier={analytics.confidence.winnerError} />
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="h-44">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={outcomeRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="category" tick={{ fontSize: 10.5, fill: "#64748B" }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 10.5, fill: "#64748B" }} />
                <Tooltip />
                <Bar dataKey="teamA" name="Đội A" fill="#2563EB" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="teamB" name="Đội B" fill="#EC4899" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="h-44">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.rallyLengthBuckets}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bucket" tick={{ fontSize: 10.5, fill: "#64748B" }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 10.5, fill: "#64748B" }} />
                <Tooltip />
                <Bar dataKey="count" name="Số pha cầu" fill="#10B981" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>

      {/* Rally List with Click-to-Seek and Inline Manual Override */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <Trophy className="w-4 h-4 text-emerald-600" />
            Chi tiết từng pha cầu ({analytics.ralliesCount})
          </h3>
          {analytics.longestRally ? (
            <span className="text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded-md">
              Dài nhất: Pha #{analytics.longestRally.id} ({analytics.longestRally.shotCount} cú)
            </span>
          ) : null}
        </div>
        <div className="max-h-56 overflow-y-auto divide-y divide-slate-100 border border-slate-200 rounded-lg">
          {analytics.rallies.length === 0 ? (
            <div className="p-4 text-xs text-slate-500 text-center">Chưa có pha cầu nào được ghi nhận.</div>
          ) : (
            analytics.rallies.map((r) => (
              <div key={r.id} className="p-2.5 flex flex-wrap items-center justify-between gap-2 text-xs hover:bg-slate-50">
                <div className="flex items-center gap-2">
                  {onJumpToFrame ? (
                    <button
                      type="button"
                      onClick={() => onJumpToFrame(r.startFrame)}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-100 hover:bg-emerald-50 hover:text-emerald-700 font-medium text-slate-800"
                    >
                      <Play className="w-3 h-3" /> Pha {r.id}
                    </button>
                  ) : (
                    <span className="font-semibold text-slate-800">Pha {r.id}</span>
                  )}
                  <span className="text-slate-600 tabular-nums">
                    {r.shotCount} cú · {r.durationSec}s
                  </span>
                  <span className="font-num text-sm font-bold text-slate-900">
                    {r.scoreA}-{r.scoreB}
                  </span>
                </div>

                {editable && onEditRally ? (
                  <div className="flex items-center gap-1.5">
                    <select
                      aria-label={`Đội thắng pha ${r.id}`}
                      value={r.winnerTeam || "A"}
                      onChange={(e) =>
                        onEditRally(r.id, { winner_team: e.target.value === "B" ? "B" : "A" })
                      }
                      className="border border-slate-200 rounded px-1.5 py-0.5 text-[11px] bg-white"
                    >
                      <option value="A">Đội A thắng</option>
                      <option value="B">Đội B thắng</option>
                    </select>
                    <select
                      aria-label={`Lý do kết thúc pha ${r.id}`}
                      value={r.endReason}
                      onChange={(e) =>
                        onEditRally(r.id, { end_reason: e.target.value as EndReason })
                      }
                      className="border border-slate-200 rounded px-1.5 py-0.5 text-[11px] bg-white"
                    >
                      <option value="winner">Winner</option>
                      <option value="unforced_error">Lỗi tự hỏng</option>
                      <option value="forced_error">Lỗi ép cầu</option>
                      <option value="unknown">Chưa rõ</option>
                    </select>
                  </div>
                ) : (
                  <span className="text-[11px] text-slate-600">
                    Đội {r.winnerTeam || "—"} · {REASON_LABELS[r.endReason]}
                  </span>
                )}
              </div>
            ))
          )}
        </div>
      </Card>
    </div>
  );
}
