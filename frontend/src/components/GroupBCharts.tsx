import React, { useMemo } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award } from "lucide-react";
import type { MatchDocument } from "../types/match";
import {
  buildPlayerColorMap,
  type MatchAnalyticsResult,
} from "../lib/matchAnalytics";
import { BadmintonCourtIcon } from "./BadmintonIcons";
import { CourtHeatmapCanvas } from "./CourtHeatmapCanvas";
import { Card } from "./ui";

export function GroupBCharts({
  matchData,
  analytics,
  onJumpToFrame,
  compactReport = false,
}: {
  matchData: MatchDocument;
  analytics: MatchAnalyticsResult;
  onJumpToFrame?: (frame: number) => void;
  compactReport?: boolean;
}) {
  const playerColorMap = useMemo(() => buildPlayerColorMap(matchData.players), [matchData.players]);

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* 2D Court Heatmap (positions + landing points) */}
        <Card className="p-4 lg:col-span-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Bản đồ di chuyển &amp; Điểm rơi</h3>
              <p className="text-xs text-slate-500">Mật độ bao sân &amp; vị trí tiếp xúc cầu</p>
            </div>
            <BadmintonCourtIcon className="w-4 h-4 text-emerald-700 shrink-0" />
          </div>
          <CourtHeatmapCanvas
            matchData={matchData}
            compact={compactReport}
            onJumpToFrame={onJumpToFrame}
          />
        </Card>

        {/* Running Speed Timeline */}
        <div className="lg:col-span-7 flex flex-col gap-4">
          <Card className="p-4 flex flex-col gap-3 flex-1">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                {analytics.hasMetricMovement ? "Tốc độ di chuyển theo thời gian (m/s)" : "Mức năng lượng tương đối theo thời gian"}
              </h3>
              <p className="text-xs text-slate-500">
                {analytics.hasMetricMovement
                  ? `Tổng quãng đường: ${analytics.totalDistanceM ?? 0} m · Tốc độ tối đa: ${analytics.maxPlayerSpeedMps ?? 0} m/s · Tỷ lệ tấn công: ${analytics.attackDefense.attackPct !== null ? `${analytics.attackDefense.attackPct}%` : "--"}`
                  : `Theo dõi trực tiếp theo khung hình · Tỷ lệ tấn công: ${analytics.attackDefense.attackPct !== null ? `${analytics.attackDefense.attackPct}%` : "--"}`}
              </p>
            </div>
            <div className="h-64 w-full flex-1">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={analytics.speedTimeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="timeLabel" tick={{ fontSize: 10.5, fill: "#64748B" }} />
                  <YAxis width={36} tick={{ fontSize: 10.5, fill: "#64748B" }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  {matchData.players.map((p) => (
                    <Line
                      key={p.id}
                      type="monotone"
                      dataKey={p.id}
                      name={p.name}
                      stroke={playerColorMap[p.id] || "#2563EB"}
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      </div>

      {/* Player Scouting Cards & Awards */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center gap-2">
          <Award className="w-4 h-4 text-red-600" />
          <h3 className="text-sm font-semibold text-slate-900">Hồ sơ từng vận động viên &amp; Tỷ lệ Công / Thủ</h3>
        </div>

        {analytics.awards.mvp ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 bg-slate-50 border border-slate-200 rounded-xl p-3 text-xs">
            <div>
              <div className="text-[11px] text-slate-500">MVP Trận đấu</div>
              <div className="font-semibold text-slate-900">{analytics.awards.mvp.name}</div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Di chuyển nhiều nhất</div>
              <div className="font-semibold text-slate-900">
                {analytics.awards.runningMachine
                  ? `${analytics.awards.runningMachine.name} (${analytics.awards.runningMachine.totalDistanceM ?? "—"}m)`
                  : "—"}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Chạm cầu nhiều nhất</div>
              <div className="font-semibold text-slate-900">
                {analytics.awards.bigHitter?.name} ({analytics.awards.bigHitter?.shotCount} cú)
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Kiểm soát lưới</div>
              <div className="font-semibold text-slate-900">
                {analytics.awards.netKing?.zonesPct
                  ? `${analytics.awards.netKing.name} (${Math.round(analytics.awards.netKing.zonesPct.front || 0)}%)`
                  : "—"}
              </div>
            </div>
          </div>
        ) : null}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {analytics.players.map((ps) => {
            const hasZones = ps.zonesPct !== null;
            const fPct = hasZones ? Math.round(ps.zonesPct!.front || 0) : 0;
            const mPct = hasZones ? Math.round(ps.zonesPct!.mid || 0) : 0;
            const bPct = hasZones ? Math.max(0, 100 - fPct - mPct) : 0;
            const attPct = ps.attackPct;
            const defPct = attPct !== null ? Math.max(0, 100 - attPct) : null;

            return (
              <div key={ps.id} className="border border-slate-200 rounded-xl p-3.5 bg-white flex flex-col gap-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: playerColorMap[ps.id] || ps.color }}
                    />
                    <span className="text-sm font-semibold text-slate-900">{ps.name}</span>
                    <span className="text-xs text-slate-500">Đội {ps.team}</span>
                  </div>
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-md bg-red-50 text-red-700 border border-red-200">
                    {ps.styleBadge}
                  </span>
                </div>

                <div className="grid grid-cols-4 gap-2 text-center bg-slate-50 rounded-lg p-2 border border-slate-100">
                  <div>
                    <div className="font-num text-lg font-bold text-slate-900">{ps.shotCount}</div>
                    <div className="text-[10px] text-slate-500">Chạm cầu</div>
                  </div>
                  <div>
                    <div className="font-num text-lg font-bold text-orange-600">
                      {ps.maxShotKmh !== null ? Math.round(ps.maxShotKmh) : "—"}
                    </div>
                    <div className="text-[10px] text-slate-500">Cầu max km/h</div>
                  </div>
                  <div>
                    <div className="font-num text-lg font-bold text-slate-900">
                      {ps.totalDistanceM !== null ? `${ps.totalDistanceM}m` : "—"}
                    </div>
                    <div className="text-[10px] text-slate-500">Quãng đường</div>
                  </div>
                  <div>
                    <div className="font-num text-lg font-bold text-slate-900">
                      {ps.maxSpeedMps !== null ? ps.maxSpeedMps : "—"}
                    </div>
                    <div className="text-[10px] text-slate-500">Chạy max m/s</div>
                  </div>
                </div>

                {/* Zone distribution */}
                {hasZones ? (
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-600 mb-1">
                      <span>Lưới: <b>{fPct}%</b></span>
                      <span>Giữa: <b>{mPct}%</b></span>
                      <span>Cuối: <b>{bPct}%</b></span>
                    </div>
                    <div className="h-2 rounded-full overflow-hidden flex bg-slate-100">
                      <div style={{ width: `${fPct}%` }} className="bg-red-600" />
                      <div style={{ width: `${mPct}%` }} className="bg-blue-500" />
                      <div style={{ width: `${bPct}%` }} className="bg-slate-400" />
                    </div>
                  </div>
                ) : null}

                {/* Attack vs Defense ratio */}
                <div>
                  <div className="flex justify-between text-[11px] text-slate-600 mb-1">
                    <span>Tấn công: <b>{attPct !== null ? `${attPct}%` : "Chưa đo được"}</b></span>
                    <span>Phòng thủ: <b>{defPct !== null ? `${defPct.toFixed(1)}%` : "Chưa đo được"}</b></span>
                  </div>
                  <div className="h-2 rounded-full overflow-hidden flex bg-slate-100">
                    {attPct !== null ? (
                      <>
                        <div style={{ width: `${attPct}%` }} className="bg-orange-500" />
                        <div style={{ width: `${100 - attPct}%` }} className="bg-teal-500" />
                      </>
                    ) : null}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </Card>

    </div>
  );
}
