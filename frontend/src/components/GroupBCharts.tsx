import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, Play, Trash2 } from "lucide-react";
import type { MatchDocument } from "../types/match";
import {
  buildPlayerColorMap,
  inferShotType,
  SHOT_TYPE_META,
  type MatchAnalyticsResult,
} from "../lib/matchAnalytics";
import { CourtHeatmapCanvas } from "./CourtHeatmapCanvas";
import { Card, ConfidenceBadge } from "./ui";

export function GroupBCharts({
  matchData,
  analytics,
  onJumpToShot,
  onJumpToFrame,
  onDeleteData,
  compactReport = false,
}: {
  matchData: MatchDocument;
  analytics: MatchAnalyticsResult;
  onJumpToShot?: (shotIdx: number) => void;
  onJumpToFrame?: (frame: number) => void;
  onDeleteData?: () => void;
  compactReport?: boolean;
}) {
  const fps = matchData.video?.fps || 30;
  const startFrame = matchData.video?.start_frame || 0;
  const [shotFilter, setShotFilter] = useState<string>("all");
  const playerColorMap = useMemo(() => buildPlayerColorMap(matchData.players || []), [matchData.players]);
  const playerMap = Object.fromEntries(
    matchData.players.map((p) => [p.id, { ...p, color: playerColorMap[p.id] || p.color }])
  );
  const filteredShots = useMemo(
    () =>
      (matchData.shots || [])
        .map((s, idx) => ({ shot: s, stKey: inferShotType(s, idx) }))
        .filter((item) => shotFilter === "all" || item.stKey === shotFilter),
    [matchData.shots, shotFilter]
  );

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* 2D Court Heatmap (positions + landing points) */}
        <Card className="p-4 lg:col-span-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Bản đồ sân 2D & Điểm rơi</h3>
              <p className="text-xs text-slate-500">Chuyển đổi giữa mật độ đứng sân và điểm rơi cầu</p>
            </div>
            <ConfidenceBadge tier={analytics.confidence.court} />
          </div>
          <CourtHeatmapCanvas
            matchData={matchData}
            compact={compactReport}
            onJumpToFrame={onJumpToFrame}
          />
        </Card>

        {/* Running Speed Timeline & Shot Type Distribution */}
        <div className="lg:col-span-7 flex flex-col gap-4">
          <Card className="p-4 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Tốc độ di chuyển theo thời gian (km/h)</h3>
                <p className="text-xs text-slate-500">
                  Tổng quãng đường: {analytics.totalDistanceM} m · Tốc độ tối đa: {analytics.maxPlayerSpeedMps} m/s
                </p>
              </div>
              <ConfidenceBadge tier={analytics.confidence.movement} />
            </div>
            <div className="h-48 w-full">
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

          <Card className="p-4 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Phân bố loại cú đánh (Nhóm B)</h3>
                <p className="text-xs text-slate-500">
                  Tỷ lệ tấn công chung:{" "}
                  {analytics.attackDefense.attackPct !== null
                    ? `${analytics.attackDefense.attackPct}%`
                    : "Chưa đo được"}
                </p>
              </div>
              <ConfidenceBadge tier={analytics.confidence.shotTypes} />
            </div>
            <div className="h-48 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.shotDistribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="type" tick={{ fontSize: 11, fill: "#64748B" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#64748B" }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="A" name="Đội A" stackId="team" fill="#2563EB" radius={[0, 0, 0, 0]} isAnimationActive={false} />
                  <Bar dataKey="B" name="Đội B" stackId="team" fill="#EC4899" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      </div>

      {/* Player Scouting Cards & Awards */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2">
            <Award className="w-4 h-4 text-emerald-600" />
            <h3 className="text-sm font-semibold text-slate-900">Hồ sơ từng vận động viên & Tỷ lệ Công / Thủ</h3>
          </div>
          {onDeleteData && !compactReport ? (
            <button
              id="btn-delete-data"
              type="button"
              onClick={onDeleteData}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-red-600 bg-red-50 border border-red-200 rounded-lg hover:bg-red-100"
              title="Xóa dữ liệu trận hiện tại"
            >
              <Trash2 className="w-3.5 h-3.5" /> Xóa dữ liệu
            </button>
          ) : null}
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
                {analytics.awards.runningMachine?.name} ({analytics.awards.runningMachine?.totalDistanceM}m)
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
                {analytics.awards.netKing?.name} ({Math.round(analytics.awards.netKing?.zonesPct.front || 0)}%)
              </div>
            </div>
          </div>
        ) : null}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {analytics.players.map((ps) => {
            const fPct = Math.round(ps.zonesPct.front || 0);
            const mPct = Math.round(ps.zonesPct.mid || 0);
            const bPct = Math.max(0, 100 - fPct - mPct);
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
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-md bg-emerald-50 text-emerald-700 border border-emerald-200">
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
                    <div className="font-num text-lg font-bold text-slate-900">{ps.totalDistanceM}m</div>
                    <div className="text-[10px] text-slate-500">Quãng đường</div>
                  </div>
                  <div>
                    <div className="font-num text-lg font-bold text-slate-900">{ps.maxSpeedMps}</div>
                    <div className="text-[10px] text-slate-500">Chạy max m/s</div>
                  </div>
                </div>

                {/* Zone distribution */}
                <div>
                  <div className="flex justify-between text-[11px] text-slate-600 mb-1">
                    <span>Lưới: <b>{fPct}%</b></span>
                    <span>Giữa: <b>{mPct}%</b></span>
                    <span>Cuối: <b>{bPct}%</b></span>
                  </div>
                  <div className="h-2 rounded-full overflow-hidden flex bg-slate-100">
                    <div style={{ width: `${fPct}%` }} className="bg-emerald-500" />
                    <div style={{ width: `${mPct}%` }} className="bg-blue-500" />
                    <div style={{ width: `${bPct}%` }} className="bg-slate-400" />
                  </div>
                </div>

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

      {/* Shot Log */}
      {!compactReport ? (
        <Card className="p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Nhật ký chạm cầu ({filteredShots.length}/{matchData.shots.length})
              </h3>
              <span className="text-xs text-slate-500">Nhấp vào cú đánh để nhảy tới đúng khoảnh khắc trên video</span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {[
                ["all", "Tất cả"],
                ["Smash", "Smash"],
                ["Net", "Net Shot"],
                ["Drop", "Drop Shot"],
                ["Drive", "Drive"],
                ["Clear", "Clear"],
                ["Serve", "Serve"],
              ].map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setShotFilter(key)}
                  className={`px-2 py-1 text-[11px] font-medium rounded-lg border transition ${
                    shotFilter === key
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
          <div id="shots-list" className="max-h-60 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 gap-2">
            {filteredShots.length === 0 ? (
              <div className="col-span-full py-6 text-center text-xs text-slate-500">
                Không có cú đánh nào thuộc nhóm đã chọn.
              </div>
            ) : (
              filteredShots.map(({ shot: s, stKey }) => {
                const pInfo = playerMap[s.player_id] || { name: s.player_id, team: "A", color: "#2563EB" };
                const pColor = playerColorMap[s.player_id] || pInfo.color || "#2563EB";
                const meta = SHOT_TYPE_META[stKey] || { label: stKey, shortLabel: stKey.toUpperCase(), color: "#64748B" };
                return (
                  <button
                    key={s.idx}
                    type="button"
                    data-shot-idx={String(s.idx)}
                    onClick={() => onJumpToShot?.(s.idx)}
                    className="flex items-center justify-between gap-2 px-3 py-2 text-left text-xs bg-slate-50 hover:bg-emerald-50 border border-slate-200 hover:border-emerald-300 rounded-lg transition"
                  >
                    <span className="flex items-center gap-2 min-w-0">
                      <Play className="w-3 h-3 text-emerald-600 shrink-0" />
                      <span className="font-semibold text-slate-900">#{s.idx}</span>
                      <span className="text-slate-500 tabular-nums">{((startFrame + s.frame) / fps).toFixed(1)}s</span>
                      <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: pColor }} />
                      <span className="font-medium text-slate-800 truncate">{pInfo.name}</span>
                      <span
                        className="px-1.5 py-0.5 text-[10px] font-semibold rounded border"
                        style={{
                          color: meta.color,
                          borderColor: `${meta.color}44`,
                          backgroundColor: `${meta.color}14`,
                        }}
                      >
                        {meta.shortLabel}
                      </span>
                    </span>
                    <span className="font-num text-sm font-bold text-slate-900 shrink-0">
                      {s.speed_kmh !== null ? `${Math.round(s.speed_kmh)} km/h` : "Chưa đo"}
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </Card>
      ) : null}
    </div>
  );
}
