import { useMemo, useState } from "react";
import { Play } from "lucide-react";
import { buildPlayerColorMap, reportedShotType, SHOT_TYPE_META } from "../lib/matchAnalytics";
import type { MatchDocument } from "../types/match";
import { Card } from "./ui";

export function ShotJournal({ match, onSeek }: {
  match: MatchDocument;
  onSeek: (shotIdx: number) => void;
}) {
  const [filter, setFilter] = useState("all");
  const [selected, setSelected] = useState<number | null>(null);
  const fps = match.video.fps || 30;
  const startFrame = match.video.start_frame || 0;
  const playerColors = useMemo(() => buildPlayerColorMap(match.players), [match.players]);
  const playerNames = useMemo(() => new Map(match.players.map((p) => [p.id, p.name])), [match.players]);
  const shots = useMemo(() => match.shots.filter((shot) => filter === "all" || reportedShotType(shot) === filter), [match.shots, filter]);

  return (
    <aside aria-labelledby="shot-journal-title" className="min-w-0">
      <Card className="flex flex-col gap-3 p-4">
        <div className="flex items-center justify-between gap-2">
          <h2 id="shot-journal-title" className="text-sm font-bold text-slate-900">Nhật ký chạm cầu</h2>
          <span className="text-xs tabular-nums text-slate-600">{shots.length}/{match.shots.length} cú</span>
        </div>
        <select aria-label="Lọc loại cú đánh" value={filter} onChange={(e) => setFilter(e.target.value)}
          className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-800">
          <option value="all">Tất cả cú đánh</option>
          {Object.entries(SHOT_TYPE_META).map(([type, meta]) => <option key={type} value={type}>{meta.label}</option>)}
        </select>
        {shots.length ? (
          <ol id="shots-list" className="m-0 max-h-[320px] list-none space-y-1.5 overflow-y-auto p-0 lg:max-h-[405px]">
            {shots.map((shot) => {
              const tenths = Math.round((startFrame + shot.frame) * 10 / fps);
              const time = `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
              const type = SHOT_TYPE_META[reportedShotType(shot)].shortLabel;
              return (
                <li key={shot.idx}>
                  <button type="button" data-shot-idx={shot.idx} aria-pressed={selected === shot.idx}
                    onClick={() => { setSelected(shot.idx); onSeek(shot.idx); }}
                    className="flex w-full items-center gap-2.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-left text-xs hover:border-red-200 hover:bg-red-50 aria-pressed:border-red-300 aria-pressed:bg-red-50">
                    <Play aria-hidden="true" className="h-3 w-3 shrink-0 text-red-600" />
                    <span className="font-semibold tabular-nums text-slate-800">{time}</span>
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center gap-1.5 font-semibold text-slate-900">
                        <span aria-hidden="true" className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: playerColors[shot.player_id] || "#64748B" }} />
                        <span className="truncate">{playerNames.get(shot.player_id) ?? "VĐV"}</span>
                      </span>
                      <span className="mt-0.5 block text-[10px] font-semibold text-slate-600">{type}</span>
                    </span>
                    <span className="shrink-0 tabular-nums text-slate-700">
                      {shot.speed_kmh == null ? "Chưa đo" : `${Math.round(shot.speed_kmh)} km/h`}
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
        ) : <p className="py-2 text-xs text-slate-600">{filter === "all" ? "Chưa ghi nhận cú chạm cầu." : "Không có cú đánh thuộc loại đã chọn."}</p>}
      </Card>
    </aside>
  );
}
