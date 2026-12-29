import React, { useEffect, useMemo, useState } from "react";
import {
  ArrowRightLeft,
  Calendar,
  Clock,
  Download,
  FileDown,
  FolderOpen,
  LayoutGrid,
  List,
  Plus,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import {
  deleteSessionById,
  generateSessionPdf,
  listSessions,
  pollSessionVideoExport,
  startSessionVideoExport,
  type SessionItem,
} from "../lib/api";
import { Card, EmptyNotice } from "../components/ui";

export function HistoryPage({
  onOpenSession,
  onCompareSessions,
  onOpenReport,
  onGoUpload,
}: {
  onOpenSession: (sessionId: string) => void;
  onCompareSessions: (ids: string[]) => void;
  onOpenReport: (sessionId: string) => void;
  onGoUpload: () => void;
}) {
  const [sessions, setSessions] = useState<SessionItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [modeFilter, setModeFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<"newest" | "oldest" | "smash">("newest");
  const [viewMode, setViewMode] = useState<"grid" | "list">("grid");
  const [query, setQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [busyPdfId, setBusyPdfId] = useState<string | null>(null);
  const [busyVideoId, setBusyVideoId] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await listSessions({ mode: modeFilter, q: query.trim() || undefined });
      setSessions(items);
    } catch (err: any) {
      setError(err?.message || "Không tải được lịch sử buổi tập");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [modeFilter]);

  const sortedSessions = useMemo(() => {
    const arr = [...sessions];
    if (sortBy === "oldest") {
      arr.sort((a, b) => String(a.played_at || "").localeCompare(String(b.played_at || "")));
    } else if (sortBy === "smash") {
      arr.sort((a, b) => (Number(b.summary?.max_smash_kmh) || 0) - (Number(a.summary?.max_smash_kmh) || 0));
    } else {
      arr.sort((a, b) => String(b.played_at || "").localeCompare(String(a.played_at || "")));
    }
    return arr;
  }, [sessions, sortBy]);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 4 ? [...prev, id] : prev
    );
  };

  const handleDelete = async (s: SessionItem) => {
    if (s.is_mock) return;
    await deleteSessionById(s.session_id);
    setSelectedIds((prev) => prev.filter((x) => x !== s.session_id));
    await load();
  };

  const handleDownloadPdf = async (s: SessionItem) => {
    if (s.is_mock) {
      onOpenReport(s.session_id);
      return;
    }
    setBusyPdfId(s.session_id);
    try {
      const res = await generateSessionPdf(s.session_id);
      window.open(res.pdf_url, "_blank");
    } catch (err: any) {
      setError(err?.message || "Lỗi xuất PDF");
    } finally {
      setBusyPdfId(null);
    }
  };

  const handleDownloadVideo = async (s: SessionItem) => {
    setBusyVideoId(s.session_id);
    try {
      let st = await startSessionVideoExport(s.session_id);
      while (st.status === "EXPORTING") {
        await new Promise((r) => setTimeout(r, 1000));
        st = await pollSessionVideoExport(s.session_id);
      }
      if (st.status === "READY" && st.video_url) {
        const link = document.createElement("a");
        link.href = st.video_url;
        link.download = `${s.session_id}_smashlog.mp4`;
        document.body.appendChild(link);
        link.click();
        link.remove();
      } else {
        throw new Error(st.error || "Không xuất được video");
      }
    } catch (err: any) {
      setError(err?.message || "Lỗi xuất video");
    } finally {
      setBusyVideoId(null);
    }
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Header matching SmashLog Screen 4 */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2 text-[11px] font-bold">
            <span className="px-2 py-0.5 rounded bg-red-50 text-red-700 border border-red-200 uppercase tracking-wider">
              KHO DỮ LIỆU THI ĐẤU
            </span>
            <span className="text-slate-500 font-semibold">• {sortedSessions.length} Trận Phân Tích</span>
          </div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-900">Lịch sử các trận đấu đã phân tích</h1>
          <p className="text-xs sm:text-sm text-slate-600">
            Xem lại toàn bộ chỉ số, bản đồ sân và video đồng bộ của các trận đấu đã lưu trữ.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {selectedIds.length >= 2 ? (
            <button
              type="button"
              onClick={() => onCompareSessions(selectedIds)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-orange-500 hover:bg-orange-600 text-white rounded-xl shadow-xs"
            >
              <ArrowRightLeft className="w-3.5 h-3.5" /> So sánh ({selectedIds.length} buổi)
            </button>
          ) : null}
          <button
            type="button"
            onClick={onGoUpload}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold bg-red-600 hover:bg-red-700 text-white rounded-xl shadow-xs"
          >
            <Plus className="w-4 h-4" /> Tải lên trận mới
          </button>
        </div>
      </div>

      {/* Filter & View Bar */}
      <Card className="p-3 flex flex-wrap items-center gap-2.5">
        <form
          className="flex-1 min-w-[200px] flex items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            load();
          }}
        >
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm theo tên trận đấu, tên người chơi, ghi chú..."
              className="w-full pl-9 pr-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-xl focus:outline-none focus:border-red-500"
            />
          </div>
          <button
            type="submit"
            className="px-3 py-2 text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-xl border border-slate-200"
          >
            Tìm
          </button>
        </form>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Lọc thể thức"
            value={modeFilter}
            onChange={(e) => setModeFilter(e.target.value)}
            className="text-xs bg-white border border-slate-200 rounded-xl px-3 py-2 text-slate-700 font-medium"
          >
            <option value="all">Tất cả thể thức</option>
            <option value="doubles">Đánh đôi</option>
            <option value="singles">Đánh đơn</option>
          </select>

          <select
            aria-label="Sắp xếp"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as any)}
            className="text-xs bg-white border border-slate-200 rounded-xl px-3 py-2 text-slate-700 font-medium"
          >
            <option value="newest">Mới nhất trước</option>
            <option value="oldest">Cũ nhất trước</option>
            <option value="smash">Smash mạnh nhất</option>
          </select>

          <div className="inline-flex rounded-xl bg-slate-100 p-0.5 border border-slate-200">
            <button
              type="button"
              onClick={() => setViewMode("grid")}
              aria-label="Dạng lưới"
              className={`p-1.5 rounded-lg transition ${
                viewMode === "grid" ? "bg-white text-red-600 shadow-2xs" : "text-slate-500"
              }`}
            >
              <LayoutGrid className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setViewMode("list")}
              aria-label="Dạng danh sách"
              className={`p-1.5 rounded-lg transition ${
                viewMode === "list" ? "bg-white text-red-600 shadow-2xs" : "text-slate-500"
              }`}
            >
              <List className="w-4 h-4" />
            </button>
          </div>
        </div>
      </Card>

      {error ? (
        <div className="bg-red-50 border border-red-200 text-red-700 text-sm rounded-xl px-4 py-3">{error}</div>
      ) : null}

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[1, 2, 3].map((i) => (
            <div key={i} className="h-64 bg-white border border-slate-200 rounded-2xl animate-pulse" />
          ))}
        </div>
      ) : sortedSessions.length === 0 ? (
        <EmptyNotice
          icon={<FolderOpen className="w-6 h-6" />}
          title="Chưa có trận đấu nào được lưu"
          description="Khi bạn tải video lên và phân tích xong, trận đấu sẽ tự động được lưu vào đây."
          action={
            <button
              type="button"
              onClick={onGoUpload}
              className="px-4 py-2 text-xs font-semibold bg-red-600 hover:bg-red-700 text-white rounded-xl"
            >
              Tải lên trận đấu đầu tiên
            </button>
          }
        />
      ) : (
        <div
          className={
            viewMode === "grid"
              ? "grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4"
              : "flex flex-col gap-3"
          }
        >
          {sortedSessions.map((s) => {
            const sum = s.summary || {};
            const checked = selectedIds.includes(s.session_id);
            const thumbUrl = s.thumbnail_url || `/api/sessions/${encodeURIComponent(s.session_id)}/thumb.jpg`;
            const maxSmashText =
              sum.max_smash_kmh !== null && sum.max_smash_kmh !== undefined
                ? `${Math.round(sum.max_smash_kmh)} km/h`
                : "Chưa đo";

            return (
              <Card
                key={s.session_id}
                className={`overflow-hidden flex flex-col justify-between transition hover:shadow-md ${
                  checked ? "ring-2 ring-red-500 border-red-300" : ""
                } ${viewMode === "list" ? "sm:flex-row sm:items-stretch" : ""}`}
              >
                {/* 16:9 Thumbnail Banner */}
                <div
                  className={`relative bg-slate-900 overflow-hidden group shrink-0 ${
                    viewMode === "list" ? "w-full sm:w-64 aspect-video sm:aspect-auto" : "aspect-video w-full"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onOpenSession(s.session_id)}
                    className="w-full h-full block text-left"
                    title="Mở video & phân tích trận này"
                  >
                    <img
                      src={thumbUrl}
                      alt={s.title}
                      loading="lazy"
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                    />
                    <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/15 to-transparent pointer-events-none" />
                  </button>

                  {/* Top Left: Thể thức + trạng thái */}
                  <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5 pointer-events-none">
                    <span className="px-2 py-0.5 rounded-md bg-emerald-600 text-white text-[10px] font-bold uppercase tracking-wide shadow-xs">
                      ĐÃ PHÂN TÍCH
                    </span>
                    <span className="px-2 py-0.5 rounded-md bg-white/95 text-slate-900 text-[10px] font-semibold">
                      {s.mode === "doubles" ? "Đánh đôi" : "Đánh đơn"}
                    </span>
                  </div>

                  {/* Top Right: Select Checkbox + Delete */}
                  <div className="absolute top-2.5 right-2.5 flex items-center gap-1.5">
                    <label
                      className="inline-flex items-center justify-center w-7 h-7 rounded-lg bg-black/55 hover:bg-black/75 cursor-pointer backdrop-blur-xs"
                      title="Chọn để so sánh (2–4 trận)"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleSelect(s.session_id)}
                        className="accent-red-600 w-3.5 h-3.5 cursor-pointer"
                        aria-label={`Chọn buổi ${s.title} để so sánh`}
                      />
                    </label>
                    {!s.is_mock ? (
                      <button
                        type="button"
                        onClick={() => handleDelete(s)}
                        aria-label={`Xóa buổi ${s.title}`}
                        className="w-7 h-7 rounded-lg bg-black/55 hover:bg-red-600 text-white inline-flex items-center justify-center transition backdrop-blur-xs"
                        title="Xóa buổi này"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    ) : null}
                  </div>

                  {/* Bottom Metadata Overlay */}
                  <div className="absolute inset-x-2.5 bottom-2 flex items-center justify-between text-[11px] text-white/95 font-medium pointer-events-none">
                    <span className="inline-flex items-center gap-1">
                      <Calendar className="w-3 h-3" /> {String(s.played_at || "").slice(0, 10)}
                    </span>
                    <span className="inline-flex items-center gap-1 font-mono bg-black/45 px-1.5 py-0.5 rounded">
                      <Clock className="w-3 h-3" /> {sum.duration_sec || 0}s
                    </span>
                  </div>
                </div>

                {/* Card Body */}
                <div className="p-4 flex flex-col gap-3 flex-1 justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-slate-900 line-clamp-1">{s.title}</h3>
                    <div className="text-xs text-slate-500 mt-1 flex items-center justify-between gap-2">
                      <span>{sum.shots_count || 0} cú chạm cầu</span>
                      <span className="tabular-nums">{sum.total_distance_m || 0} m di chuyển</span>
                    </div>
                  </div>

                  {/* SmashLog 2-Column Highlight Stat Box */}
                  <div className="grid grid-cols-2 gap-2 bg-slate-50 rounded-xl p-2.5 border border-slate-100 text-center">
                    <div>
                      <div className="text-[10px] text-slate-500 font-medium">Smash cao nhất</div>
                      <div className="font-num text-lg font-bold text-red-600 leading-tight mt-0.5">
                        {sum.max_smash_kmh !== null && sum.max_smash_kmh !== undefined
                          ? `${Math.round(sum.max_smash_kmh)} km/h`
                          : "--"}
                      </div>
                    </div>
                    <div className="border-l border-slate-200">
                      <div className="text-[10px] text-slate-500 font-medium">Số pha cầu</div>
                      <div className="font-num text-lg font-bold text-slate-900 leading-tight mt-0.5">
                        {sum.rallies_count || 0} pha
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-2 pt-1 border-t border-slate-100 text-xs">
                    <div className="flex items-center gap-2.5">
                      <button
                        type="button"
                        disabled={busyVideoId === s.session_id}
                        onClick={() => handleDownloadVideo(s)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-900 disabled:opacity-60"
                      >
                        <Download className="w-3.5 h-3.5" /> {busyVideoId === s.session_id ? "Đang xuất..." : "Tải video"}
                      </button>
                      <button
                        type="button"
                        disabled={busyPdfId === s.session_id}
                        onClick={() => handleDownloadPdf(s)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-900"
                      >
                        <FileDown className="w-3.5 h-3.5" /> {busyPdfId === s.session_id ? "Đang tạo..." : "Xuất PDF"}
                      </button>
                    </div>

                    <button
                      type="button"
                      onClick={() => onOpenSession(s.session_id)}
                      className="inline-flex items-center gap-1 text-xs font-bold text-red-600 hover:text-red-700"
                    >
                      Xem chi tiết phân tích →
                    </button>
                  </div>
                </div>
              </Card>
            );
          })}

          {/* Screen 4 Dashed Empty Add Card */}
          <button
            type="button"
            onClick={onGoUpload}
            className="min-h-[260px] rounded-2xl border-2 border-dashed border-slate-300 bg-white/70 hover:bg-white hover:border-red-400 p-6 flex flex-col items-center justify-center gap-2.5 text-center transition group"
          >
            <div className="w-11 h-11 rounded-xl bg-slate-100 group-hover:bg-red-50 text-slate-600 group-hover:text-red-600 flex items-center justify-center transition">
              <Upload className="w-5 h-5" />
            </div>
            <div className="text-sm font-bold text-slate-900">Thêm trận đấu mới</div>
            <p className="text-xs text-slate-500 max-w-[220px]">
              Tải lên video MP4/MOV để trích xuất heatmap, tốc độ cầu và các pha rallies tự động.
            </p>
            <span className="mt-1 inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700 group-hover:border-red-300 group-hover:text-red-700">
              <Upload className="w-3.5 h-3.5" /> Chọn tệp từ máy
            </span>
          </button>
        </div>
      )}
    </div>
  );
}
