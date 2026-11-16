import React, { useEffect, useState } from "react";
import { ArrowRightLeft, FileDown, FolderOpen, Search, Trash2, Upload } from "lucide-react";
import { deleteSessionById, generateSessionPdf, listSessions, type SessionItem } from "../lib/api";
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
  const [query, setQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [busyPdfId, setBusyPdfId] = useState<string | null>(null);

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

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Lịch sử trận đấu &amp; buổi tập</h1>
          <p className="text-sm text-slate-600">
            Lưu trữ kết quả phân tích theo từng buổi, mở lại để xem hoặc chọn 2–4 buổi để so sánh tiến bộ.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {selectedIds.length >= 2 ? (
            <button
              type="button"
              onClick={() => onCompareSessions(selectedIds)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-orange-500 hover:bg-orange-600 text-white rounded-xl shadow-xs"
            >
              <ArrowRightLeft className="w-4 h-4" /> So sánh ({selectedIds.length} buổi)
            </button>
          ) : null}
          <button
            type="button"
            onClick={onGoUpload}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl"
          >
            <Upload className="w-4 h-4" /> Tải video mới
          </button>
        </div>
      </div>

      {/* Filters */}
      <Card className="p-3 flex flex-wrap items-center gap-3">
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
              placeholder="Tìm theo tên buổi tập hoặc ghi chú..."
              className="w-full pl-9 pr-3 py-1.5 text-sm bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:border-emerald-500"
            />
          </div>
          <button
            type="submit"
            className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg border border-slate-200"
          >
            Tìm
          </button>
        </form>

        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 border border-slate-200 text-xs">
          {[
            ["all", "Tất cả"],
            ["doubles", "Đánh đôi"],
            ["singles", "Đánh đơn"],
          ].map(([val, label]) => (
            <button
              key={val}
              type="button"
              onClick={() => setModeFilter(val)}
              className={`px-3 py-1 rounded-md font-medium ${
                modeFilter === val ? "bg-white text-slate-900 shadow-2xs" : "text-slate-600"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </Card>

      {error ? (
        <div className="bg-red-50 border border-red-200 text-red-700 text-sm rounded-xl px-4 py-3">{error}</div>
      ) : null}

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {[1, 2].map((i) => (
            <div key={i} className="h-36 bg-white border border-slate-200 rounded-xl animate-pulse" />
          ))}
        </div>
      ) : sessions.length === 0 ? (
        <EmptyNotice
          icon={<FolderOpen className="w-6 h-6" />}
          title="Chưa có buổi tập nào được lưu"
          description="Khi bạn tải video lên và phân tích xong, buổi tập sẽ tự động được lưu vào đây."
          action={
            <button
              type="button"
              onClick={onGoUpload}
              className="px-4 py-2 text-xs font-semibold bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl"
            >
              Tải lên video đầu tiên
            </button>
          }
        />
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {sessions.map((s) => {
            const sum = s.summary || {};
            const sc = sum.score || { teamA: 0, teamB: 0 };
            const checked = selectedIds.includes(s.session_id);
            return (
              <Card
                key={s.session_id}
                className={`p-4 flex flex-col gap-3 transition ${
                  checked ? "ring-2 ring-emerald-500 border-emerald-300" : ""
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <label className="flex items-start gap-2.5 cursor-pointer min-w-0">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSelect(s.session_id)}
                      className="mt-1 accent-emerald-600 w-4 h-4"
                      aria-label={`Chọn buổi ${s.title} để so sánh`}
                    />
                    <div className="min-w-0">
                      <div className="text-sm font-semibold text-slate-900 truncate">{s.title}</div>
                      <div className="text-xs text-slate-500">
                        {String(s.played_at || "").slice(0, 10)} · {s.mode === "doubles" ? "Đánh đôi" : "Đánh đơn"} ·{" "}
                        {sum.duration_sec || 0}s
                      </div>
                    </div>
                  </label>

                  <div className="font-num text-xl font-bold text-slate-900 bg-slate-100 border border-slate-200 px-2.5 py-0.5 rounded-lg shrink-0">
                    {sc.teamA} - {sc.teamB}
                  </div>
                </div>

                <div className="grid grid-cols-4 gap-2 text-center bg-slate-50 rounded-lg p-2 border border-slate-100 text-xs">
                  <div>
                    <div className="font-num text-base font-bold text-slate-900">{sum.rallies_count || 0}</div>
                    <div className="text-[10px] text-slate-500">Pha cầu</div>
                  </div>
                  <div>
                    <div className="font-num text-base font-bold text-slate-900">{sum.smash_count || 0}</div>
                    <div className="text-[10px] text-slate-500">Smash</div>
                  </div>
                  <div>
                    <div className="font-num text-base font-bold text-orange-600">
                      {sum.max_smash_kmh !== null && sum.max_smash_kmh !== undefined
                        ? `${Math.round(sum.max_smash_kmh)}`
                        : "—"}
                    </div>
                    <div className="text-[10px] text-slate-500">Smash km/h</div>
                  </div>
                  <div>
                    <div className="font-num text-base font-bold text-slate-900">{sum.total_distance_m || 0}m</div>
                    <div className="text-[10px] text-slate-500">Tổng đường</div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenSession(s.session_id)}
                      className="px-3 py-1.5 text-xs font-semibold bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg"
                    >
                      Mở phân tích
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenReport(s.session_id)}
                      className="px-2.5 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg border border-slate-200"
                    >
                      Xem báo cáo
                    </button>
                    <button
                      type="button"
                      disabled={busyPdfId === s.session_id}
                      onClick={() => handleDownloadPdf(s)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium bg-white hover:bg-slate-50 text-slate-700 rounded-lg border border-slate-200"
                    >
                      <FileDown className="w-3.5 h-3.5" />
                      {busyPdfId === s.session_id ? "Đang tạo..." : "PDF"}
                    </button>
                  </div>

                  {!s.is_mock ? (
                    <button
                      type="button"
                      onClick={() => handleDelete(s)}
                      aria-label={`Xóa buổi ${s.title}`}
                      className="p-1.5 text-slate-400 hover:text-red-600 rounded-lg hover:bg-red-50"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  ) : null}
                </div>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
