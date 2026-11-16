import React, { useEffect, useMemo, useState } from "react";
import { ArrowLeft, FileDown, Printer } from "lucide-react";
import type { MatchDocument } from "../types/match";
import {
  fetchActiveMatch,
  fetchSession,
  fetchSessionMatch,
  generateSessionPdf,
  type SessionItem,
} from "../lib/api";
import { computeMatchAnalytics } from "../lib/matchAnalytics";
import { GroupACharts } from "../components/GroupACharts";
import { GroupBCharts } from "../components/GroupBCharts";
import { Card, KpiCard } from "../components/ui";

export function ReportPage({
  sessionId,
  onBack,
}: {
  sessionId: string | null;
  onBack: () => void;
}) {
  const [matchDoc, setMatchDoc] = useState<MatchDocument | null>(null);
  const [sessionMeta, setSessionMeta] = useState<SessionItem | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        if (sessionId) {
          const [meta, doc] = await Promise.all([
            fetchSession(sessionId).catch(() => null),
            fetchSessionMatch(sessionId),
          ]);
          if (!active) return;
          setSessionMeta(meta);
          setMatchDoc(doc);
        } else {
          const doc = await fetchActiveMatch();
          if (!active) return;
          if ((doc as any).empty) {
            setError("Chưa có dữ liệu trận đấu để xuất báo cáo");
          } else {
            setMatchDoc(doc);
          }
        }
      } catch (err: any) {
        if (active) setError(err?.message || "Không tải được báo cáo");
      }
    })();
    return () => {
      active = false;
    };
  }, [sessionId]);

  const analytics = useMemo(
    () => (matchDoc ? computeMatchAnalytics(matchDoc, sessionMeta?.edits) : null),
    [matchDoc, sessionMeta]
  );

  const handleServerPdf = async () => {
    if (!sessionId || sessionMeta?.is_mock) {
      window.print();
      return;
    }
    setExporting(true);
    try {
      const res = await generateSessionPdf(sessionId);
      window.open(res.pdf_url, "_blank");
    } catch {
      window.print();
    } finally {
      setExporting(false);
    }
  };

  if (error) {
    return (
      <div className="max-w-3xl mx-auto p-6 bg-white border border-slate-200 rounded-xl">
        <p className="text-sm text-red-600 mb-3">{error}</p>
        <button type="button" onClick={onBack} className="px-3 py-1.5 text-xs bg-slate-100 rounded-lg">
          Quay lại
        </button>
      </div>
    );
  }

  if (!matchDoc || !analytics) {
    return <div className="max-w-4xl mx-auto p-8 text-sm text-slate-600">Đang chuẩn bị báo cáo A4...</div>;
  }

  return (
    <div data-report-ready="true" className="max-w-5xl mx-auto flex flex-col gap-6 pb-12">
      {/* Toolbar (hidden in PDF print) */}
      <div className="no-print flex flex-wrap items-center justify-between gap-3 bg-white border border-slate-200 rounded-xl p-3 shadow-2xs">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg"
        >
          <ArrowLeft className="w-4 h-4" /> Quay lại
        </button>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg"
          >
            <Printer className="w-4 h-4" /> In trực tiếp
          </button>
          <button
            type="button"
            disabled={exporting}
            onClick={handleServerPdf}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg"
          >
            <FileDown className="w-4 h-4" /> {exporting ? "Đang tạo PDF..." : "Tải file PDF (A4)"}
          </button>
        </div>
      </div>

      {/* Page 1: Cover & 4 Core KPIs */}
      <Card className="p-6 print-avoid-break bg-gradient-to-br from-emerald-50 via-white to-sky-50">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center px-2.5 py-0.5 text-xs font-semibold rounded-md bg-emerald-100 text-emerald-800 border border-emerald-200 mb-2">
              CourtVision · Báo cáo phân tích cầu lông
            </span>
            <h1 className="text-2xl font-bold text-slate-900">
              {sessionMeta?.title || `Báo cáo trận ${matchDoc.match_id}`}
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              Ngày: {String(sessionMeta?.played_at || new Date().toISOString()).slice(0, 10)} · Chế độ:{" "}
              {matchDoc.court.mode === "doubles" ? "Đánh đôi (6.1m × 13.4m)" : "Đánh đơn (5.18m × 13.4m)"} · Thời lượng:{" "}
              {matchDoc.video.duration_sec}s ({matchDoc.video.fps} fps)
            </p>
            {sessionMeta?.notes ? <p className="text-xs text-slate-600 mt-2">Ghi chú: {sessionMeta.notes}</p> : null}
          </div>
          <div className="bg-white border border-slate-200 rounded-xl px-5 py-3 text-center">
            <div className="text-[11px] font-medium text-slate-500">TỶ SỐ TRẬN</div>
            <div className="font-num text-4xl font-bold text-slate-900">
              {analytics.score.teamA} — {analytics.score.teamB}
            </div>
            <div className="text-[11px] text-slate-500">Đội A vs Đội B</div>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 print-avoid-break">
        <KpiCard
          label="Số lần Smash"
          value={String(analytics.smashCount)}
          subtext={
            analytics.maxSmashKmh !== null ? `Nhanh nhất: ${analytics.maxSmashKmh} km/h` : "Tốc độ: Chưa đo được"
          }
          confidence={analytics.confidence.shuttleSpeed}
          accent="orange"
        />
        <KpiCard
          label="Tổng quãng đường"
          value={`${analytics.totalDistanceM} m`}
          subtext={`Tốc độ chạy max: ${analytics.maxPlayerSpeedMps} m/s`}
          confidence={analytics.confidence.movement}
          accent="emerald"
        />
        <KpiCard
          label="Pha cầu dài nhất"
          value={analytics.longestRally ? `${analytics.longestRally.shotCount} cú` : "—"}
          subtext={`TB ${analytics.avgShotsPerRally} cú / pha`}
          confidence={analytics.confidence.shotTypes}
          accent="blue"
        />
        <KpiCard
          label="Chuỗi điểm dài nhất"
          value={`A: ${analytics.streaks.maxStreakA} · B: ${analytics.streaks.maxStreakB}`}
          subtext={`${analytics.ralliesCount} pha cầu`}
          confidence={analytics.confidence.winnerError}
          accent="slate"
        />
      </div>

      {/* Page 2: Nhóm A */}
      <div className="print-page-break flex flex-col gap-3">
        <h2 className="text-base font-bold text-slate-900 border-b border-slate-200 pb-1">
          Phần 1 (Nhóm A) — Thống kê trận đấu &amp; Diễn biến điểm
        </h2>
        <GroupACharts analytics={analytics} editable={false} />
      </div>

      {/* Page 3: Nhóm B */}
      <div className="print-page-break flex flex-col gap-3">
        <h2 className="text-base font-bold text-slate-900 border-b border-slate-200 pb-1">
          Phần 2 (Nhóm B) — Theo dõi di chuyển, Điểm rơi &amp; Lối chơi
        </h2>
        <GroupBCharts matchData={matchDoc} analytics={analytics} compactReport={true} />
      </div>

      {/* Page 4: Confidence & Measurement Notes */}
      <Card className="p-4 print-avoid-break text-xs text-slate-600 flex flex-col gap-1.5">
        <h3 className="text-sm font-semibold text-slate-900">Phụ lục phương pháp đo &amp; độ tin cậy</h3>
        <p>
          • <b>Khung sân:</b> Độ lệch góc sân đo được{" "}
          <b>{matchDoc.court.reproj_error_m.toFixed(3)} m</b> (độ tin cậy: {analytics.confidence.court}).
        </p>
        <p>
          • <b>Tốc độ cầu:</b> Tính từ khoảng cách chuyển động trên mặt phẳng sân chia cho thời gian ngay sau va chạm;
          trả về &quot;Chưa đo được&quot; (null) nếu mất dấu cầu hoặc không đủ khung hình, không nhân hệ số hay làm đẹp.
        </p>
        <p>
          • <b>Winner &amp; Lỗi tự đánh hỏng:</b> Tự động ước lượng từ điểm rơi cú cuối nếu chưa có chỉnh sửa thủ công (
          {analytics.confidence.winnerError}).
        </p>
      </Card>
    </div>
  );
}
