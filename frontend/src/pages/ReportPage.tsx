import React, { useEffect, useMemo, useState } from "react";
import logoShuttleWhite from "../assets/logo-shuttlecock-white.png";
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
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold bg-red-600 hover:bg-red-700 text-white rounded-lg"
          >
            <FileDown className="w-4 h-4" /> {exporting ? "Đang tạo PDF..." : "Tải file PDF (A4)"}
          </button>
        </div>
      </div>

      {/* Page 1: Cover & 4 Core KPIs */}
      <Card className="p-6 print-avoid-break bg-gradient-to-br from-red-50 via-white to-rose-50">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold rounded-md bg-red-100 text-red-800 border border-red-200 mb-2">
              <span className="w-4 h-4 rounded bg-red-600 inline-flex items-center justify-center p-0.5">
                <img src={logoShuttleWhite} alt="" className="w-full h-full object-contain" />
              </span>
              SmashLog · Báo cáo trận đấu cầu lông
            </span>
            <h1 className="text-2xl font-bold text-slate-900">
              {sessionMeta?.title || "Báo cáo phân tích trận đấu"}
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              Ngày: {String(sessionMeta?.played_at || new Date().toISOString()).slice(0, 10)} · Thể thức:{" "}
              {matchDoc.court.mode === "doubles" ? "Đánh đôi (2 vs 2)" : "Đánh đơn (1 vs 1)"} · Thời lượng:{" "}
              {matchDoc.video.duration_sec}s
            </p>
            {sessionMeta?.notes ? <p className="text-xs text-slate-600 mt-2">Ghi chú: {sessionMeta.notes}</p> : null}
          </div>
          <div className="bg-white border border-slate-200 rounded-xl px-5 py-3 text-center">
            <div className="text-[11px] font-medium text-slate-500">TỔNG CHẠM CẦU</div>
            <div className="font-num text-4xl font-bold text-slate-900">
              {analytics.shotsCount}
            </div>
            <div className="text-[11px] text-slate-500">{analytics.ralliesCount} pha cầu</div>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 print-avoid-break">
        <KpiCard
          label="Số lần Smash"
          value={String(analytics.smashCount)}
          subtext={
            analytics.maxSmashKmh !== null ? `Nhanh nhất: ${analytics.maxSmashKmh} km/h` : "Chưa ghi nhận tốc độ"
          }
          accent="orange"
        />
        <KpiCard
          label="Tổng quãng đường"
          value={analytics.totalDistanceM !== null ? `${analytics.totalDistanceM} m` : "—"}
          subtext={
            analytics.maxPlayerSpeedMps !== null
              ? `Tốc độ chạy max: ${analytics.maxPlayerSpeedMps} m/s`
              : "Tự động (không căn sân)"
          }
          accent="red"
        />
        <KpiCard
          label="Pha cầu dài nhất"
          value={analytics.longestRally ? `${analytics.longestRally.shotCount} cú` : "--"}
          subtext={`TB ${analytics.avgShotsPerRally} cú / pha`}
          accent="blue"
        />
        <KpiCard
          label="Tổng số pha cầu"
          value={`${analytics.ralliesCount} pha`}
          subtext={`Thời lượng: ${matchDoc.video.duration_sec}s`}
          accent="slate"
        />
      </div>

      {/* Page 2: Match & Shot Stats */}
      <div className="print-page-break flex flex-col gap-3">
        <h2 className="text-base font-bold text-slate-900 border-b border-slate-200 pb-1">
          Thống kê trận đấu &amp; Tốc độ cầu
        </h2>
        <GroupACharts matchData={matchDoc} analytics={analytics} editable={false} />
      </div>

      {/* Page 3: Movement & Scouting */}
      <div className="print-page-break flex flex-col gap-3">
        <h2 className="text-base font-bold text-slate-900 border-b border-slate-200 pb-1">
          Di chuyển, Điểm rơi &amp; Lối chơi từng VĐV
        </h2>
        <GroupBCharts matchData={matchDoc} analytics={analytics} compactReport={true} />
      </div>
    </div>
  );
}
