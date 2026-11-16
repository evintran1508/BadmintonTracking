import React from "react";
import type { ConfidenceTier } from "../lib/matchAnalytics";

export function Card({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`bg-white border border-slate-200 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] ${className}`}
    >
      {children}
    </div>
  );
}

export function ConfidenceBadge({ tier }: { tier: ConfidenceTier | string }) {
  const styles =
    tier === "Cao" || tier === "Khá" || tier === "Thủ công"
      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
      : tier === "Trung bình"
        ? "bg-amber-50 text-amber-700 border-amber-200"
        : tier === "Chưa đo được"
          ? "bg-slate-100 text-slate-600 border-slate-200"
          : "bg-orange-50 text-orange-700 border-orange-200";

  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 text-[11px] font-medium rounded-md border ${styles}`}
      title="Mức độ tin cậy đo lường từ video"
    >
      Tin cậy: {tier}
    </span>
  );
}

export function KpiCard({
  label,
  value,
  subtext,
  confidence,
  accent = "emerald",
  icon,
}: {
  label: string;
  value: string;
  subtext?: string;
  confidence?: ConfidenceTier | string;
  accent?: "emerald" | "orange" | "blue" | "slate";
  icon?: React.ReactNode;
}) {
  const accentBar =
    accent === "orange"
      ? "bg-orange-500"
      : accent === "blue"
        ? "bg-blue-600"
        : accent === "slate"
          ? "bg-slate-400"
          : "bg-emerald-500";

  return (
    <Card className="p-4 flex flex-col justify-between gap-2 relative overflow-hidden">
      <div className={`absolute top-0 left-0 right-0 h-1 ${accentBar}`} />
      <div className="flex items-center justify-between gap-2 pt-0.5">
        <span className="text-xs font-medium text-slate-500">{label}</span>
        {icon ? <span className="text-slate-400">{icon}</span> : null}
      </div>
      <div className="font-num text-3xl font-bold text-slate-900 leading-none tracking-tight">{value}</div>
      <div className="flex items-center justify-between gap-2 flex-wrap">
        {subtext ? <span className="text-xs text-slate-600">{subtext}</span> : <span />}
        {confidence ? <ConfidenceBadge tier={confidence} /> : null}
      </div>
    </Card>
  );
}

export function EmptyNotice({
  icon,
  title,
  description,
  action,
}: {
  icon?: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div
      role="status"
      className="bg-white border border-dashed border-slate-300 rounded-2xl p-8 text-center flex flex-col items-center justify-center gap-3"
    >
      {icon ? (
        <div className="w-12 h-12 rounded-full bg-emerald-50 text-emerald-600 flex items-center justify-center">
          {icon}
        </div>
      ) : null}
      <h3 className="text-base font-semibold text-slate-900">{title}</h3>
      <p className="text-sm text-slate-600 max-w-md">{description}</p>
      {action ? <div className="mt-1">{action}</div> : null}
    </div>
  );
}
