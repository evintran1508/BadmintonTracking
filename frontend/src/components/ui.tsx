import React from "react";


export function Card({
  id,
  children,
  className = "",
}: {
  id?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      id={id}
      className={`bg-white border border-slate-200 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] ${className}`}
    >
      {children}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  subtext,
  accent = "red",
  icon,
}: {
  label: string;
  value: string;
  subtext?: string;
  accent?: "emerald" | "red" | "orange" | "blue" | "slate";
  icon?: React.ReactNode;
}) {
  const accentBar =
    accent === "orange"
      ? "bg-orange-500"
      : accent === "blue"
        ? "bg-blue-600"
        : accent === "slate"
          ? "bg-slate-400"
          : "bg-red-600";

  return (
    <Card className="p-4 flex flex-col justify-between gap-2 relative overflow-hidden">
      <div className={`absolute top-0 left-0 right-0 h-1 ${accentBar}`} />
      <div className="flex items-center justify-between gap-2 pt-0.5">
        <span className="text-xs font-medium text-slate-500">{label}</span>
        {icon ? <span className="text-slate-400">{icon}</span> : null}
      </div>
      <div className="font-num text-3xl font-bold text-slate-900 leading-none tracking-tight">{value}</div>
      {subtext ? <span className="text-xs text-slate-600">{subtext}</span> : null}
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
        <div className="w-12 h-12 rounded-full bg-red-50 text-red-600 flex items-center justify-center">
          {icon}
        </div>
      ) : null}
      <h3 className="text-base font-semibold text-slate-900">{title}</h3>
      <p className="text-sm text-slate-600 max-w-md">{description}</p>
      {action ? <div className="mt-1">{action}</div> : null}
    </div>
  );
}
