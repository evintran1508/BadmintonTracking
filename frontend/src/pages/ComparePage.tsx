import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRightLeft } from "lucide-react";
import { compareSessions, listSessions, type CompareResult, type SessionItem } from "../lib/api";
import { Card, EmptyNotice } from "../components/ui";

export function ComparePage({ initialIds = [] }: { initialIds?: string[] }) {
  const [allSessions, setAllSessions] = useState<SessionItem[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>(initialIds);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    listSessions()
      .then((items) => {
        setAllSessions(items);
        if (initialIds.length >= 2) {
          setSelectedIds(initialIds);
        } else if (items.length >= 2) {
          setSelectedIds(items.slice(0, 2).map((s) => s.session_id));
        }
      })
      .catch((e) => setError(e?.message || "Lỗi tải danh sách buổi"))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (selectedIds.length < 2) {
      setResult(null);
      return;
    }
    compareSessions(selectedIds)
      .then((res) => {
        setResult(res);
        setError(null);
      })
      .catch((e) => setError(e?.message || "Không so sánh được"));
  }, [selectedIds]);

  const toggleId = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 4 ? [...prev, id] : prev
    );
  };

  if (loading) {
    return <div className="h-48 bg-white border border-slate-200 rounded-xl animate-pulse" />;
  }

  if (allSessions.length < 2) {
    return (
      <EmptyNotice
        icon={<ArrowRightLeft className="w-6 h-6" />}
        title="Cần ít nhất 2 buổi tập để so sánh"
        description="Hiện hệ thống chưa đủ 2 buổi đã lưu. Hãy tải lên và phân tích thêm buổi tập để theo dõi sự tiến bộ."
      />
    );
  }

  const chartData =
    result?.sessions.map((s) => ({
      name: s.title.slice(0, 18),
      distance: s.total_distance_m,
      smashKmh: s.max_smash_kmh ?? 0,
      avgShots: s.avg_shots_per_rally,
      smashCount: s.smash_count,
    })) || [];

  return (
    <div className="flex flex-col gap-4">
      <div>
        <h1 className="text-xl font-bold text-slate-900">So sánh giữa các buổi tập</h1>
        <p className="text-sm text-slate-600">Chọn 2–4 buổi để đối chiếu quãng đường, tốc độ Smash và độ dài pha cầu.</p>
      </div>

      <Card className="p-3 flex flex-wrap gap-2">
        {allSessions.map((s) => {
          const active = selectedIds.includes(s.session_id);
          return (
            <button
              key={s.session_id}
              type="button"
              onClick={() => toggleId(s.session_id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition ${
                active
                  ? "bg-red-600 text-white border-red-600"
                  : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
              }`}
            >
              {s.title} ({String(s.played_at || "").slice(0, 10)})
            </button>
          );
        })}
      </Card>

      {error ? (
        <div className="bg-red-50 border border-red-200 text-red-700 text-sm rounded-xl px-4 py-3">{error}</div>
      ) : null}

      {result ? (
        <>
          <Card className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <th className="p-3 font-semibold">Buổi tập</th>
                  <th className="p-3 font-semibold">Tổng chạm cầu</th>
                  <th className="p-3 font-semibold">Tổng quãng đường</th>
                  <th className="p-3 font-semibold">Smash</th>
                  <th className="p-3 font-semibold">Smash cao nhất</th>
                  <th className="p-3 font-semibold">TB cú / pha</th>
                  <th className="p-3 font-semibold">Tỷ lệ tấn công</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {result.sessions.map((s) => (
                  <tr key={s.session_id} className="hover:bg-slate-50">
                    <td className="p-3 font-medium text-slate-900">
                      {s.title}
                      <div className="text-[11px] text-slate-500">{String(s.played_at || "").slice(0, 10)}</div>
                    </td>
                    <td className="p-3 font-num text-base font-bold">
                      {s.shots_count ?? 0} chạm
                    </td>
                    <td className="p-3 tabular-nums">
                      {s.total_distance_m !== null && s.total_distance_m !== undefined ? `${s.total_distance_m} m` : "—"}
                      {s.deltas?.total_distance_m != null ? (
                        <span
                          className={`ml-1.5 text-[11px] font-medium ${
                            s.deltas.total_distance_m >= 0 ? "text-red-600" : "text-orange-600"
                          }`}
                        >
                          ({s.deltas.total_distance_m >= 0 ? "+" : ""}
                          {s.deltas.total_distance_m}m)
                        </span>
                      ) : null}
                    </td>
                    <td className="p-3 tabular-nums">{s.smash_count}</td>
                    <td className="p-3 tabular-nums">
                      {s.max_smash_kmh !== null ? `${s.max_smash_kmh} km/h` : "Chưa đo được"}
                    </td>
                    <td className="p-3 tabular-nums">{s.avg_shots_per_rally}</td>
                    <td className="p-3 tabular-nums">
                      {s.attack_pct !== null ? `${s.attack_pct}%` : "Chưa đo được"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card className="p-4">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">So sánh Quãng đường (m) &amp; Số Smash</h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#64748B" }} />
                    <YAxis yAxisId="left" tick={{ fontSize: 11, fill: "#DC2626" }} />
                    <YAxis yAxisId="right" orientation="right" allowDecimals={false} tick={{ fontSize: 11, fill: "#F97316" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar yAxisId="left" dataKey="distance" name="Quãng đường (m)" fill="#DC2626" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                    <Bar yAxisId="right" dataKey="smashCount" name="Số lần Smash" fill="#F97316" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="p-4">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">Smash cao nhất (km/h) &amp; Độ dài pha (cú)</h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#64748B" }} />
                    <YAxis yAxisId="left" tick={{ fontSize: 11, fill: "#2563EB" }} />
                    <YAxis yAxisId="right" orientation="right" allowDecimals={false} tick={{ fontSize: 11, fill: "#EC4899" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar yAxisId="left" dataKey="smashKmh" name="Smash max (km/h)" fill="#2563EB" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                    <Bar yAxisId="right" dataKey="avgShots" name="TB cú / pha" fill="#EC4899" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>
        </>
      ) : null}
    </div>
  );
}
