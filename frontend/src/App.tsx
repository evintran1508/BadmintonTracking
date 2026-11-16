import React, { useEffect, useState } from "react";
import { Activity, ArrowRightLeft, History, Sparkles } from "lucide-react";
import { ComparePage } from "./pages/ComparePage";
import { HistoryPage } from "./pages/HistoryPage";
import { ReportPage } from "./pages/ReportPage";
import { WorkspacePage } from "./pages/WorkspacePage";

type AppRoute = "workspace" | "history" | "compare" | "report";

function parseInitialLocation(): {
  route: AppRoute;
  sessionId: string | null;
  tab: string | null;
  compareIds: string[];
} {
  const sp = new URLSearchParams(window.location.search);
  const isReport = sp.get("report") === "1" || window.location.pathname.startsWith("/report");
  const sessionId = sp.get("session");
  const tab = sp.get("tab");
  const view = sp.get("view");
  const ids = (sp.get("ids") || "")
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);

  if (isReport) return { route: "report", sessionId, tab, compareIds: ids };
  if (view === "history" || window.location.pathname === "/history") {
    return { route: "history", sessionId, tab, compareIds: ids };
  }
  if (view === "compare" || window.location.pathname === "/compare") {
    return { route: "compare", sessionId, tab, compareIds: ids };
  }
  return { route: "workspace", sessionId, tab, compareIds: ids };
}

export function App() {
  const init = parseInitialLocation();
  const [route, setRoute] = useState<AppRoute>(init.route);
  const [sessionId, setSessionId] = useState<string | null>(init.sessionId);
  const [tab, setTab] = useState<string | null>(init.tab);
  const [compareIds, setCompareIds] = useState<string[]>(init.compareIds);

  useEffect(() => {
    const onPop = () => {
      const next = parseInitialLocation();
      setRoute(next.route);
      setSessionId(next.sessionId);
      setTab(next.tab);
      setCompareIds(next.compareIds);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  if (route === "report") {
    return (
      <div className="min-h-screen bg-slate-50 px-3 sm:px-6 py-4">
        <ReportPage
          sessionId={sessionId}
          onBack={() => {
            setRoute("workspace");
            window.history.pushState({}, "", sessionId ? `/?session=${encodeURIComponent(sessionId)}` : "/");
          }}
        />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#F7FAFC] text-slate-900 flex flex-col">
      {/* Bright Top Navigation Bar */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40">
        <div className="max-w-6xl mx-auto px-3 sm:px-6 h-14 flex items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => {
              setRoute("workspace");
              setTab(null);
              window.history.pushState({}, "", "/");
            }}
            className="flex items-center gap-2 text-left"
          >
            <div className="w-8 h-8 rounded-xl bg-emerald-600 text-white flex items-center justify-center shadow-2xs">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900 leading-tight">CourtVision</div>
              <div className="text-[11px] text-slate-500 hidden sm:block">Phân tích cầu lông từ video</div>
            </div>
          </button>

          <nav aria-label="Điều hướng chính" className="flex items-center gap-1 sm:gap-1.5">
            <button
              id="nav-workspace"
              type="button"
              onClick={() => {
                setRoute("workspace");
                window.history.pushState({}, "", "/");
              }}
              className={`inline-flex items-center gap-1 px-2 sm:px-3 py-1.5 text-[11px] sm:text-xs font-semibold rounded-lg whitespace-nowrap transition ${
                route === "workspace"
                  ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <Activity className="w-3.5 h-3.5 shrink-0" /> Phân tích
            </button>
            <button
              id="nav-history"
              type="button"
              onClick={() => {
                setRoute("history");
                window.history.pushState({}, "", "/?view=history");
              }}
              className={`inline-flex items-center gap-1 px-2 sm:px-3 py-1.5 text-[11px] sm:text-xs font-semibold rounded-lg whitespace-nowrap transition ${
                route === "history"
                  ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <History className="w-3.5 h-3.5 shrink-0" /> Lịch sử
            </button>
            <button
              id="nav-compare"
              type="button"
              onClick={() => {
                setRoute("compare");
                window.history.pushState({}, "", "/?view=compare");
              }}
              className={`inline-flex items-center gap-1 px-2 sm:px-3 py-1.5 text-[11px] sm:text-xs font-semibold rounded-lg whitespace-nowrap transition ${
                route === "compare"
                  ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <ArrowRightLeft className="w-3.5 h-3.5 shrink-0" /> So sánh
            </button>
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-3 sm:px-6 py-4">
        {route === "workspace" ? (
          <WorkspacePage
            sessionId={sessionId}
            initialTab={tab}
            onOpenReport={(sid) => {
              setSessionId(sid);
              setRoute("report");
              window.history.pushState({}, "", `/?report=1&session=${encodeURIComponent(sid)}`);
            }}
            onSessionSaved={(sid) => setSessionId(sid)}
          />
        ) : route === "history" ? (
          <HistoryPage
            onOpenSession={(sid) => {
              setSessionId(sid);
              setTab("summary");
              setRoute("workspace");
              window.history.pushState({}, "", `/?session=${encodeURIComponent(sid)}&tab=summary`);
            }}
            onCompareSessions={(ids) => {
              setCompareIds(ids);
              setRoute("compare");
              window.history.pushState({}, "", `/?view=compare&ids=${encodeURIComponent(ids.join(","))}`);
            }}
            onOpenReport={(sid) => {
              setSessionId(sid);
              setRoute("report");
              window.history.pushState({}, "", `/?report=1&session=${encodeURIComponent(sid)}`);
            }}
            onGoUpload={() => {
              setSessionId(null);
              setTab("setup");
              setRoute("workspace");
              window.history.pushState({}, "", "/?tab=setup");
            }}
          />
        ) : (
          <ComparePage initialIds={compareIds} />
        )}
      </main>
    </div>
  );
}
export default App;
