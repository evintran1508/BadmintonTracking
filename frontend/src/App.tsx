import React, { useEffect, useState } from "react";
import { ArrowRightLeft, FolderClock, Plus } from "lucide-react";
import logoShuttleWhite from "./assets/logo-shuttlecock-white.png";
import { ShuttlecockIcon } from "./components/BadmintonIcons";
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
  const [workspaceStep, setWorkspaceStep] = useState<"upload" | "setup" | "summary">(
    init.tab === "summary" ? "summary" : init.tab === "setup" ? "setup" : "upload"
  );
  const [newMatchNonce, setNewMatchNonce] = useState(0);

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

  const handleStartNewMatch = () => {
    setSessionId(null);
    setTab(null);
    setRoute("workspace");
    setWorkspaceStep("upload");
    setNewMatchNonce((n) => n + 1);
    window.history.pushState({}, "", "/");
  };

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
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex flex-col">
      {/* SmashLog Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40">
        <div className="max-w-7xl mx-auto px-3 sm:px-6 min-h-14 py-2 md:py-0 flex flex-wrap md:flex-nowrap items-center justify-between gap-y-1.5 gap-x-2 sm:gap-x-4">
          <a
            href="/"
            onClick={(e) => {
              e.preventDefault();
              handleStartNewMatch();
            }}
            className="order-1 flex items-center gap-2 text-left shrink-0"
          >
            <div className="w-8 h-8 rounded-lg bg-red-600 text-white flex items-center justify-center shadow-xs p-1">
              <img src={logoShuttleWhite} alt="SmashLog logo" className="w-full h-full object-contain" />
            </div>
            <div>
              <div className="text-sm font-extrabold tracking-tight text-slate-900 leading-none">SmashLog</div>
              <div className="text-[10px] font-medium text-slate-500 hidden sm:block mt-0.5">
                Phân tích cầu lông
              </div>
            </div>
          </a>

          <nav
            aria-label="Điều hướng chính"
            className="order-3 md:order-2 w-full md:w-auto border-t md:border-t-0 border-slate-100 pt-1.5 md:pt-0 flex items-center justify-between md:justify-center gap-1 sm:gap-1.5"
          >
            <button
              id="nav-workspace"
              type="button"
              onClick={() => {
                setRoute("workspace");
                const targetTab = workspaceStep === "summary" ? "summary" : workspaceStep === "setup" ? "setup" : null;
                setTab(targetTab);
                const nextUrl = sessionId
                  ? `/?session=${encodeURIComponent(sessionId)}${targetTab ? `&tab=${targetTab}` : ""}`
                  : targetTab
                    ? `/?tab=${targetTab}`
                    : "/";
                window.history.pushState({}, "", nextUrl);
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 text-xs font-semibold rounded-lg whitespace-nowrap transition ${
                route === "workspace"
                  ? "bg-red-50 text-red-700"
                  : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
              }`}
            >
              <ShuttlecockIcon className="w-3.5 h-3.5 shrink-0" />
              <span>Phân tích</span>
            </button>
            <button
              id="nav-history"
              type="button"
              onClick={() => {
                setRoute("history");
                window.history.pushState({}, "", "/?view=history");
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 text-xs font-semibold rounded-lg whitespace-nowrap transition ${
                route === "history"
                  ? "bg-red-50 text-red-700"
                  : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
              }`}
            >
              <FolderClock className="w-3.5 h-3.5 shrink-0" />
              <span>Lịch sử</span>
            </button>
            <button
              id="nav-compare"
              type="button"
              onClick={() => {
                setRoute("compare");
                window.history.pushState({}, "", "/?view=compare");
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 text-xs font-semibold rounded-lg whitespace-nowrap transition ${
                route === "compare"
                  ? "bg-red-50 text-red-700"
                  : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
              }`}
            >
              <ArrowRightLeft className="w-3.5 h-3.5 shrink-0" /> So sánh
            </button>
          </nav>

          <div className="order-2 md:order-3 flex items-center gap-2 shrink-0">
            <button
              id="btn-new-match"
              type="button"
              onClick={handleStartNewMatch}
              className="inline-flex items-center gap-1 px-2.5 sm:px-3 py-1.5 text-[11px] sm:text-xs font-semibold bg-red-600 hover:bg-red-700 text-white rounded-lg shadow-2xs whitespace-nowrap"
            >
              <Plus className="w-3.5 h-3.5" /> Trận mới
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-3 sm:px-6 py-5">
        {route === "workspace" ? (
          <WorkspacePage
            sessionId={sessionId}
            initialTab={tab}
            newMatchNonce={newMatchNonce}
            onStepChange={setWorkspaceStep}
            onOpenHistory={() => {
              setRoute("history");
              window.history.pushState({}, "", "/?view=history");
            }}
            onOpenSession={(sid) => {
              setSessionId(sid);
              setTab("summary");
              setRoute("workspace");
              window.history.pushState({}, "", `/?session=${encodeURIComponent(sid)}&tab=summary`);
            }}
            onOpenReport={(sid) => {
              setSessionId(sid);
              setRoute("report");
              window.history.pushState({}, "", `/?report=1&session=${encodeURIComponent(sid)}`);
            }}
            onSessionSaved={(sid) => {
              setSessionId(sid);
              setTab("summary");
              window.history.replaceState({}, "", `/?session=${encodeURIComponent(sid)}&tab=summary`);
            }}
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
            onGoUpload={handleStartNewMatch}
          />
        ) : (
          <ComparePage initialIds={compareIds} />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-auto">
        <div className="max-w-7xl mx-auto px-3 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
          <div className="flex items-center gap-2 font-semibold text-slate-700">
            <span className="w-5 h-5 rounded bg-red-600 text-white inline-flex items-center justify-center p-0.5">
              <img src={logoShuttleWhite} alt="" className="w-full h-full object-contain" />
            </span>
            SmashLog
          </div>
          <div>Nền tảng phân tích kỹ thuật &amp; di chuyển cầu lông từ video</div>
        </div>
      </footer>
    </div>
  );
}
export default App;
