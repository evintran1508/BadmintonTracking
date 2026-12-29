/**
 * Server-side AI worker configuration and authenticated HTTP adapter.
 * All remote worker URLs and credentials come strictly from server environment variables.
 */

export function loadWorkerConfig(env = process.env) {
  const isHostedWorker = Boolean(env.KAGGLE_KERNEL_RUN_TYPE || env.AI_WORKER_ROLE === "worker");
  const rawMode = String(env.AI_WORKER_MODE || "auto").trim().toLowerCase();
  const mode = rawMode === "remote" || rawMode === "local" ? rawMode : "auto";
  const url = String(env.AI_WORKER_URL || env.KAGGLE_REMOTE_URL || "")
    .trim()
    .replace(/\/+$/, "");
  const token = String(env.AI_WORKER_TOKEN || "").trim();
  const cfClientId = String(env.CF_ACCESS_CLIENT_ID || "").trim();
  const cfClientSecret = String(env.CF_ACCESS_CLIENT_SECRET || "").trim();

  const resolvedTarget =
    isHostedWorker || mode === "local" ? "local" : mode === "remote" || url ? "remote" : "local";

  return {
    mode,
    resolvedTarget,
    url,
    token,
    cfClientId,
    cfClientSecret,
    ready: resolvedTarget === "local" || Boolean(url),
  };
}

export function buildWorkerHeaders(cfg, extra = {}) {
  const headers = { ...extra };
  if (cfg.token) {
    headers["Authorization"] = `Bearer ${cfg.token}`;
  }
  if (cfg.cfClientId && cfg.cfClientSecret) {
    headers["CF-Access-Client-Id"] = cfg.cfClientId;
    headers["CF-Access-Client-Secret"] = cfg.cfClientSecret;
  }
  return headers;
}

export function verifyWorkerRequestAuth(req, env = process.env) {
  const expected = String(env.AI_WORKER_TOKEN || "").trim();
  if (!expected) return true;
  const auth = String(req.headers["authorization"] || "").trim();
  return auth === `Bearer ${expected}`;
}
