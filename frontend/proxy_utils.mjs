/** Translate low-level Node fetch / TLS / DNS errors into clean user-facing diagnostics. */
export function explainFetchError(err) {
  const code = String(err?.cause?.code || err?.code || "").trim();
  const msg = String(err?.message || err || "").trim();
  const combined = `${code} ${msg}`;

  if (
    /UNABLE_TO_VERIFY_LEAF_SIGNATURE|SELF_SIGNED_CERT_IN_CHAIN|DEPTH_ZERO_SELF_SIGNED_CERT|CERT_HAS_EXPIRED|ERR_TLS_CERT_ALTNAME_INVALID/i.test(
      combined
    )
  ) {
    return "Không thể xác thực kết nối bảo mật tới máy chủ xử lý. Vui lòng thử lại sau.";
  }

  if (/ENOTFOUND|EAI_AGAIN/i.test(combined)) {
    return "Máy chủ xử lý tạm thời không thể kết nối. Vui lòng thử lại sau ít phút.";
  }

  if (/ETIMEDOUT|UND_ERR_CONNECT_TIMEOUT|UND_ERR_HEADERS_TIMEOUT|TimeoutError|AbortError/i.test(combined)) {
    return "Máy chủ xử lý phản hồi quá lâu. Vui lòng thử lại.";
  }

  if (/ECONNREFUSED|ECONNRESET|UND_ERR_SOCKET/i.test(combined)) {
    return "Kết nối tới máy chủ xử lý bị gián đoạn. Vui lòng thử lại.";
  }

  return "Không thể kết nối tới máy chủ xử lý. Vui lòng thử lại sau.";
}
