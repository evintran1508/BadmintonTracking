export const MAX_UPLOAD_MB = 300;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
export const MAX_VIDEO_DURATION_MIN = 15;
export const MAX_VIDEO_DURATION_SEC = MAX_VIDEO_DURATION_MIN * 60;
export const UPLOAD_SIZE_LIMIT_MESSAGE = `Video vượt giới hạn ${MAX_UPLOAD_MB} MB. Hãy chọn tệp nhỏ hơn.`;
export const DURATION_LIMIT_MESSAGE = `Video vượt giới hạn ${MAX_VIDEO_DURATION_MIN} phút. Hãy chọn video ngắn hơn.`;

export const ANCHOR_OUTSIDE_MESSAGE =
  "Mốc gán VĐV nằm ngoài đoạn phân tích. Hãy dò lại trong đoạn hoặc chọn đoạn dài hơn.";

export function isAnchorOutsideRange(anchor, startFrame, maxFrames) {
  return anchor != null && (
    !Number.isSafeInteger(anchor) || anchor < startFrame || (maxFrames > 0 && anchor - startFrame >= maxFrames)
  );
}

export function workflowErrorMessage(error, fallback) {
  const detail = error instanceof Error ? `${error.name}: ${error.message}` : String(error ?? "");
  if (/khung gán VĐV|mốc gán VĐV/i.test(detail)) return ANCHOR_OUTSIDE_MESSAGE;
  if (/ENOTFOUND|EAI_AGAIN|\b1016\b|tunnel không tồn tại|chưa kết nối|mất kết nối/i.test(detail)) {
    return "Hệ thống xử lý tạm thời gián đoạn. Hãy thử lại sau ít phút.";
  }
  if (/TimeoutError|AbortError|timed out|không phản hồi đúng hạn|quá thời gian|\b524\b/i.test(detail)) {
    return "Hệ thống phản hồi quá lâu. Hãy thử lại.";
  }
  if (/thiếu (?:file )?trọng số|thiếu weights\//i.test(detail)) return "Hệ thống đang bảo trì bộ phân tích. Hãy thử lại sau.";
  if (/chưa xác định được sân/i.test(detail)) return "Chưa thấy sân trong đoạn đã chọn. Chọn khung rõ đường kẻ hoặc chấm điểm sân.";
  if (/vượt (?:quá )?giới hạn 300 MB/i.test(detail)) return UPLOAD_SIZE_LIMIT_MESSAGE;
  if (/video dài.*vượt giới hạn|vượt (?:quá )?giới hạn.*\d+\s*phút|vượt (?:quá )?giới hạn thời lượng/i.test(detail)) {
    return DURATION_LIMIT_MESSAGE;
  }
  if (/MEDIA_ERR|không có (?:luồng hình ảnh|khung hình)|không đọc được.*video|video.*bị hỏng/i.test(detail)) {
    return "Không đọc được video. Hãy thử một tệp MP4 hoặc MOV khác.";
  }
  if (/video.*đã thay đổi|chưa có video/i.test(detail)) return "Phiên video đã thay đổi. Hãy tải lại video.";
  if (/đang (?:chuẩn bị|phân tích|được xử lý).*video khác/i.test(detail)) return "Đang xử lý một video khác. Hãy chờ hoặc hủy tác vụ đó.";
  return fallback;
}
