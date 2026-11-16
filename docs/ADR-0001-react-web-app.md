# ADR-0001: Nâng cấp Web App sang React + Vite + TypeScript và Lưu trữ Đa buổi

- **Trạng thái**: Đã phê duyệt (theo kế hoạch nâng cấp v6)
- **Ngày**: 2026-11-16

## Bối cảnh
Hệ thống hiện tại có:
- `ai_core/`: YOLO11n-Pose + TrackNetV3 + Homography sân + Phân tích cú đánh & chỉ số di chuyển, xuất JSON theo `schema/match.schema.json`.
- `backend/`: FastAPI + SQLite chỉ quản lý từng job rời rạc (`jobs`), chưa có lịch sử buổi tập/trận đấu, so sánh giữa các buổi, sửa tay kết quả rally, hay xuất PDF.
- `frontend/`: `server.mjs` + JS thuần (`public/app.js`, `public/index.html`) theo giao diện tối đơn trang, chưa hỗ trợ điều hướng nhiều màn hình (Upload/Phân tích, Lịch sử, So sánh, Báo cáo in PDF) hay biểu đồ tương tác cho Nhóm A & Nhóm B.

## Quyết định
1. **Frontend**: Nâng cấp sang **React 19 + TypeScript + Vite + Tailwind CSS + Recharts + Lucide React** trong `frontend/src/`.
   - Bản build (`frontend/dist/`) được phục vụ trực tiếp qua `frontend/server.mjs` (giữ nguyên lệnh `cd frontend && MOCK=1 npm run dev`, `start.bat`, Docker và Kaggle notebook).
   - Giữ nguyên logic vẽ Broadcast HUD trên Canvas (`requestVideoFrameCallback` đồng bộ ≤ 1 frame) và các hook kiểm thử Playwright `390x844`.
   - Giao diện chuyển sang tông **tươi sáng, thân thiện** (`#F7FAFC`, `#FFFFFF`, `#10B981`, `#F97316`, `#2563EB`, `#EC4899`).
2. **Backend & Lưu trữ**: Mở rộng `backend/` (`sessions.py`, `analytics.py`, `app.py`) trên SQLite (sẵn sàng nâng cấp PostgreSQL + Redis/RQ khi mở rộng người dùng).
   - Tách dữ liệu gốc AI (`match.json`) và dữ liệu sửa tay của người dùng (`session_edits`: tên buổi, ghi chú, tên VĐV, người thắng rally, winner/unforced error, tỷ số) để không phá vỡ tính toàn vẹn của đầu ra AI.
3. **Xuất báo cáo PDF**: Render route in chuyên dụng (`?report=1&session=<id>&print=1`) thành PDF A4 thông qua Playwright (Chromium/Chrome/Edge cục bộ), dùng chung biểu đồ và bảng số liệu với web.
4. **Nguồn sự thật & Nghiệm thu**:
   - Tiếp tục dùng `schema/match.schema.json` làm nguồn sự thật; sinh `frontend/src/types/match.ts` qua `python -m schema.validate --export`.
   - Giữ nguyên quy tắc 8–11 của `AGENTS.md`: mọi chỉ số không đo được trả `null` (hiển thị `"Chưa đo được"` + nhãn độ tin cậy); cổng nghiệm thu AI chỉ tính trên clip thật (R0.5).

## Hệ quả
- Cấu trúc `frontend/` gọn hơn theo module component/page/lib TypeScript.
- Cần chạy `npm run build` trong `frontend/` sau khi sửa code React để `server.mjs` phục vụ bản mới nhất (hoặc chạy Vite dev server song song).
