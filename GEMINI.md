# GEMINI.md

Tài liệu tham chiếu kiến trúc, luồng dữ liệu, lệnh vận hành và quy tắc phát triển cho hệ thống BadmintonTracking (SmashLog).

## 1. Tổng quan hệ thống

BadmintonTracking (giao diện web mang tên SmashLog) là hệ thống phân tích video trận cầu lông quay từ một camera cố định phía sau sân. Hệ thống xử lý video đầu vào bằng AI để dựng dữ liệu chuẩn JSON theo `schema/match.schema.json`, phát lại trận đấu kèm lớp phủ Broadcast HUD đồng bộ từng khung hình, quản lý lịch sử và so sánh nhiều buổi tập, đồng thời xuất báo cáo PDF A4.

Hệ thống hỗ trợ hai chế độ thực thi tác vụ AI nặng:
- Chạy cục bộ trên máy cá nhân (CPU hoặc GPU).
- Chạy từ xa trên Kaggle GPU (Tesla T4) thông qua `kaggle_badminton_studio.ipynb` và Cloudflare Tunnel, trong khi máy cá nhân chạy Node.js proxy và lưu trữ lịch sử cục bộ tại `out/storage/`.

## 2. Kiến trúc thư mục và các mô-đun chính

### `ai_core/` — Đường ống thị giác máy tính và phân tích trận đấu
- `ai_core/pipeline.py`: Điều phối toàn bộ pipeline từ video thô và điểm hiệu chuẩn sân để xuất JSON hợp lệ theo `MatchDocument`. Hỗ trợ `player_stride` tự động theo FPS, `start_frame`, `max_frames`, báo cáo tiến độ qua `STATUS:...` / `PROGRESS:...`, và nén JSON không thụt lề khi `total_frames > 500`.
- `ai_core/video_norm.py`: Chuẩn hóa video sang chuẩn H.264 YUV420p + âm thanh AAC (`+faststart`) bằng FFmpeg (`normalize_video_h264`, `ensure_browser_compatible_video`), xử lý các codec không tương thích trình duyệt/OpenCV như AV1, HEVC, VP9, MPEG4.
- `ai_core/court.py`: Tính ma trận Homography (`calibrate_court` dùng `cv2.findHomography` + RANSAC), tự động dò 6 điểm vạch sân bằng Morphological Top-Hat + `HoughLinesP` kèm quét đa khung hình bỏ qua đoạn intro và phân cụm đồng thuận (`auto_detect_court_points`), và điều chỉnh biên sân đơn/đôi (`adapt_calib_points_for_singles`).
- `ai_core/players.py`: Bắt buộc dùng `YOLO11n-Pose` (`weights/yolo11n-pose.pt`) hoặc `YOLO11s-Pose` (`weights/yolo11s-pose.pt` trên GPU Kaggle). Hỗ trợ suy luận theo lô (`detect_players_yolo_batch`), lọc khung cận cảnh và khán giả ngoài biên sân (`is_closeup_cut_frame`, `filter_court_player_detections`), tự nhận diện thể thức đánh đơn/đôi (`detect_match_mode_from_frames`), trích xuất đặc trưng màu áo HSV và ghép ID toàn cục bằng thuật toán Hungarian (`assign_and_stitch_tracks`).
- `ai_core/shuttle.py`: Bắt buộc dùng `TrackNetV3` (`weights/tracknetv3.pt`, `strict=True`, `seq_len=8`, `bg_mode='concat'`, kích thước `512x288`) chạy theo luồng bộ nhớ cố định với cửa sổ trượt gối đầu bước `6` và làm sạch quỹ đạo (`clean_shuttle_trajectory`) kèm nội suy Hermite bậc ba.
- `ai_core/shots.py`: Phát hiện điểm chạm vợt dựa trên vị trí cầu với cổ tay và tầm với trên đầu (`_check_racket_contact`), phân loại 7 nhãn cú đánh (`Serve`, `Smash`, `Clear`, `Drop`, `Drive`, `Lift`, `Net`), ước lượng tốc độ cầu `speed_kmh` (trả `null` khi không đủ tin cậy) và tách pha cầu (`rallies`).
- `ai_core/metrics.py`: Khử nhiễu tọa độ chân (lọc outlier, median filter, Savitzky-Golay), tính quãng đường tích lũy (`dist_cum_m`), vận tốc (`speed_mps`), năng lượng (`energy`), calo ước tính (`kcal_cum`) và tỷ lệ phân bổ 3 vùng sân (`front`, `mid`, `back`) theo `config/metrics.yaml`.
- `ai_core/export_hud_video.py`: Tiện ích xuất video có lớp HUD.

### `schema/` — Nguồn sự thật về dữ liệu
- `schema/models.py`: Định nghĩa Pydantic (`MatchDocument`, `VideoMeta`, `CourtMeta`, `PlayerInfo`, `Rally`, `Shot`, `ShuttleFrame`, `PlayerFrame`, `FrameRecord`, `PlayerSummary`) với `schema_version = "2.0"` và kiểm tra bất biến đơn điệu (`dist_cum_m` không giảm, `energy` không tăng, `kcal_cum` không giảm, `len(frames) == video.total_frames`).
- `schema/match.schema.json`: JSON Schema xuất từ `models.py`.
- `schema/validate.py`: Kiểm tra tệp JSON đầu ra và sinh `frontend/src/types/match.ts` qua `python -m schema.validate --export`.

### `backend/` — API FastAPI, lưu trữ SQLite và xuất PDF
- `backend/app.py`: Ứng dụng FastAPI cung cấp các endpoint:
  - Quản lý job xử lý: `POST /api/jobs` (giới hạn `300 MB` và `120s` trên API này), `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/cancel`, `POST /api/jobs/{job_id}/retry`, `GET /api/jobs/{job_id}/match`, `GET /api/jobs/{job_id}/video`, `DELETE /api/jobs/{job_id}`.
  - Quản lý buổi tập: `GET/POST /api/sessions`, `GET /api/sessions/compare`, `GET/PATCH/DELETE /api/sessions/{session_id}`, `GET /api/sessions/{session_id}/match`, `GET /api/sessions/{session_id}/video`, `GET /api/sessions/{session_id}/thumb.jpg`, `POST /api/sessions/{session_id}/report/pdf`, `GET /api/sessions/{session_id}/report.pdf`.
- `backend/sessions.py`: Lớp `SessionStore` lưu metadata vào `out/storage/jobs.sqlite`, quản lý video, `match.json` gốc của AI, `edits_json` (tách riêng dữ liệu người dùng sửa tay để giữ nguyên bản gốc AI) và ảnh thu nhỏ `thumb.jpg` (`480x270`).
- `backend/analytics.py`: Tính toán thống kê Nhóm A (số rally, Smash, tốc độ cầu, ước lượng Winner/Unforced Error) và Nhóm B (quãng đường, tốc độ chạy, phân bố cú đánh, tỷ lệ công/thủ).
- `backend/pdf_export.py`: Gọi Playwright (`frontend/scripts/render_pdf.mjs`) in route `?report=1&session=<id>&print=1` thành PDF khổ A4.

### `frontend/` — Web App React và Node.js Studio Server
- `frontend/server.mjs`: HTTP server phục vụ bản build `frontend/dist/` (cổng mặc định `3000`, Docker map `3001:3000`), xử lý upload chia mảnh `8 MB` (`/api/upload-chunk`, `/api/upload-complete`, `/api/upload-status`), upload trực tiếp (`/api/upload-video`), dò tự động (`/api/auto-setup`), chạy/hủy phân tích (`/api/process`, `/api/process-status`, `/api/cancel-process`), proxy điều hướng sang Kaggle GPU (`/api/kaggle-status`, `/api/kaggle-config`), quản lý phiên `/api/sessions...`, và phát video hỗ trợ HTTP `Range`.
- `frontend/proxy_utils.mjs`: Phân tích lỗi chứng chỉ TLS, DNS và mạng khi kết nối từ máy cục bộ tới Cloudflare Tunnel trên Kaggle.
- `frontend/src/`: Ứng dụng React 19 + TypeScript + Vite + Tailwind CSS + Recharts + Lucide React (xem `docs/ADR-0001-react-web-app.md`):
  - `App.tsx`: Điều hướng 4 màn hình chính (`WorkspacePage`, `HistoryPage`, `ComparePage`, `ReportPage`).
  - `pages/WorkspacePage.tsx`: Quy trình 3 bước gồm Tải lên, Thiết lập sân & VĐV, và Kết quả phân tích.
  - `components/VideoHudStage.tsx` & `lib/hudRenderer.ts`: Trình phát video đồng bộ HUD bằng `requestVideoFrameCallback` (lệch `<= 1` frame), vẽ vòng dưới chân, thẻ tên `A1/A2/B1/B2`, tâm ngắm cầu vàng, hiệu ứng chữ `SMASH!`, Sân 2D mini và bảng di chuyển.
  - `components/SetupPanel.tsx`, `components/CourtHeatmapCanvas.tsx`, `components/GroupACharts.tsx`, `components/GroupBCharts.tsx`.
  - `types/match.ts`: Kiểu TypeScript tự sinh từ schema (không sửa tay).

### `config/`, `scripts/`, `eval/`, `fixtures/`, `tests/`
- `config/metrics.yaml`: Tham số kích thước sân, ranh giới vùng sân, công thức năng lượng/calo, thông số HUD và ngưỡng tốc độ xử lý CPU (`8.0x`) / GPU (`2.0x`).
- `scripts/setup_env.py` & `scripts/download_weights.py`: Cài thư viện, tải portable `ffmpeg`/`ffprobe` vào `tools/ffmpeg/`, tải và kiểm tra SHA-256 cho `weights/yolo11n-pose.pt` và `weights/tracknetv3.pt`.
- `scripts/pack_kaggle.py` & `scripts/generate_kaggle_notebook.py`: Tạo gói `badminton_ai_kaggle.zip` và notebook `kaggle_badminton_studio.ipynb`.
- `eval/run.py`: Chạy đánh giá tách biệt 2 bảng `synthetic` (hồi quy đơn vị) và `real` (cổng nghiệm thu chính thức).
- `fixtures/`: Chứa `mock_match.json`, `mock_video.webm`, các clip/nhãn giả `synthetic_*`, video mẫu `reference/reference_match.mp4` kèm 12 ảnh tham chiếu và `reference_hud.json`.
- `tests/` & `frontend/tests/`: Bộ test Python (`unittest`), Node.js (`node --test`) và Playwright UI (`390x844`, `1440x900`).

## 3. Quy ước tọa độ, đơn vị và hợp đồng dữ liệu

- Đơn vị bắt buộc ở tên trường: `_px` (pixel ảnh), `_m` (mét trên mặt sân), `_kmh` (km/h), `_mps` (m/s).
- Hệ tọa độ mặt sân 2D (đơn vị mét):
  - Gốc `(0, 0)` nằm ở góc sân phía xa bên trái so với camera.
  - Trục `X` tăng từ trái sang phải: chiều rộng `6.1m` (đánh đôi) hoặc `5.18m` (đánh đơn).
  - Trục `Y` tăng từ phía xa về phía camera: chiều dài `13.4m`, lưới nằm tại `Y = 6.7m`.
  - Chia vùng theo khoảng cách tới lưới: `front` (`0–1.98m`), `mid` (`1.98–4.72m`), `back` (`4.72–6.70m`).
- Đội và màu người chơi mặc định: Đội `A` (`A1`, `A2`) ở sân gần hoặc theo cấu hình gán, Đội `B` (`B1`, `B2`); bảng màu phân biệt mặc định trên 2D Map gồm `#2563EB`, `#F59E0B`, `#EC4899`, `#8B5CF6`.

## 4. Các lệnh thường dùng

- Cài đặt môi trường và `ffmpeg`:
  - Linux/macOS: `make setup`
  - Windows: `.\make.bat setup`
- Tải trọng số model (`weights/`, không commit):
  - Linux/macOS: `make weights`
  - Windows: `.\make.bat weights`
- Kiểm tra biên dịch và test Python:
  - `make lint` / `.\make.bat lint`
  - `make test` / `.\make.bat test`
- Chạy pipeline AI trực tiếp bằng CLI:
  - `python -m ai_core.pipeline --video <mp4> --calib <json> --out <json> [--player-stride 0] [--max-frames 900] [--start-frame 0]`
- Chạy đánh giá nghiệm thu:
  - `python -m eval.run --split dev`
- Đồng bộ schema sang JSON Schema và TypeScript:
  - `python -m schema.validate --export`
- Kiểm tra, build và test Frontend:
  - `cd frontend && npm run typecheck && npm run build && npm test`
- Chạy web ở chế độ Mock:
  - `cd frontend && MOCK=1 npm run dev`
- Khởi động cả Backend (8000) và Frontend (3000) trên Windows:
  - `start.bat` (chạy `node --use-system-ca frontend/server.mjs`)
- Chạy qua Docker Compose (cổng `3001:3000`, `8000:8000`):
  - `docker compose up --build`
- Đóng gói lại gói Kaggle sau khi sửa code:
  - `python scripts/pack_kaggle.py && python scripts/generate_kaggle_notebook.py`

## 5. Quy tắc phát triển bắt buộc

1. **Schema là nguồn sự thật**: Mọi thay đổi ở `schema/models.py` phải đi kèm `python -m schema.validate --export` để cập nhật `schema/match.schema.json`, `frontend/src/types/match.ts` và dữ liệu mock/fixtures.
2. **Không có đường lui âm thầm**: Cấm thay thế YOLO/TrackNet bằng bộ lọc màu trong `ai_core/`, cấm nhân hệ số hoặc kẹp giá trị tốc độ/quãng đường. Thiếu trọng số phải báo lỗi và thoát với mã lỗi khác `0` (`exit code 2`); không đo được thì trả `null`.
3. **Tách bạch dữ liệu thật và dữ liệu giả**: Clip giả phải đặt tên `synthetic_*` và chỉ dùng cho test đơn vị. Không tự sinh clip, nhãn hoặc số liệu để qua cổng nghiệm thu. Không sửa `fixtures/clips/real_test_*` hay nhãn test; chỉ chỉnh ngưỡng trên `real_dev_*`.
4. **Kiểm chứng UI và build React**: Sau khi sửa mã nguồn trong `frontend/src/`, phải chạy `npm run typecheck && npm run build` để cập nhật `frontend/dist/` cho `server.mjs`, kèm kiểm thử Playwright ở viewport `390x844`.
5. **Cập nhật trạng thái minh bạch**: Sau mỗi task, ghi lại thay đổi, lệnh kiểm chứng và phân loại rõ `(clip thật)` hoặc `(clip giả)` vào `docs/STATUS.md`. Nếu thiếu clip thật, nhãn tay hoặc trọng số cần thiết, phải dừng và hỏi người dùng.

## 6. Trạng thái hiện tại của dự án

- Web app React + Backend đa buổi + Xuất PDF A4 + Kaggle GPU proxy + Pipeline AI (`v6.11` và các bản vá đồng bộ gán VĐV, upload chia mảnh, phép đo độ tin cậy) đã hoàn thiện và vượt qua các bộ unit test, Node test, build và Playwright UI trên dữ liệu giả lập và kiểm tra kỹ thuật trên clip tham chiếu.
- Cổng nghiệm thu chính thức `real` trong `python -m eval.run --split dev` hiện đang ở trạng thái `BLOCKED` do đang chờ người dùng cung cấp 5 clip thật không có HUD (`real_dev_01..03`, `real_test_01..02`), clip `real_walk_test` và nhãn tay tương ứng (Task R0.5).
