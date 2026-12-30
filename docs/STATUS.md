# Trạng thái dự án (STATUS) — Kế hoạch v3

> Quy tắc nghiệm thu v3: Mọi con số đều phải gắn nhãn **`(clip thật)`** hoặc **`(clip giả)`**. Chỉ số trên **`(clip giả)`** chỉ dùng cho test hồi quy đơn vị, **KHÔNG tính là đạt cổng nghiệm thu**.

## Milestone R0: Dọn dẹp và đầu vào thật (HOÀN TẤT 4.5/5 TASK — DỪNG TẠI R0.5 CHỜ 5 CLIP THẬT)

- [x] **Task R0.1**: Đổi tên toàn bộ clip/nhãn giả sang `synthetic_*` (`synthetic_dev_01..03.mp4`, `synthetic_test_01..02.mp4`, `synthetic_walk_test.mp4`); sửa [`eval/run.py`](file:///d:/BadmintonTracking/eval/run.py) in tách biệt hai bảng `synthetic` (hồi quy đơn vị, không tính cổng) và `real` (cổng nghiệm thu chính thức, trả mã lỗi `1` khi thiếu `real_dev_*`).
  - **Kiểm chứng**: `python -m unittest tests/test_r0_1_synthetic_and_eval.py -v` (`OK`); `python -m eval.run --split dev` in đủ 2 bảng (`synthetic` & `real`), bảng `real` báo `BLOCKED` `(clip thật: chưa có dữ liệu)`.
- [x] **Task R0.2**: Xóa `ai_core/onnx_export.py` và `out/shuttle_head.onnx`; chuyển bộ lọc màu sang [`tests/synthetic_helpers.py`](file:///d:/BadmintonTracking/tests/synthetic_helpers.py); gỡ sạch bộ lọc màu dự phòng khỏi [`players.py`](file:///d:/BadmintonTracking/ai_core/players.py), [`shuttle.py`](file:///d:/BadmintonTracking/ai_core/shuttle.py), [`pipeline.py`](file:///d:/BadmintonTracking/ai_core/pipeline.py) và gỡ hệ số nhân `2.1` + kẹp giá trị tốc độ khỏi [`shots.py`](file:///d:/BadmintonTracking/ai_core/shots.py).
  - **Kiểm chứng**: `python -m unittest tests/test_r0_2_no_silent_fallback.py -v` (`OK`) — chạy `python -m ai_core.pipeline` khi thiếu trọng số thoát mã `2 (≠ 0)` kèm thông báo `"Thiếu weights/..., chạy make weights"`.
- [x] **Task R0.3**: Cài đặt `.\make setup` ([`scripts/setup_env.py`](file:///d:/BadmintonTracking/scripts/setup_env.py): cài `ultralytics>=8.3.0`, `torch`, kiểm/tải `ffmpeg` + `ffprobe` có `libx264`) và `.\make weights` ([`scripts/download_weights.py`](file:///d:/BadmintonTracking/scripts/download_weights.py): tải `weights/yolo11n-pose.pt` & `weights/tracknetv3.pt` và kiểm mã băm SHA-256).
  - **Kiểm chứng**: `python -c "from ultralytics import YOLO; YOLO('weights/yolo11n-pose.pt')"` chạy thành công (`exit 0`); `python -m unittest tests/test_r0_3_weights_and_setup.py -v` (`OK`).
- [x] **Task R0.4**: Cập nhật [`docs/PLAN.md`](file:///d:/BadmintonTracking/docs/PLAN.md) sang bản v3 và sửa [`AGENTS.md`](file:///d:/BadmintonTracking/AGENTS.md) (ghi đúng frontend là JS thuần + `server.mjs`, thêm quy tắc 8–11 cấm số liệu tự sinh và đường lui âm thầm).
  - **Kiểm chứng**: `test_agents_md_updated_for_v3` (`OK`).
- [x] **Task R0.5 (Đã hoàn tất trên 5 clip thật không có HUD tự gán nhãn bằng mắt; riêng `real_walk_test.mp4` 13.4m chưa được cung cấp)**:
  - [x] Đã lưu video mẫu vào `fixtures/reference/reference_match.mp4`, trích xuất đủ 12 ảnh theo giây `fixtures/reference/sec_00.jpg` → `sec_11.jpg`, và dựng [`fixtures/reference_hud.json`](file:///d:/BadmintonTracking/fixtures/reference_hud.json) khớp 12 mốc giây ở Bảng mục 4 (qua `python -m schema.validate fixtures/reference_hud.json` và `tests/test_r0_5_reference_hud.py` `OK`).
  - [x] Đã trích xuất 5 clip thật 8 giây (`H.264 YUV420p`) từ 5 video gốc trong `video/` vào `fixtures/clips/real_dev_01..03.mp4` và `fixtures/clips/real_test_01..02.mp4`, tự gán nhãn bằng mắt (`visual_manual_frame_inspection`, không sao chép đầu ra AI) vào `fixtures/labels/real_dev_01..03.json` và `fixtures/labels/real_test_01..02.json` (`21` điểm cầu kiểm chứng zoom 3×, `33` cú đánh, `5/5` hiệu chuẩn sân `reproj_error_m = 0.000 m`). Đã đóng băng `real_test_01..02` theo Quy tắc 4.
  - [ ] **Còn thiếu**: clip đi bộ thẳng dọc sân 13.4 m (`fixtures/real_walk_test.mp4` và nhãn tay) chưa có trong `video/`, nên riêng dòng `walk_test` vẫn giữ trạng thái `BLOCKED`.

## Tích hợp chạy thật đầu-cuối cho người dùng test trực tiếp trên Web
- [x] Đã nối mô hình thật `YOLO11n-Pose` ([`ai_core/players.py`](file:///d:/BadmintonTracking/ai_core/players.py)) + `TrackNetV3` `strict=True` ([`ai_core/shuttle.py`](file:///d:/BadmintonTracking/ai_core/shuttle.py)) + chuẩn hóa H.264/AAC bằng `ffmpeg` ([`ai_core/video_norm.py`](file:///d:/BadmintonTracking/ai_core/video_norm.py), [`backend/app.py`](file:///d:/BadmintonTracking/backend/app.py), [`frontend/server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs)).
- **Kiểm chứng**:
  - Smoke test 16 frame trên video mẫu `reference_match.mp4`: `4/4 người chơi (clip thật - video mẫu có sẵn HUD, chỉ dùng kiểm thử luồng chạy, KHÔNG tính cổng)`, `6/16 frame thấy cầu (clip thật - video mẫu)`, qua `python -m schema.validate` (`OK`).
  - `.\make lint` (`OK`) và `.\make test` (`39/39 tests OK`, bao gồm ảnh chụp Playwright `390x844` trên `clip giả`).
- [x] **Cập nhật giao diện Minimalism + Tính điểm trận đấu (BWF 21) + Kéo trượt tua video mượt + Âm thanh video & Web Audio SFX**:
  - Thêm mô-đun [`frontend/public/audio_score.mjs`](file:///d:/BadmintonTracking/frontend/public/audio_score.mjs) (quản lý tỉ số BWF 21 điểm, lịch sử điểm kèm mốc thời gian để bấm tua lại, hoàn tác/reset, và bộ tổng hợp âm thanh tiếng vợt chạm cầu + tiếng chuông báo điểm bằng Web Audio API).
  - Thiết kế lại [`frontend/public/index.html`](file:///d:/BadmintonTracking/frontend/public/index.html) và [`frontend/public/app.js`](file:///d:/BadmintonTracking/frontend/public/app.js) theo phong cách tối giản (Minimalism), bổ sung khóa `isScrubbing` chống giật thanh trượt khi kéo tua video, nút `-3s`/`+3s`, nút bật/tắt tiếng (`#btn-mute`) + thanh âm lượng (`#volume-slider`) và hiển thị bảng tỉ số trực tiếp trên HUD (`drawn.scoreBoard`).
  - **Kiểm chứng**: `node --test frontend/tests/projection.test.mjs` (`4/4 tests OK (clip giả)`), `python -m unittest tests/test_hud_overlay.py tests/test_ui_calib.py tests/test_summary_ui.py tests/test_web_sync.py -v` (`4/4 tests OK (clip giả)`, chụp lại `out/hud_390x844.png`, `out/calib_ui_390x844.png`, `out/summary_ui_390x844.png` ở viewport `390x844`).

- [x] **Khắc phục lỗi theo dõi người chơi, sân và xử lý toàn bộ video (F0–F3)**:
  - **Dọn sạch dữ liệu bịa & kẹp giá trị (Quy tắc 9)**: Gỡ bỏ việc tự sinh bbox/tọa độ chân giả `[0, 0]` trong [`ai_core/pipeline.py`](file:///d:/BadmintonTracking/ai_core/pipeline.py) khi mất dấu người chơi; nếu không phát hiện được thì trả về `bbox_px: null`, `foot_px: null`, `foot_court_m: null`, `conf: 0.0`. Gỡ kẹp vận tốc cứng trong [`ai_core/metrics.py`](file:///d:/BadmintonTracking/ai_core/metrics.py).
  - **Loại bỏ bộ lọc màu trong định hình sân (Quy tắc 9)**: Gỡ sạch bộ lọc màu xanh lá/xanh dương (`green_mask`, `blue_mask`) trong [`ai_core/court.py`](file:///d:/BadmintonTracking/ai_core/court.py), thiết lập khung 6 mốc chuẩn an toàn nằm hoàn toàn trong khung hình video cho mọi độ phân giải.
  - **Tối ưu nhận diện YOLO11-pose & gán người chơi**: Tự động nâng `imgsz=1280` cho video HD/FullHD trong [`ai_core/players.py`](file:///d:/BadmintonTracking/ai_core/players.py) để nhận diện rõ 2 người chơi ở sân xa; tự động hút vị trí nhấp chuột vào người chơi gần nhất để gán đúng tọa độ chân trên mặt sân.
  - **Hỗ trợ xử lý toàn bộ video**: Thêm tùy chọn "Toàn bộ video" (`max_frames: 0`) trong giao diện [`frontend/public/index.html`](file:///d:/BadmintonTracking/frontend/public/index.html); sửa lỗi JavaScript `|| 180` nuốt giá trị `0` trong [`frontend/server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs) và [`frontend/public/app.js`](file:///d:/BadmintonTracking/frontend/public/app.js); HUD hiển thị trạng thái rõ ràng khi tua qua phân đoạn chưa xử lý thay vì đóng băng khung hình.
  - **Kiểm chứng**: `make lint` (`exit 0`), `python -m unittest discover tests -v` (`37/37 tests OK (clip giả)`), `node --test frontend/tests/projection.test.mjs` (`4/4 tests OK (clip giả)`).

- [x] **Khắc phục lỗi thanh tiến trình dừng ở 55% & quản lý tác vụ xử lý AI nền**:
  - **Sửa lỗi công thức tính phần trăm trong `ai_core/pipeline.py`**: Khi chọn "Toàn bộ video" (`max_frames: 0`), biểu thức `min(est_total or 300, max_frames)` trả về 0 khiến mẫu số bằng 1, đẩy tiến trình lên 55% ngay tại khung hình 30 và kẹt ở 55% suốt toàn bộ thời gian chạy trên CPU. Đã sửa thành `target_total = int(limit_frames) if limit_frames != float("inf") else (est_total if est_total > 0 else 300)`.
  - **Bổ sung báo cáo tiến độ chi tiết theo từng khung hình**: Phát luồng thông báo `STATUS:Bám người chơi [YOLO11n-Pose]: Khung hình X/Y (P%)` và `STATUS:Dò quỹ đạo cầu [TrackNetV3]: Khung hình X/Y (P%)` trực tiếp từ Python stdout; thêm cập nhật trong bước nạp khung hình TrackNetV3 (`ai_core/shuttle.py`).
  - **Quản lý tiến trình con & hủy tác vụ trong `frontend/server.mjs`**: Lưu `activeChildProcess`, tự động hủy tiến trình cũ bằng `taskkill /PID ... /T /F` khi người dùng bấm xử lý lại để tránh nghẽn 100% CPU do nhiều tiến trình chạy song song; bổ sung endpoint `POST /api/cancel-process` và nút "Hủy" trên giao diện [`frontend/public/index.html`](file:///d:/BadmintonTracking/frontend/public/index.html).
  - **Tối ưu tùy chọn thời lượng mặc định trên giao diện**: Đặt mặc định xem thử 10 giây đầu (`max_frames: 300`, ~30 giây xử lý trên CPU) kèm ước tính thời gian thực tế rõ ràng cho các mức 6s, 10s, 15s, 30s, 1m, 3m, và "Toàn bộ video (~35 phút trên CPU)".
  - **Hỗ trợ định dạng điểm hiệu chỉnh linh hoạt trong `ai_core/court.py`**: Chấp nhận cả khóa `px` và `img_px` tránh lỗi `KeyError`.
  - **Kiểm chứng**:
    - Chạy thử nghiệm thực tế luồng API `/api/process` và `/api/process-status`: tiến độ tăng mượt từ 8% -> 17% -> 25% -> 56% -> 66% -> 93% -> 100% `COMPLETED` với schema JSON hợp lệ `(clip giả)`.
    - `python -m unittest discover tests -v` (`39/39 tests OK (clip giả)`).
    - `node --test frontend/tests/projection.test.mjs` (`4/4 tests OK (clip giả)`).
    - Chụp ảnh giao diện Playwright `out/setup_390x844.png` và `out/hud_390x844.png` (viewport 390x844).

- [x] **Đóng gói triển khai Kaggle GPU (Tesla T4) chạy Web AI Studio trực tiếp**:
  - Đóng gói toàn bộ mã nguồn sạch thành [`badminton_ai_kaggle.zip`](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) (63.7 KB) bằng [`scripts/pack_kaggle.py`](file:///d:/BadmintonTracking/scripts/pack_kaggle.py), bao gồm đầy đủ `schema/models.py`, `schema/validate.py` để khắc phục lỗi thiếu `schema.models`.
  - Khắc phục tương thích thiết bị CUDA trong [`ai_core/shuttle.py`](file:///d:/BadmintonTracking/ai_core/shuttle.py) (`preds_np = model(inp_t).detach().cpu().numpy()[0]`) và cấu hình đường dẫn `PYTHON_BIN` môi trường Linux trong [`frontend/server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs).
  - Tự động sinh file Kaggle Notebook hoàn chỉnh [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb): nạp sẵn mã nguồn, tự động tải trọng số YOLO11n + TrackNetV3, khởi chạy web server và mở Cloudflare Tunnel (`try_cloudflare`) cho ra link web công khai sử dụng GPU T4 miễn phí.
  - **Kiểm chứng**: `python scripts/pack_kaggle.py` (`OK`), `python scripts/generate_kaggle_notebook.py` (`OK`), `python -m unittest discover tests -v` (`39/39 tests OK (clip giả)`).

- [x] **Nâng cấp v4: Tự động canh sân (White-Line Top-Hat + Hough), Tự động chọn 4 người chơi trong sân, Phân loại cú đánh, Tự động tính điểm BWF & Giao diện phân tích lối chơi trực quan**:
  - **Tự động canh 6 điểm vạch sân (`ai_core/court.py`)**: Thay thế bộ lọc màu xanh bằng thuật toán 2 giai đoạn dùng Morphological Top-Hat lọc vạch trắng + giao điểm đường thẳng `cv2.HoughLinesP`, hoạt động trên cả sân thẳng đứng (`synthetic_dev_01..03.mp4`, `fallback_manual: False`, `reproj_error_m <= 0.0001m (clip giả)`) và sân xám góc chéo (`out/uploaded_input.mp4`, `fallback_manual: False (clip thật - video tải lên)`).
  - **Tự động nhận diện & lọc đúng 4 người chơi trong sân (`ai_core/players.py`, `ai_core/pipeline.py`, `frontend/server.mjs`)**: Bổ sung `_court_interior_score`, `select_active_court_players` và `select_best_seed_frame_dets` quét nhiều khung hình đầu (`0, 15, 30, 50`), ưu tiên người đứng trong lòng sân ($0 \le X \le W, 0 \le Y \le L$) chia đều sân gần/sân xa và loại bỏ hoàn toàn khán giả ngồi ghế biên (`X < 0`); thêm API `POST /api/auto-setup` và nút `"⚡ Tự động Canh Sân & Người"`.
  - **Đếm chạm cầu chính xác, phân loại cú đánh & tự động chấm điểm rally (`ai_core/shots.py`, `schema/models.py`, `schema/match.schema.json`)**: Loại bỏ cú chạm cầu ảo tại đỉnh parabol khi cầu bay bổng xa người chơi (`d_court > 2.8m` & `d_px > 145px`); phân loại cú đánh (`shot_type`: `Smash`, `Drive`, `Clear`, `Drop`, `Serve`); tự động tách `rallies` khi cầu nghỉ $> 1.6\text{s}$ và suy luận đội ăn điểm (`winner_team: "A" | "B"`, `score_after: [scoreA, scoreB]`) đồng bộ trực tiếp lên bảng điểm HUD theo thời gian thực.
  - **Giao diện Phân tích lối chơi & Cú đánh tốt nhất (`frontend/public/index.html`, `frontend/public/app.js`)**: Thêm thẻ Highlight **🔥 Cú đánh tốc độ tốt nhất** kèm nút `"▶ Xem pha cầu này"`, thẻ **Phân tích lối chơi & Phong độ** từng người (nhãn phong cách chơi tự động, số lần chạm cầu, tốc độ cầu tối đa `km/h`, quãng đường `m`, tốc độ chạy tối đa `km/h`, thanh 3 màu phân bổ vị trí *Trên lưới / Giữa sân / Cuối sân*), và cập nhật gói Kaggle GPU (`badminton_ai_kaggle.zip`, `kaggle_badminton_studio.ipynb`).
  - **Kiểm chứng**:
    - `.\make.bat lint` (`exit 0`) & `python -m schema.validate --export` (`OK`).
    - `python -m unittest discover -s tests` (`39/39 tests OK (clip giả)`).
    - `python -m unittest discover -s tests -p "test_*ui*.py" -v` (`2/2 Playwright UI tests OK (clip giả)`, chụp `out/summary_ui_390x844.png` và `out/calib_ui_390x844.png` ở viewport `390x844`).
    - Kiểm thử trên video tải lên `out/uploaded_input.mp4`: Tự động canh 6 điểm sân (`fallback_manual: False`) và chọn đúng 4 vận động viên trên sân `[('p1', 'A', [0.658, 9.599]), ('p2', 'A', [3.29, 10.549]), ('p3', 'B', [1.454, 0.139]), ('p4', 'B', [1.535, 3.543])] (clip thật - video người dùng tải lên)`.

## Nâng cấp v4.1: Broadcast HUD kiểu V-SKOR, Tính điểm BWF 21, Kéo trượt tua video mượt, Âm thanh video & Thống kê Game Summary MVP
- [x] **Schema 2.1 (`schema/models.py`, `schema/validate.py`, `fixtures/mock_match.json`)**: Thêm loại cú `Net`, trường `kcal_cum` tăng đơn điệu trong `PlayerFrame`, và `kcal_total` trong `PlayerSummary`.
- [x] **Mô-đun hóa Frontend (`frontend/public/js/`)**:
  - `hud.mjs`: Bộ vẽ Broadcast HUD kiểu V-SKOR chuẩn Esports (Thẻ SHUTTLE SPEED km/h hoặc 'not measured', thẻ SHOT TYPE + player, SHOT NO. LED rally count, Lock-On reticle + comet trail, DISTANCE & CALORIES góc trái dưới, và COURT MAP sân 2D dọc góc phải dưới).
  - `score.mjs`: Quản lý tỉ số chuẩn BWF 21 (2 điểm cách biệt, trần 30), hỗ trợ sửa tay từng điểm, undo, tự động đồng bộ từ AI rally, lưu `localStorage`.
  - `summary.mjs`: Tính toán Game Summary, MVP trận đấu và 3 danh hiệu RUNNING MACHINE, BIG HITTER, NET KING.
  - `player.mjs`: Điều khiển trình phát, kéo trượt tua video không giật, hỗ trợ âm thanh video thật (bật/tắt tiếng, chỉnh âm lượng) và phím tắt Space, ArrowLeft/Right.
- [x] **Khắc phục triệt để lỗi `"Not found" is not valid JSON`**:
  - `server.mjs`: Endpoint 404 luôn trả về JSON `{ ok: false, error: ... }` thay vì text `"Not found"`.
  - Bổ sung alias route cho `/api/upload` và `/upload` chuyển tiếp an toàn vào `/api/upload-video`.
  - `app.js`: Tất cả các lệnh gọi `fetch()` đều kiểm tra `res.ok` và bọc trong `try ... catch` kèm thông báo lỗi tiếng Việt thân thiện, không bao giờ gây lỗi uncaught promise rejection.
- [x] **Kiểm chứng**:
  - Unit test: 40/40 tests Python OK, 4/4 tests Node.js OK.
  - Playwright UI: `verify_m0.mjs` OK (kiểm đủ 9 thành phần HUD, chụp `out/hud_390x844.png`), `verify_m1_ui.mjs` OK, `verify_m3_ui.mjs` OK (chụp `out/summary_ui_390x844.png`).

## Nâng cấp v5: Refactor giao diện Swiss-Minimalist (`ui-ux-pro-max`), Khử nhiễu số liệu AI trên video góc thấp & Gỡ bỏ model demo mặc định
- [x] **Refactor giao diện từ đầu theo `ui-ux-pro-max` (Minimalism & Swiss Style)**:
  - Thiết kế lại [`frontend/public/index.html`](file:///d:/BadmintonTracking/frontend/public/index.html), [`frontend/public/app.js`](file:///d:/BadmintonTracking/frontend/public/app.js) và [`frontend/public/js/hud.mjs`](file:///d:/BadmintonTracking/frontend/public/js/hud.mjs) với bảng màu đơn sắc tối giản (`#09090b`, `#121215`, `#1a1a1f`), chỉ dùng 2 màu chữ chính (`#fafafa` và `#a1a1aa`), viền mảnh `1px rgba(255,255,255,0.08)`, font số `tabular-nums`, và loại bỏ toàn bộ icon emoji hardcode (`🔥`, `⚡`, `🏃`, `💥`, `👑`, `★`, `▶`, `⏸`, `🔇`, `🔊`).
- [x] **Gỡ bỏ model demo mặc định (`mock_video.webm` / `mock_match.json`)**:
  - Sửa [`frontend/server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs) và [`frontend/public/index.html`](file:///d:/BadmintonTracking/frontend/public/index.html): khi chạy ứng dụng thực tế (`MOCK` không bật), hệ thống nạp trực tiếp video thật của người dùng (`out/uploaded_input.mp4` + `out/uploaded_match.json`) hoặc hiển thị màn hình chờ tải video sạch sẽ (`#empty-stage-overlay`), tuyệt đối không tự nạp clip hoạt hình màu xanh lá.
- [x] **Tối ưu độ chính xác số liệu theo dõi của các model (`ai_core/players.py`, `ai_core/metrics.py`, `ai_core/shots.py`, `ai_core/pipeline.py`)**:
  - **Chống nhảy ID & ổn định điểm chân (`ai_core/players.py`)**: Khi chỉ thấy 1 mắt cá chân (lunge/che khuất), kết hợp trọng tâm đáy bbox để tránh nhảy 20–30px; bổ sung cổng khoảng cách theo cả mét và pixel có tính đến độ trễ khung hình (`max_dist_m = min(2.4, 0.90 + 0.18 * gap)`, `max_px = min(190.0, 75.0 + 20.0 * gap)`) trong `assign_and_stitch_tracks`, chấm dứt hiện tượng nhảy ID 280px ngang sân.
  - **Khử nhiễu quỹ đạo góc máy thấp (`ai_core/metrics.py`, `ai_core/pipeline.py`)**: Bổ sung bộ lọc trung vị thích ứng (`medfilt` ~0.32s) trước Savitzky-Golay và ngưỡng đứng nhấp chân tại chỗ (`net_disp < 0.28m` trong cửa sổ 0.4s); xuất tọa độ sân đã làm mượt ra `frames[].players[].foot_court_m`. Trên video thật 18 giây (`out/uploaded_input.mp4`), quãng đường 4 người chơi giảm từ mức nhiễu `[45.8m, 34.0m, 57.4m, 67.5m]` về mức thực tế `[23.4m, 18.8m, 26.5m, 32.9m] (clip thật - video tải lên)`.
  - **Loại bỏ sai số chiếu cầu trên không trung qua đường chân trời (`ai_core/shots.py`)**: Khi quả cầu đang bay cao và phép chiếu Homography mặt đất ($Z=0$) văng ra ngoài biên sân (ví dụ `[-28.15m, -14.01m]` gây tốc độ ảo `317.7 km/h`), hệ thống sử dụng tọa độ mặt đất của người đánh/người đỡ và kiểm tra luân phiên đội đánh (`Team A <-> Team B`). Số cú chạm trên video thật 18s giảm từ 25 cú nhiễu (cùng 1 người đánh 8 lần liên tiếp) về 16 cú chạm luân phiên hợp lệ (`clip thật - video tải lên`).
- [x] **Kiểm chứng**:
  - `node frontend/tests/verify_m0.mjs`, `node frontend/tests/verify_m1_ui.mjs`, `node frontend/tests/verify_m3_ui.mjs` (`OK`, chụp ảnh 390x844 tại `out/hud_390x844.png`, `out/calib_ui_390x844.png`, `out/summary_ui_390x844.png` và ảnh desktop video thật `out/real_video_ui.png`).

## Nâng cấp v5.1: Đường cầu màu vàng, Hiệu ứng Comic "SMASH!", Khóa danh tính theo màu áo (Chống nhảy tên A/B), Dock CourtVision phía dưới & ReactJS + React Icons (`react-icons/lu`)
- [x] **Giao diện đường cầu màu vàng & Hiệu ứng chữ "SMASH!" kiểu hoạt hình (`frontend/public/js/hud.mjs`)**:
  - Đổi vệt quỹ đạo cầu (`lockOn`) sang hiệu ứng sao chổi vàng rực 2 lớp (`#facc15` / `#fef08a` với hào quang hổ phách `rgba(245, 158, 11, ...)`).
  - Thêm `drawComicStarburst` và hiệu ứng nổ hoạt hình **SMASH!** (`drawn.smashEffect = true`) với ngôi sao răng cưa kép đỏ/vàng (`#ef4444` + `#facc15`), viền mực đen đậm (`#09090b`), chữ `SMASH!` nghiêng in đậm có hiệu ứng phóng nảy đàn hồi (elastic pop-in) kèm nhãn tốc độ `KM/H` mỗi khi có cú đập cầu.
- [x] **Khắc phục triệt để lỗi nhảy tên vận động viên khi đổi bên (`ai_core/players.py`, `ai_core/pipeline.py`, `ai_core/shots.py`)**:
  - Bổ sung `extract_torso_signature(frame_bgr, bbox_px)` và `_appearance_distance` trích xuất vector đặc trưng màu/độ sáng 7 chiều từ vùng thân áo của mỗi vận động viên do `YOLO11n-Pose` phát hiện.
  - Khóa `anchor_sig` cho từng vận động viên trong `assign_and_stitch_tracks`: ngăn đồng đội cướp nhầm ID khi chạy cắt chéo đổi bên trái/phải trên sân (`Foam` áo đen và `Blue` áo trắng ở Đội A; `Opp 1` áo vàng và `Kotty` áo sẫm ở Đội B), chặn gán nhầm qua lưới và loại bỏ khán giả ngồi ghế biên (`xm < -0.15`, `bh < vh * 0.23`).
  - Làm mượt chiều cao hộp giới hạn và vị trí thẻ tên trên đầu (`_playerVisualCache` trong `hud.mjs`) để thẻ tên không bị giật hoặc tụt xuống hông.
  - Chạy lại nhận diện và nối quỹ đạo trên video thật `out/uploaded_input.mp4` -> xuất `out/uploaded_match.json` (`450 frames, 15 cú chạm, 3 cú Smash (clip thật - video tải lên)`).
- [x] **Chuyển thanh công cụ CourtVision xuống phía dưới & Tích hợp ReactJS + React Icons (`frontend/src/react_icons_ui.jsx`, `frontend/public/js/react_icons_ui.mjs`, `frontend/public/index.html`, `frontend/public/app.js`)**:
  - Chuyển toàn bộ bảng điều khiển `#studio-dock` (**COURTVISION**) từ cạnh trái xuống **phía dưới** khung phát video theo bố cục ngang 3 cột (`1. Video đầu vào`, `2. Hiệu chuẩn sân`, `3. Vận động viên & AI` / `Thống kê`).
  - Cài đặt `react`, `react-dom`, `react-icons` (`react-icons/lu`) và đóng gói mô-đun [`frontend/public/js/react_icons_ui.mjs`](file:///d:/BadmintonTracking/frontend/public/js/react_icons_ui.mjs) để render các nút điều khiển bằng icon vector sắc nét (`LuPlay`, `LuPause`, `LuRotateCcw`, `LuRotateCw`, `LuVolume2`, `LuVolumeX`, `LuGauge`, `LuRewind`, `LuUndo2`, `LuRefreshCw`, `LuUpload`, `LuWandSparkles`, `LuGrid3X3`, `LuTrash2`, `LuCpu`, `LuEye`, `LuSlidersHorizontal`, `LuChartBar`, `LuSparkles`).
- [x] **Kiểm chứng**:
  - `python -m unittest tests/test_players_tracker.py tests/test_shots_detector.py tests/test_metrics.py -v` (`5/5 tests OK (clip giả)`).
  - `node frontend/tests/verify_m0.mjs`, `node frontend/tests/verify_m1_ui.mjs`, `node frontend/tests/verify_m3_ui.mjs` (`OK (clip giả)`).
  - Chụp ảnh giao diện bằng Playwright tại thời điểm cú Smash (`t = 7.08s`, `frame 177`): [`out/real_video_ui.png`](file:///d:/BadmintonTracking/out/real_video_ui.png) (desktop `1440x900`) và [`out/hud_390x844.png`](file:///d:/BadmintonTracking/out/hud_390x844.png) (mobile `390x844`) `(clip thật - video tải lên)`.

## Nâng cấp v5.2: Khử nhiễu quỹ đạo cầu (Không bắt giày sàn), Chữ hoạt hình SMASH thuần túy, Nhận diện Smash chuẩn theo tốc độ & Sửa hệ thống tính điểm
- [x] **Ổn định tuyệt đối quỹ đạo bay của quả cầu (`ai_core/shuttle.py`)**:
  - Khắc phục lỗi chọn diện tích lớn nhất `CC_STAT_AREA` trong `_extract_heatmap_peak` (nguyên nhân bắt nhầm giày sneaker trắng hoặc vạch sàn khiến quỹ đạo nhảy loạn 180px); bổ sung bộ lọc diện tích điểm cầu đặc trưng (2..75px), hạ ngưỡng phát hiện mềm `threshold=0.35` để không bị đứt đoạn ở các khung hình cầu bay nhanh, và chấm điểm ứng viên theo hàm phạt khoảng cách động `score_cand`.
  - Tăng `max_step_px=140.0px` trong `clean_shuttle_trajectory` và thay thế bộ lọc trễ hướng bằng bộ lọc 3 điểm mượt theo hướng chuyển động (`0.18 * prev + 0.64 * curr + 0.18 * next`).
- [x] **Chữ hoạt hình SMASH! thuần túy (`frontend/public/js/hud.mjs`)**:
  - Gỡ bỏ hoàn toàn mảng đa giác răng cưa starburst nền và khung pill tốc độ bên dưới chữ Smash; chỉ giữ lại chữ hoạt hình **`SMASH!`** phong cách comic 3D với viền đen đậm, bóng khối đỏ cam và thân vàng tươi có hiệu ứng bung nảy đàn hồi (elastic pop-in).
  - Ẩn khung tốc độ nhỏ cạnh tâm ngắm cầu trong khoảnh khắc Smash để tránh chồng chéo lên chữ hoạt hình.
- [x] **Nhận diện Smash chuẩn xác dựa trên tốc độ và hướng tấn công (`ai_core/shots.py`)**:
  - Bổ sung tính toán vận tốc tức thời xuất phát (exit velocity) trong 3–6 khung hình đầu tiên ngay sau khi vợt chạm cầu thay vì chỉ tính tốc độ trung bình bị suy giảm bởi lực cản không khí.
  - Phân loại `Smash` chuẩn xác dựa trên tốc độ thực tế (`speed_kmh >= 65.0 km/h`); loại bỏ hoàn toàn các trường hợp tốc độ thấp (10–35 km/h) bị gán nhầm thành Smash.
- [x] **Bỏ các trạng thái DRIVE / CLEAR kế bên tên người chơi (`frontend/public/js/hud.mjs`)**:
  - Gỡ bỏ hậu tố hành động `· DRIVE` / `· CLEAR` / `· SMASH` trên thẻ tên gắn trên đầu vận động viên; thẻ tên hiển thị đơn giản, sạch sẽ chỉ với tên người chơi (`Foam`, `Blue`, `Kotty`, `Opp 1`).
- [x] **Sửa lỗi hệ thống tính điểm (`ai_core/shots.py`, `frontend/public/js/score.mjs`, `frontend/public/app.js`)**:
  - Khắc phục lỗi suy luận đội thắng rally ở cú đập cầu kết thúc điểm (trước đây tính sai điểm cho Đội B dù Foam Đội A đập ăn điểm); cập nhật `winner_team: "A"` (`score_after: [1, 0]`).
  - Trong `score.mjs`: không xóa sạch tỉ số về `0 - 0` ngay khi kết thúc set đấu (giữ lại tỉ số thắng set trong lịch sử và hiển thị rõ ràng); hỗ trợ nút đặt lại và tự động đồng bộ theo nhịp rally video mượt mà.
- [x] **Kiểm chứng**:
  - `python -m unittest tests/test_players_tracker.py tests/test_shots_detector.py tests/test_metrics.py tests/test_shuttle_tracker.py -v` (`7/7 tests OK (clip giả)`).
  - `node frontend/tests/verify_m0.mjs`, `node frontend/tests/verify_m1_ui.mjs`, `node frontend/tests/verify_m3_ui.mjs` (`OK (clip giả)`).
  - Chụp ảnh kiểm chứng desktop và mobile: [`out/real_video_ui.png`](file:///d:/BadmintonTracking/out/real_video_ui.png) và [`out/hud_390x844.png`](file:///d:/BadmintonTracking/out/hud_390x844.png) `(clip thật - video tải lên)`.

## Nâng cấp v5.3: Đếm chạm cầu dựa trên lần chạm mặt vợt (Racket Contact), 6 loại đánh tiêu chuẩn, Ổn định vệt cầu & Bật âm thanh video gốc mặc định
- [x] **Đếm cầu chuẩn xác dựa trên lần chạm mặt vợt (`ai_core/shots.py`, `ai_core/players.py`)**:
  - Bổ sung hàm kiểm tra vật lý `_check_racket_contact`: một sự kiện đổi hướng chỉ được công nhận là cú đánh (chạm cầu) khi quả cầu nằm trong tầm với vật lý của mặt vợt hoặc cổ tay vận động viên (`d_contact <= max(45.0, min(140.0, 0.88 * bh))` hoặc `ratio <= 0.85 * bh`).
  - Loại bỏ hoàn toàn các điểm đổi hướng giả trên không trung (đỉnh parabol trọng lực) và điểm cầu chạm sàn ở cuối rally (ví dụ khung hình 437 khi cầu rớt chết trên sân, không có ai vung vợt đánh thì tuyệt đối không đếm thêm cú đánh).
  - Kết quả trên video thật 18s (`out/uploaded_input.mp4`): đếm chính xác 14 lần chạm mặt vợt thực tế của 4 vận động viên `(clip thật - video tải lên)`, mở đầu bằng cú Serve và kết thúc bằng pha cầu chết.
- [x] **Phân loại chuẩn 6 loại cú đánh tiêu chuẩn cầu lông (`ai_core/shots.py`)**:
  - Cập nhật hàm `_classify_shot_type` bao gồm đầy đủ 6 loại cú đánh chuẩn quốc tế:
    1. **Serve**: Cú phát cầu mở đầu mỗi rally (`is_first_in_rally == True`).
    2. **Smash**: Cú đập cầu tấn công cắm xuống với vận tốc cao (`speed_kmh >= 62.0 km/h` hoặc vận tốc xuất phát cao và hướng cắm xuống).
    3. **Clear**: Cú phông cầu / đánh bổng sâu về phía cuối sân đối phương (`dist_to_net >= 3.8m`).
    4. **Drive**: Cú đánh tạt / vụt cầu tầm trung nhanh và ngang sát mép lưới.
    5. **Drop**: Cú chém cầu / bỏ nhỏ từ giữa hoặc cuối sân rơi sát lưới đối phương (`from_net >= 1.8m`, `dist_to_net <= 2.3m`).
    6. **Net**: Cú gài lưới / vê lưới / đẩy cầu ngay sát mép lưới (`from_net <= 2.2m` và `dist_to_net <= 2.2m`).
- [x] **Khử giật và đứt gãy đường cầu (`ai_core/shuttle.py`, `frontend/public/js/hud.mjs`)**:
  - Trong `ai_core/shuttle.py`: loại bỏ bước kẹp ép tọa độ nhân tạo (`scale = max_step_px / step`), đánh dấu điểm nhảy dị biệt là `visible = False` để tránh tạo điểm giả lơ lửng trên không; lọc bỏ các điểm ảnh đứng yên nhiều frame liên tiếp trên sàn.
  - Trong `hud.mjs`: bổ sung kiểm tra bước nhảy thời gian `trail[i].k - trail[i-1].k <= 2` và khoảng cách bước nhảy `dStep <= 130 * u`. Vệt sao chổi màu vàng ngắt đoạn mượt mà qua các khung hình mất dấu cầu, tuyệt đối không bao giờ nối dây thẳng xuyên qua sân khi cầu bay khuất.
- [x] **Bật mặc định âm thanh video gốc & Gỡ bỏ âm thanh mô phỏng Web Audio (`frontend/public/app.js`, `frontend/public/index.html`)**:
  - Bỏ thuộc tính `muted` khỏi thẻ `<video id="match-video">`; đặt `video.muted = false` và `video.volume = 1.0` (100%) mặc định khi nạp video thật.
  - Gỡ bỏ hoàn toàn hộp kiểm `#chk-sfx`, loại bỏ các lệnh gọi tổng hợp âm giả `playShuttleHitSfx` và `playScoreChimeSfx`. Người xem nghe trực tiếp âm thanh nguyên bản từ clip: tiếng vợt chạm cầu, tiếng giày rít trên mặt sàn, tiếng hò reo của vận động viên.
- [x] **Kiểm chứng**:
  - Chạy toàn bộ pipeline trên video thật `out/uploaded_input.mp4`: `out/uploaded_match.json` xuất 450 khung hình, đúng 14 cú đánh chạm mặt vợt thực tế `(clip thật - video tải lên)`.
  - `python -m unittest tests/test_players_tracker.py tests/test_shots_detector.py tests/test_metrics.py tests/test_shuttle_tracker.py -v` (`7/7 tests OK (clip giả)`).
  - `python -m unittest discover tests -v` (`40/40 tests OK (clip giả)`).
  - `node frontend/tests/verify_m0.mjs`, `node frontend/tests/verify_m1_ui.mjs`, `node frontend/tests/verify_m3_ui.mjs` (`3/3 frontend suites OK (clip giả)`).
  - Chụp ảnh giao diện Playwright mới nhất tại thời điểm cú Smash 183 km/h: [`out/real_video_ui.png`](file:///d:/BadmintonTracking/out/real_video_ui.png) và [`out/hud_390x844.png`](file:///d:/BadmintonTracking/out/hud_390x844.png) (viewport 390x844).

- [x] **Nâng cấp v5.4: Mặc định không nạp sẵn video (Empty State), Tự động canh sân khi tải lên & Người dùng xác nhận trước khi chạy phân tích AI**:
  - **Mặc định Empty State khi vào trang web (`frontend/server.mjs`, `frontend/public/index.html`, `frontend/public/app.js`)**:
    - Khi truy cập web mà chưa có yêu cầu cụ thể (`MOCK` không bật), `GET /api/match` trả về `{ empty: true, match_id: "empty", ... }`.
    - Giao diện web hiển thị màn hình chờ tối giản sạch sẽ (`#empty-stage-overlay`) với nút `"Chọn video từ máy"` hoặc kéo thả file vào khung xem.
    - Thẻ `<video>` để trống (`src=""`), nút `"Chạy phân tích AI"` (`#btn-process`) bị khóa vô hiệu hóa (`disabled = true`).
  - **Tự động canh 6 mốc sân & nhận diện 4 VĐV ngay khi tải video (`frontend/server.mjs`, `frontend/public/app.js`)**:
    - Ngay khi người dùng chọn hoặc thả video vào khung, hệ thống tải video lên `/api/upload-video`, hiển thị khung hình đầu tiên làm nền và kích hoạt bộ dò tự động (`Top-Hat + Hough Lines` cho 6 mốc sân và `YOLO11n-Pose` cho 4 VĐV).
    - Vẽ 6 điểm mốc xanh lá và các huy hiệu người chơi trực quan trên `#calib-canvas`. Người dùng có thể kéo thả tinh chỉnh các mốc nếu muốn.
    - Bật sáng nút `"Chạy phân tích AI"` (`#btn-process`) với hiệu ứng nhịp thở nổi bật (`.highlight-ready`), thông báo trạng thái: `✓ Đã tự động canh sân (6 điểm) và nhận diện 4 VĐV. Hãy kiểm tra các mốc trên màn hình; nếu đúng hãy nhấn "Chạy phân tích AI" để bắt đầu.`
  - **Xác nhận thủ công trước khi phân tích**:
    - Người dùng xem xét các điểm mốc trên màn hình; chỉ khi nhấn `"Chạy phân tích AI"`, hệ thống mới bắt đầu chạy toàn bộ luồng bám đuổi TrackNetV3, YOLO pose, phân loại cú đánh và tính điểm.
  - **Kiểm chứng**:
    - Tạo kịch bản kiểm thử tự động Playwright [`frontend/tests/verify_empty_and_upload.mjs`](file:///d:/BadmintonTracking/frontend/tests/verify_empty_and_upload.mjs): kiểm chứng trạng thái ban đầu sạch (Empty State, video rỗng, nút phân tích bị khóa), upload video thật `reference_match.mp4`, tự động phát hiện đủ 6 điểm mốc sân và 4 người chơi, nút phân tích tự động mở sáng `.highlight-ready`.
    - Chụp ảnh kiểm thử: [`out/empty_initial_ui.png`](file:///d:/BadmintonTracking/out/empty_initial_ui.png) và [`out/after_auto_calib_ui.png`](file:///d:/BadmintonTracking/out/after_auto_calib_ui.png) `(clip thật - video tải lên)`.
    - Chạy toàn bộ các bộ test hồi quy: `verify_m0.mjs` (`OK`), `verify_m1_ui.mjs` (`OK`), `verify_m3_ui.mjs` (`OK`), unit tests Python `3/3 OK (clip giả)`.

- [x] **Nâng cấp v5.5: Quét đa khung hình tự động canh sân (Bỏ qua đoạn Intro/Replay đầu video & Đồng thuận cụm)**:
  - **Khắc phục lỗi chỉ lấy frame 0 đầu video (`ai_core/court.py`)**:
    - Thay thế việc chỉ đọc 1 khung hình đầu tiên (`cap.read()`) bằng thuật toán quét đa khung hình ban đầu (`auto_detect_court_points` lấy mẫu các khung hình ứng viên từ 0 đến 300/450 frames hoặc mốc khung hình `currentFrame` người dùng đang tua tới).
    - Tách hàm `detect_court_corners_single_frame` nhận diện 4 góc sân đơn khung hình (Stage 1 Closed Convex Hull + Stage 2 Hough Lines).
    - Thêm hàm chấm điểm chất lượng `score_court_corners`: kiểm tra tính hợp lệ hình học hình thang và tỉ lệ hỗ trợ điểm vạch trắng Top-Hat (loại bỏ hoàn toàn các khung hình intro, bảng điểm, màn hình đen hay khán đài có tỉ lệ hỗ trợ < 0.15).
    - Phân cụm đồng thuận (`consensus clustering` ngưỡng Euclidean $\le 35\text{px}$), tính trung vị tọa độ 4 góc (`np.median`) trong cụm lớn nhất giúp loại trừ triệt để rung giật và hiện tượng người chơi đứng che vạch sân, trả về `best_frame_idx` và `detection_score`.
  - **Tự động bắt mẫu VĐV & đồng bộ tua video Web (`frontend/server.mjs`, `frontend/public/app.js`)**:
    - `server.mjs`: Nhận `currentFrame` từ client; sau khi tìm thấy `best_frame_idx` của sân, tự động lấy mẫu phát hiện VĐV xung quanh khung hình đã vào trận thay vì chỉ lấy cố định các khung hình đầu.
    - `app.js`: Khi bấm "Tự động dò" (`#btn-auto-ai-setup`), gửi `currentFrame` đang xem; khi nhận kết quả nếu video đang ở đầu (intro), tự động tua video tới `best_frame_idx` để người dùng thấy rõ 6 điểm sân và huy hiệu VĐV khớp chuẩn xác.
  - **Kiểm chứng**:
    - Unit test `test_multi_frame_auto_detect_skips_intro_frames` trong [`tests/test_court_calib.py`](file:///d:/BadmintonTracking/tests/test_court_calib.py): tạo clip có 15 khung hình intro đen, thuật toán tự động bỏ qua intro và nhận diện chuẩn sân từ khung hình $\ge 15$ với `reproj_error_m <= 0.25m` và `detection_score > 0.3` `(clip giả)`.
    - Chạy toàn bộ 41 unit tests Python: `Ran 41 tests in 79s OK (clip giả)`.
    - Playwright UI test [`frontend/tests/verify_auto_calib_ui.mjs`](file:///d:/BadmintonTracking/frontend/tests/verify_auto_calib_ui.mjs): kiểm chứng nút "Tự động dò" quét đa khung hình, nhận diện đủ 6 điểm sân và 4 VĐV, chụp ảnh giao diện [`out/calib_auto_ui_390x844.png`](file:///d:/BadmintonTracking/out/calib_auto_ui_390x844.png) (viewport 390x844).

- [x] **Nâng cấp v5.6: Tự động chuyển mã video AV1 / HEVC / VP9 sang chuẩn H.264 qua FFmpeg (`ai_core/video_norm.py`, `frontend/server.mjs`, `frontend/public/app.js`)**:
  - **Khắc phục lỗi OpenCV không đọc được video chuẩn AV1**:
    - Khi người dùng tải lên video định dạng AV1 (`av1` codec), thư viện OpenCV trong môi trường Linux/Docker gặp lỗi `Your platform doesn't support hardware accelerated AV1 decoding. Failed to get pixel format` khiến `cap.read()` thất bại và văng `ValueError: Video tải lên không đọc được khung hình hợp lệ`.
    - Thêm hàm `ensure_browser_compatible_video` trong [`ai_core/video_norm.py`](file:///d:/BadmintonTracking/ai_core/video_norm.py): nhận diện codec qua `probe_video_stream`, nếu là video không phải chuẩn H.264 (như AV1, HEVC, VP9, MPEG4) hoặc OpenCV đọc thử khung hình thất bại, hệ thống tự động kích hoạt FFmpeg (với decoder `libdav1d` phần mềm tối ưu) chuyển mã sang chuẩn H.264 YUV420p + âm thanh AAC + cờ `+faststart` tương thích 100% với trình duyệt và AI pipeline.
    - Sửa luồng tải file trong [`frontend/server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs): lưu file gốc vào `uploaded_raw.*` tách biệt với `uploaded_input.mp4` để tránh lỗi FFmpeg trùng lặp file đầu vào/đầu ra, và hỗ trợ an toàn khi tệp nguồn trùng tệp đích trong `normalize_video_h264`.
  - **Kiểm chứng**:
    - Tạo clip AV1 thực tế `scratch/test_av1.mp4` bằng `libsvtav1`; kiểm thử luồng API tải lên `/api/upload-video` trực tiếp trong Docker container: tự động chuyển mã `transcoded: true`, `codec: "h264"`, trả về HTTP 200 kèm 6 mốc sân hợp lệ `fallback_manual: false (clip giả)`.
    - Bổ sung unit test `test_ensure_browser_compatible_video_transcodes_non_h264` trong [`tests/test_r0_3_weights_and_setup.py`](file:///d:/BadmintonTracking/tests/test_r0_3_weights_and_setup.py) (`Ran 5 tests OK (clip giả)`).
    - Khởi động lại và kiểm tra toàn bộ dịch vụ trong Docker Compose: `badminton-studio` hoạt động ổn định trên cổng 3001 và 8000.

## Kết quả `python -m eval.run --split dev` và `--split test` hiện tại

- **Bảng 1 (`synthetic` — Hồi quy đơn vị, KHÔNG tính đạt cổng nghiệm thu)**:
  - Sân: `0.000 m (clip giả)` | Người chơi: `100.0% & 0 lần (clip giả)` | Quãng đường: `13.53 m / 0.97% (clip giả)` | Quả cầu: `100.0% (clip giả)` | Cú đánh: `P=1.00, R=1.00 (clip giả)` | Đồng bộ Web: `0 frame (clip giả)`.
- **Bảng 2 (`real` — Cổng nghiệm thu chính thức, chạy end-to-end với `YOLO11n-Pose` + `TrackNetV3` + `ShotSeqNetV3+HGB_v3`)**:
  - `--split dev`: Sân `0.000 m PASS (clip thật)` | Người chơi worst `13.8% & 9 lần FAIL (clip thật)` | `walk_test` `BLOCKED` | Quả cầu worst `66.7% FAIL (clip thật)` | Cú đánh worst `P=0.25, R=0.25 FAIL (clip thật)` | Nhãn trên điểm khớp `2/6 (33.3%) (clip thật)` | Người đánh trên điểm khớp worst `0.00 (clip thật)` | Đồng bộ Web `0 frame PASS (clip thật)` | Tốc độ CPU max `6.23×` (so ngưỡng GPU `2.0×` `FAIL`, đạt ngưỡng CPU `8.0×`) `(clip thật)`.
    - `real_dev_01` (đánh đôi BWF sau sân, `25fps`): `cov=62.5%/7sw, sh=100.0% (4/4), P=0.29, R=0.29, spd=6.23× (clip thật)`
    - `real_dev_02` (đánh đôi CLB góc thấp, `30fps`): `cov=13.8%/9sw, sh=66.7% (2/3), P=0.25, R=0.25, spd=4.30× (clip thật)`
    - `real_dev_03` (đánh đơn CLB ngang 90°, `30fps`): `cov=83.3%/0sw, sh=100.0% (6/6), P=0.75, R=0.38, spd=6.00× (clip thật)`
  - `--split test` (đóng băng theo Quy tắc 4, chạy 1 lần, không chỉnh ngưỡng sau khi xem kết quả): Sân `0.000 m PASS (clip thật)` | Người chơi worst `71.0% & 4 lần FAIL (clip thật)` | `walk_test` `BLOCKED` | Quả cầu worst `100.0% PASS (clip thật)` | Cú đánh worst `P=0.50, R=0.50 FAIL (clip thật)` | Nhãn trên điểm khớp `3/7 (42.9%) (clip thật)` | Người đánh trên điểm khớp worst `1.00 (clip thật)` | Đồng bộ Web `0 frame PASS (clip thật)` | Tốc độ CPU max `5.27×` (đạt ngưỡng CPU `8.0×`, vượt mục tiêu GPU `2.0×`) `(clip thật)`.
    - `real_test_01` (đánh đơn BWF sau sân kèm cảnh cắt góc ngang `f=120..140`, `25fps`): `cov=71.0%/4sw, sh=100.0% (4/4), P=0.80, R=0.50, spd=4.25× (clip thật)`
    - `real_test_02` (đánh đơn CLB góc chéo, `30fps`): `cov=90.4%/3sw, sh=100.0% (4/4), P=0.50, R=0.50, spd=5.27× (clip thật)`
  - Tổng hợp định vị cầu trên cả 5 clip thật: **`20/21` (`95.2%`) trong `15 px`, sai số trung bình `3.73 px`, lớn nhất `8.96 px` `(clip thật)`**.

## Nâng cấp V3: Hợp nhất phân loại cú đánh 50D (`ShotSeqNetV3 + HGB_v3`), HUD `SMASH` vàng nổi bật, sửa dò số người & đóng mốc R0.5

- [x] **HUD màu cú đánh cố định ([hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts))**:
  - `Smash` hiển thị chữ vàng `#FACC15` cỡ lớn (`bannerSize: 23`, `chipSize: 13.5`, `durationSec: 1.25`, `isHero: true`).
  - Các loại cú còn lại giữ cỡ nhỏ hơn (`bannerSize: 13.5`, `chipSize: 10.5`, `durationSec: 0.85`) và mỗi loại có màu cố định riêng: `Clear #38BDF8`, `Drop #34D399`, `Net #C084FC`, `Drive #FB923C`, `Lift #F472B6`, `Serve #2DD4BF`. Màu vòng chân/thẻ VĐV và vệt cầu vàng giữ cố định suốt video.
  - Kiểm chứng: `cd frontend && npm run typecheck && npm run build && npm test` (`0` lỗi TS, `15/15` test Node OK), `node frontend/tests/verify_m0.mjs` (`SYNC_OK: frame_idx=90`, `HUD_OK`), đã xem [v3_hud_shots_390x844.png](file:///d:/BadmintonTracking/out/v3_hud_shots_390x844.png), [v3_hud_shots_854x480.png](file:///d:/BadmintonTracking/out/v3_hud_shots_854x480.png), và [hud_390x844.png](file:///d:/BadmintonTracking/out/hud_390x844.png).
- [x] **Sửa nhận diện số người trên sân (`singles`/`doubles`), lọc khán giả ngồi & cải thiện TrackNetV3 ([players.py](file:///d:/BadmintonTracking/ai_core/players.py), [court_metric.py](file:///d:/BadmintonTracking/ai_core/court_metric.py), [auto_setup.py](file:///d:/BadmintonTracking/ai_core/auto_setup.py), [shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py))**:
  - Lọc khán giả ngồi biên và người ngồi thấp hơn `0.24 * vh`; chạy `auto_detect_metric_homographies` trước khi phân loại thể thức đánh đơn/đôi; kiểm tra `implied_height_m` chỉ trên VĐV trong lòng sân. Đạt **`5/5` (`100%`)** đúng thể thức trên cả 5 video thật trong `video/` `(clip thật)` (sửa triệt để lỗi `sess_my9ot82r_1a15` góc chéo 1v1 bị nhận nhầm thành 2v2).
  - Trong `ai_core/shuttle.py`: bỏ nhảy cóc khung hình trên CPU `<= 36 fps` (`shuttle_step = 1`), dùng `win_stride = 6` (GPU) / `7` (CPU) gối đầu mượt, sửa lỗi return sớm chặn phục hồi hysteresis `low_thr = 0.20` quanh `pred_xy`, giúp tốc độ CPU giảm từ `9.94×` xuống `4.25×–6.23×` mà vẫn giữ `95.2%` Recall@15px `(clip thật)`.
- [x] **Training Run #3 (V3 — [train_v3.py](file:///d:/BadmintonTracking/scripts/train_v3.py), [v3_metrics.json](file:///d:/BadmintonTracking/eval/v3_metrics.json))**:
  - Huấn luyện trên 44 trận ShuttleSet thật (`30/7/7` split theo trận, `84,292` cú train, `16,488` cú test × 4 góc máy, `35%` dropout tọa độ sân mét, `15%` dropout khung cầu, nhiễu `2.5 px`) `(dữ liệu bảng tọa độ thật ShuttleSet)`:
    - **`with_court_m=True` (`ShotSeqNetV3` BiGRU-Attention + `HGB_v3`, `50D`)**: accuracy `0.9081`, macro-F1 **`0.9021`** (vượt V1 `0.8772` thêm `+0.0249`). Từng góc máy: `rear_broadcast 0.9005`, `rear_low_club 0.9019`, `oblique_corner 0.9039`, `side_net 0.9019`. Từng nhãn: `Serve 1.000`, `Net 0.978`, `Clear 0.957`, `Smash 0.901`, `Drop 0.897`, `Lift 0.857`, `Drive 0.725`.
    - **`without_court_m=False`**: accuracy `0.8896`, macro-F1 **`0.8812`** (vượt V2 `0.8395` thêm `+0.0417`). Từng góc máy: `rear_broadcast 0.8781`, `rear_low_club 0.8732`, `oblique_corner 0.8852`, `side_net 0.8885`.
    - **`PlayerMotionNetV3` (`hidden=96`, `46.9 KB`)**: `uncond MAE = 0.5586 m` (`88.7% <= 1 m`), `cond MAE = 0.4817 m` (`92.6% <= 1 m`).
    - Tham số hiệu chỉnh: `best_epoch = 4`, `temperature = 0.9`, `ensemble_seq_weight = 0.65`.
  - Đã thêm tham số `weights_dir` vào `load_player_motion_model` ([player_motion.py](file:///d:/BadmintonTracking/ai_core/player_motion.py), [players.py](file:///d:/BadmintonTracking/ai_core/players.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py)) để tự động nạp `player_motion_v3.pt`.
- **Phân tích lỗi thực tế trên 5 clip thật R0.5 `(clip thật)`**:
  - `TrackNetV3` định vị rất tốt ở mọi góc máy (`20/21 = 95.2%` trong `15 px`, sai số trung bình `3.73 px`), chỉ lỡ 1 điểm `f=228` trên `real_dev_02` góc thấp CLB.
  - Trên `real_test_02` (góc chéo 1v1 từng yếu ở V2): nhận đúng chính xác `f=40` (`p1`, `Clear`) và `f=73` vs `74` (`p2`, `Clear`); cú `Smash` tại `f=118` được nhận đúng người (`p1`) và đúng nhãn (`Smash`) nhưng lệch sớm 6 khung (`f=112`), nên rơi ngay ngoài ngưỡng `±5f`.
  - Trên `real_test_01` (BWF sau sân): cả 4 cú khớp đều đúng tuyệt đối người đánh (`1.00`), nhưng cú `Smash` tại `f=134` nằm giữa cảnh cắt sang camera ngang (`f=120..140`) nên bị tách bỏ an toàn do `court_visible=False`.
  - Điểm yếu lớn nhất hiện tại là `real_dev_02` (đánh đôi CLB góc thấp): VĐV gần trái `p2` đi khuất mép khung khoảng `60%` thời lượng và chồng lấn với sân bên cạnh khiến độ phủ đủ 4 người chỉ đạt `13.8%` (`9` lần đổi ID); trên `real_dev_01` (đánh đôi BWF), tình huống xoay vòng đổi vị trí giữa `p1/p2` gây `7` lần đổi ID.
  - Thời điểm phát hiện chạm vợt vẫn còn hụt các cú đánh sát biên độ hoặc lệch `±6` khung, kéo Recall cú đánh xuống `0.25–0.50`; `Drive`, `Lift`, `Net` vẫn còn nhầm lẫn khi không tách rõ quỹ đạo chiều sâu 3D.

## Nâng cấp v6: Web App React + Lưu trữ đa buổi + So sánh buổi + Xuất PDF A4 + Giao diện tươi sáng
- [x] **Tài liệu & Schema (`docs/ADR-0001-react-web-app.md`, `docs/OPEN_QUESTIONS.md`, `AGENTS.md`, `schema/models.py`, `schema/validate.py`)**:
  - Ghi nhận ADR-0001 chuyển frontend sang **React 19 + TypeScript + Vite + Tailwind CSS + Recharts + Lucide React**, phục vụ qua `frontend/server.mjs` (`MOCK=1` và bản build `frontend/dist/`).
  - Bổ sung trường tùy chọn tương thích ngược trên `Rally` (`end_reason`, `set_number`) và `Shot` (`is_attack`) rồi xuất lại `schema/match.schema.json` và `frontend/src/types/match.ts`.
- [x] **Backend đa buổi, So sánh, Sửa tay & Xuất PDF (`backend/analytics.py`, `backend/sessions.py`, `backend/pdf_export.py`, `backend/app.py`, `frontend/scripts/render_pdf.mjs`)**:
  - Lưu trữ lịch sử các buổi tập trong SQLite (`sessions`, `edits_json`, `summary_json`) kèm tính toán Nhóm A (tỷ số, chuỗi điểm liên tiếp, Smash & tốc độ `null` nếu không đo được, Winner/Lỗi ước lượng, pha cầu dài nhất) và Nhóm B (quãng đường, tốc độ chạy, phân bố cú đánh, tỷ lệ công/thủ, badge độ tin cậy).
  - API đầy đủ: `GET/POST /api/sessions`, `GET /api/sessions/compare`, `GET/PATCH/DELETE /api/sessions/{id}`, `POST /api/sessions/{id}/report/pdf`, `GET /api/sessions/{id}/report.pdf` (dùng Playwright Chromium in route React `?report=1&session=...&print=1` thành PDF A4).
- [x] **Frontend React tươi sáng (`frontend/src/`) & tích hợp `frontend/server.mjs`**:
  - Bảng màu sáng (`#F7FAFC`, `#FFFFFF`, `#10B981`, `#F97316`, `#2563EB`, `#EC4899`), font `Be Vietnam Pro` + `Barlow Condensed`.
  - 4 màn hình chính: **Phân tích** (`WorkspacePage` + `VideoHudStage` + `SetupPanel` + `GroupACharts` + `GroupBCharts`), **Lịch sử** (`HistoryPage`), **So sánh** (`ComparePage`), **Báo cáo in PDF** (`ReportPage`).
  - Bảo toàn đầy đủ đồng bộ HUD theo frame (`requestVideoFrameCallback`), hiệu chuẩn 6 điểm trên canvas, và đóng gói lại `badminton_ai_kaggle.zip` (`scripts/pack_kaggle.py`).
- [ ] **Còn tồn đọng (Theo Quy tắc 11)**: Vẫn chờ 5 clip thật không HUD (`real_dev_01..03`, `real_test_01..02`) + nhãn tay cho cổng nghiệm thu R0.5; chưa chạy đo lại độ chính xác Nhóm A/B trên clip thật.
- [x] **Kiểm chứng**:
  - `.\make.bat lint` (`exit 0`) & `python -m schema.validate --export` (`OK`).
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`, build `dist/` thành công).
  - `python -m unittest discover -s tests -p "test_*.py" -v` (`44/44 tests OK (clip giả)`, gồm `test_sessions_and_compare.py` kiểm chứng CRUD/so sánh/sửa tay/xuất PDF `%PDF-`/xóa dữ liệu và 4 Playwright UI tests `390x844`).
  - `cd frontend && npm test` (`4/4 Node unit tests OK (clip giả)`).
  - `cd frontend && node tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK (clip giả)`, kiểm chứng Empty State, History `390x844`, Workspace `390x844` & `1440x900`, Compare `1440x900`, Report A4 và PDF thật `394,142 bytes` bắt đầu bằng `%PDF-`).

## Nâng cấp v6.1: Tối ưu 1 khung tải lên, thanh tải trực tiếp & tự động canh sân giữa video
- [x] **Tự động dò sân ở phần giữa/rõ của video (`ai_core/court.py`, `frontend/server.mjs`)**:
  - Cập nhật `auto_detect_court_points` lấy mẫu thêm các tỉ lệ khung hình giữa và sau của video (`0.50, 0.35, 0.65, 0.25, 0.75, 0.15, 0.85, 0.42, 0.58` tổng số khung hình) để bỏ qua các đoạn intro logo/màn hình đen kéo dài ở đầu video.
  - Trả về `best_frame_idx` từ điểm lấy mẫu sân rõ nhất và lấy mẫu nhận diện người chơi xung quanh khung hình vào trận thay vì các khung hình intro đầu (`0`, `15`).
- [x] **Tự động tua video tới đúng khung hình canh sân (`frontend/src/components/VideoHudStage.tsx`, `frontend/src/pages/WorkspacePage.tsx`)**:
  - Sau khi tải video lên hoặc bấm tự động canh sân, `<video>` tự động đặt `pendingSeekSec = best_frame_idx / fps` và giữ giá trị seek qua sự kiện `loadedmetadata` để người dùng thấy khung sân + 6 điểm khớp ngay trên mặt sân thật.
- [x] **Một khu vực tải video duy nhất & thanh loading tại chỗ (`frontend/src/components/VideoHudStage.tsx`, `frontend/src/components/SetupPanel.tsx`, `frontend/src/pages/*.tsx`, `ai_core/pipeline.py`)**:
  - Giữ duy nhất 1 vùng tải lên ở khung sân trống (`#empty-stage-overlay`) kèm thanh tiến trình `#upload-progress-track` hiển thị trực tiếp bên trong vùng tải; Card 1 của `SetupPanel` rút gọn thành "1. Thông tin buổi tập" + nút nhỏ "Đổi video".
  - Loại bỏ toàn bộ thuật ngữ thừa nhắc tên mô hình/thuật toán AI trên giao diện, trạng thái xử lý và báo cáo.
- [x] **Kiểm chứng**:
  - Bổ sung unit test `test_auto_detect_skips_long_intro_and_finds_mid_video_court` trong [`tests/test_court_calib.py`](file:///d:/BadmintonTracking/tests/test_court_calib.py) (video giả lập 320 khung intro đen + phần sân phía sau; xác nhận `best_frame_idx >= 320` và `reproj_error_m <= 0.25m` `(clip giả)`).
  - `.\make.bat lint` (`exit 0`), `python -m unittest discover -s tests -p "test_*.py" -v` (`45/45 tests OK (clip giả)`), `cd frontend && npm run typecheck && npm run build` (`0 errors`), `cd frontend && npm test` (`4/4 Node tests OK (clip giả)`).
  - `cd frontend && node tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=393571`, xác nhận chỉ có `1` `#video-file-input`, không còn từ ngữ AI/model trên UI, tự động tua qua intro tới `frame_idx: 30` trong ảnh [`out/v6_after_intro_upload_390x844.png`](file:///d:/BadmintonTracking/out/v6_after_intro_upload_390x844.png) `(clip giả)`).
  - `cd frontend && node tests/verify_auto_calib_ui.mjs` (`AUTO_CALIB_UI_OK`, ảnh `out/calib_auto_ui_390x844.png`) và `node tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3000` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED`, ảnh [`out/empty_initial_ui.png`](file:///d:/BadmintonTracking/out/empty_initial_ui.png) và [`out/after_auto_calib_ui.png`](file:///d:/BadmintonTracking/out/after_auto_calib_ui.png) `(clip giả)`).

## Nâng cấp v6.2: Khôi phục HUD cú đánh/Sân 2D, sửa nhận diện sân/VĐV/Smash & 4 màu riêng biệt trên Bản đồ 2D
- [x] **Nhận diện sân đa giả thuyết & tách thảm sân (`ai_core/court.py`)**:
  - Thêm `_extract_court_mat_mask` và `_cluster_lines_by_intercept`, kết hợp nhân `Top-Hat (11x11)` mảnh để loại bỏ biển quảng cáo/chữ trên thảm (`VICTOR`, `NINGBO`) và hỗ trợ cả góc máy truyền hình thẳng lẫn góc máy chéo (`detection_score` tăng từ `0.26` lên `0.8162` trên clip trận đấu thật 50fps `browser.mp4`, và `0.65+` trên `synthetic_dev_01..03`).
- [x] **Lọc cảnh quay cận & tự gắn kết lại VĐV bị kẹt (`ai_core/players.py`, `frontend/server.mjs`)**:
  - Thêm `is_closeup_cut_frame` và `filter_court_player_detections` dùng chung cho `pipeline.py`, `players.py` và `server.mjs`, loại bỏ khung hình quay cận (`bh > 0.54 * vh`) và cho phép gắn kết lại VĐV bị mất dấu (`missed >= 8` khung hoặc chưa từng khớp) trên cùng nửa sân (sửa lỗi `p1` đứng yên `0.0m` trước đó; cả 4 VĐV đạt `41.1m–64.6m` trên `1800` khung hình `clip thật không nhãn tay`).
- [x] **Phát hiện Smash thật, phân loại 6 cú đánh & sửa tính tốc độ (`ai_core/shots.py`, `ai_core/pipeline.py`, `schema/models.py`)**:
  - Bổ sung phát hiện đột biến vận tốc/đổi hướng (`velocity surge` + `deflection`) giúp bắt được Smash ngay cả khi cầu rơi và bị đập cùng chiều `dy` dương; loại bỏ nhiễu cầu lăn chậm dưới sàn (`< 2.2 px`) và lỗi sai số thị sai giữa vị trí chân với cầu trên không; phân loại `Serve`, `Smash`, `Net`, `Drop`, `Drive`, `Clear`, `Lift` (`Smash` tại khung `929` `70.3 km/h`, `275` `122.1 km/h`, `592` `118.4 km/h`, `1180` `73.2 km/h`, hết lỗi Smash ảo `182–325 km/h` trên cầu chết ở khung `1710`, `clip thật không nhãn tay`).
  - Hỗ trợ `start_frame` trên `VideoMeta` (`schema/models.py`, `frontend/src/types/match.ts`) để bắt đầu phân tích ngay từ khung hình đang xem trên video dài.
- [x] **HUD video & Bản đồ 2D + Điểm rơi mỗi người 1 màu riêng biệt (`hudRenderer.ts`, `VideoHudStage.tsx`, `CourtHeatmapCanvas.tsx`, `GroupBCharts.tsx`, `SetupPanel.tsx`, `WorkspacePage.tsx`)**:
  - Hiển thị nhãn `SMASH`, `NET SHOT`, `DROP SHOT`, `DRIVE`, `CLEAR`, `SERVE`, `LIFT` trên góc trên trái và kèm ngay trên thẻ tên đầu VĐV khi chạm cầu (`[Tên VĐV] · [LOẠI CÚ ĐÁNH]`); nâng cấp `SÂN 2D` mini trên video có vệt di chuyển từng VĐV + chấm cầu; giữ hiển thị thông báo + khung Sân 2D khi tua ra ngoài đoạn đã phân tích.
  - Dùng `buildPlayerColorMap` cấp 4 màu riêng biệt (`#2563EB`, `#F59E0B`, `#EC4899`, `#8B5CF6`) xuyên suốt trên Heatmap vị trí, Điểm rơi cầu (kèm mũi tên hướng cầu & vòng viền đỏ đánh dấu Smash), biểu đồ tốc độ, hồ sơ VĐV và Nhật ký chạm cầu có bộ lọc theo loại cú đánh (`#shots-list`).
- [x] **Kiểm chứng**:
  - `python -m schema.validate --export` (`OK`), `.\make.bat lint` (`exit 0`), `cd frontend && npm run typecheck && npm run build` (`0 errors`), `python scripts/pack_kaggle.py` (`458.2 KB`).
  - `python -m unittest discover -s tests -p "test_*.py" -v`: **48/48 tests OK** (`clip giả`), gồm 3 unit tests mới (`test_smash_velocity_surge_same_dy_and_no_dead_ball_parallax_spike`, `test_clear_net_and_drop_classification`, `test_closeup_cut_filter_and_unstuck_player_reassociation`).
  - `cd frontend && npm test` (`4/4 Node tests OK (clip giả)`), `node tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=393830`, kiểm tra `#shots-list` + bộ lọc cú đánh trên [`out/v6_workspace_390x844.png`](file:///d:/BadmintonTracking/out/v6_workspace_390x844.png) và [`out/v6_workspace_1440x900.png`](file:///d:/BadmintonTracking/out/v6_workspace_1440x900.png) `(clip giả)`), `node tests/verify_auto_calib_ui.mjs` (`AUTO_CALIB_UI_OK`), và `node tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3000` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED` `(clip giả)`).

## Nâng cấp v6.3: Trình phát kiểu YouTube kèm menu Cài đặt, Tên VĐV A1–B2, Ảnh thu nhỏ Lịch sử & Bỏ tính tỉ số
- [x] **Trình phát video & Menu Cài đặt kiểu YouTube (`frontend/src/components/VideoHudStage.tsx`, `frontend/src/lib/hudRenderer.ts`, `frontend/server.mjs`)**:
  - Đưa thanh điều khiển `#yt-controls-bar` phủ gradient tối ở cạnh dưới khung rạp hát `#stage-wrap` (gồm thanh tua `#timeline-slider` màu đỏ, nút Play/Pause, `-3s`/`+3s`, âm lượng `#btn-mute` + `#volume-slider`, đồng hồ thời gian + `#debug-frame`, quay chậm `0.35x`, nút tốc độ, bánh răng cài đặt `#btn-yt-settings` mở menu `#yt-settings-popover` chứa tốc độ `0.25x–1.5x` + bộ bật/tắt 6 lớp HUD `#layer-toggles`, và nút toàn màn hình `#btn-fullscreen`).
  - Nâng khoảng đệm dưới `bottomPad` trong [`hudRenderer.ts`](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts) để bảng `DI CHUYỂN & NĂNG LƯỢNG` và `SÂN 2D` không bị thanh tua đè lên.
  - Khắc phục điều kiện tranh chấp `pendingSeekSec` khi đổi `videoSrc` sang URL đã tải lên, và sửa xử lý HTTP `Range` trong [`server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs) (trả `416 Range Not Satisfiable` / hỗ trợ suffix range thay vì ném `ERR_OUT_OF_RANGE` khi kích thước file thay đổi).
- [x] **Tên người chơi mặc định `A1, A2, B1, B2` (`ai_core/players.py`, `fixtures/generate_mock.py`, `VideoHudStage.tsx`, `WorkspacePage.tsx`)**:
  - Đổi tên mặc định khi tự động khởi tạo / chấm chọn trên sân thành `["A1", "A2", "B1", "B2"]` (đánh đôi) và `["A1", "B1"]` (đánh đơn), kèm chuẩn hóa tên cũ (`normalizePlayerName`) khi nạp lại JSON cũ.
- [x] **Ảnh thu nhỏ video trong Lịch sử buổi tập (`backend/sessions.py`, `backend/app.py`, `frontend/server.mjs`, `frontend/src/pages/HistoryPage.tsx`, `frontend/src/lib/api.ts`)**:
  - Bổ sung `extract_video_thumbnail` & `ensure_thumbnail` trong [`backend/sessions.py`](file:///d:/BadmintonTracking/backend/sessions.py) trích xuất `thumb.jpg` (`480x270`, ưu tiên khung rõ sân không đen) khi lưu buổi (hoặc dựng ảnh sân mặc định nếu buổi test không kèm video).
  - Thêm endpoint `GET /api/sessions/{session_id}/thumb.jpg` trên cả FastAPI và `frontend/server.mjs`, hiển thị khung ảnh 16:9 kèm thời lượng trên mỗi thẻ ở [`HistoryPage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/HistoryPage.tsx).
- [x] **Loại bỏ hoàn toàn tính năng tính toán tỉ số (`hudRenderer.ts`, `VideoHudStage.tsx`, `WorkspacePage.tsx`, `GroupACharts.tsx`, `HistoryPage.tsx`, `ComparePage.tsx`, `ReportPage.tsx`, `backend/pdf_export.py`)**:
  - Gỡ bảng điểm `ĐỘI A — ĐỘI B` trên HUD, thanh nút `+A / 0 - 0 / +B`, biểu đồ diễn biến điểm và menu sửa tay thắng/lỗi; thay bằng thẻ **Tổng chạm cầu & Pha cầu**, **Biểu đồ tốc độ cầu theo từng cú đánh (km/h)** và danh sách chi tiết từng pha cầu kèm nút xem ngay.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `python scripts/pack_kaggle.py` (`463.2 KB`), `.\make.bat lint` (`exit 0`), `cd frontend && npm test` (`4/4 Node tests OK (clip giả)`).
  - `python -m unittest discover -s tests -p "test_*.py" -v`: **48/48 tests OK** (`clip giả`, gồm kiểm tra `GET /api/sessions/{id}/thumb.jpg` JPEG `%xff%xd8` trong `test_sessions_and_compare.py`).
  - `node frontend/tests/verify_m0.mjs`: `SYNC_OK: frame_idx=90`, `HUD_OK` (mở `#btn-yt-settings` bật/tắt lớp HUD và chụp `out/hud_390x844.png`, `(clip giả)`).
  - `node frontend/tests/verify_webapp_v6.mjs`: `WEBAPP_V6_OK: pdf_bytes=404672` (xác nhận `thumb.jpg` trên `HistoryPage`, `A1..B2`, `#yt-controls-bar`, không còn `#btn-score-a`/`#score-display`, và xuất A4 PDF `%PDF-`, `(clip giả)`).
  - `node frontend/tests/verify_auto_calib_ui.mjs` (`AUTO_CALIB_UI_OK (clip giả)`) và `node frontend/tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3005` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED`, `(clip thật - video mẫu reference_match.mp4)`).
  - Kiểm tra trực tiếp trên trình duyệt tại `http://127.0.0.1:3005/` (viewport `1280x840` & `390x844`) với `reference_match.mp4`: xác nhận thanh điều khiển `#yt-controls-bar` và menu `#yt-settings-popover` hiển thị vừa vặn không cắt mép trên cả video dọc ở desktop lẫn mobile `390x844`, gán đúng `A1, A2, B1, B2`, không còn phần tỉ số (`clip thật - video mẫu reference_match.mp4`).

## Nâng cấp v6.4: Đổi màu chủ đạo sang tông Đỏ BWF (`#DC2626`)
- [x] **Đồng bộ bảng màu đỏ BWF trên toàn bộ Web App & PDF**:
  - Chuyển màu thương hiệu chính từ xanh lá (`emerald`) sang đỏ BWF (`#DC2626` / `#B91C1C`) tại [`index.css`](file:///d:/BadmintonTracking/frontend/src/index.css), [`App.tsx`](file:///d:/BadmintonTracking/frontend/src/App.tsx), [`ui.tsx`](file:///d:/BadmintonTracking/frontend/src/components/ui.tsx), [`VideoHudStage.tsx`](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx), [`SetupPanel.tsx`](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [`WorkspacePage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx), [`GroupACharts.tsx`](file:///d:/BadmintonTracking/frontend/src/components/GroupACharts.tsx), [`GroupBCharts.tsx`](file:///d:/BadmintonTracking/frontend/src/components/GroupBCharts.tsx), [`HistoryPage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/HistoryPage.tsx), [`ComparePage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/ComparePage.tsx), [`ReportPage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/ReportPage.tsx) và [`backend/pdf_export.py`](file:///d:/BadmintonTracking/backend/pdf_export.py).
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `python scripts/pack_kaggle.py` (`463.3 KB`), `.\make.bat lint` (`exit 0`).
  - `node frontend/tests/verify_webapp_v6.mjs`: `WEBAPP_V6_OK: pdf_bytes=404670` (chụp [`out/v6_history_390x844.png`](file:///d:/BadmintonTracking/out/v6_history_390x844.png), [`out/v6_compare_1440x900.png`](file:///d:/BadmintonTracking/out/v6_compare_1440x900.png), [`out/v6_report_a4.png`](file:///d:/BadmintonTracking/out/v6_report_a4.png), `(clip giả)`).
  - `node frontend/tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3005`: `ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED` (chụp [`out/empty_initial_ui.png`](file:///d:/BadmintonTracking/out/empty_initial_ui.png) & [`out/after_auto_calib_ui.png`](file:///d:/BadmintonTracking/out/after_auto_calib_ui.png), `(clip thật - video mẫu reference_match.mp4)`).

## Nâng cấp v6.5: Khắc phục lỗi không tải được dữ liệu & HUD khi mở lại buổi tập từ Lịch sử
- [x] **Sửa lỗi tràn `maxBuffer` (1 MB) khi đọc `match.json` lớn (`frontend/server.mjs`)**:
  - Bổ sung `maxBuffer: 128 * 1024 * 1024` cho `spawnSync` trong `runSessionCli` và `runAutoSetupProbe`, đồng thời thêm `serveSessionMatchJson` đọc trực tiếp `match.json` khi chưa có chỉnh sửa thủ công (trước đây tệp `3.56 MB` của `sess_mwm795xn` làm tiến trình `spawnSync` bị ngắt `ENOBUFS` và trả `HTTP 404` khiến màn hình mở ra trống rỗng).
- [x] **Đồng bộ nạp calib, `start_frame` và ảnh thu nhỏ toàn cảnh (`WorkspacePage.tsx`, `VideoHudStage.tsx`, `App.tsx`, `backend/sessions.py`)**:
  - Nạp sẵn `calibPoints`, `assignedPlayers`, `title`, `edits` và đặt khung hình ban đầu theo `video.start_frame` khi mở buổi đã lưu từ trang Lịch sử; giữ nguyên tab thống kê sau khi lưu chỉnh sửa (`App.tsx`).
  - Thêm `_pick_thumbnail_frame` trong [`backend/sessions.py`](file:///d:/BadmintonTracking/backend/sessions.py) ưu tiên chọn khung hình pha Smash / giữa pha cầu làm `thumb.jpg` thay cho cảnh quay cận chuẩn bị giao cầu; dọn buổi test rỗng `sess_mwm6ujcj`.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `python scripts/pack_kaggle.py` (`463.7 KB`), `.\make.bat lint` (`exit 0`).
  - `GET http://127.0.0.1:3005/api/match?session=sess_mwm795xn`: trả `HTTP 200`, đủ `1800` khung hình, `40` cú chạm và `4` VĐV `['A1', 'A2', 'B1', 'B2']` `(clip thật không nhãn tay)`.
  - Kiểm thử trực tiếp trên trình duyệt từ `http://127.0.0.1:3005/?view=history` bấm **"Mở phân tích"** vào buổi `sess_mwm795xn`: tải đúng video `/api/sessions/sess_mwm795xn/video`, vẽ đồng bộ toàn bộ HUD (`A1–B2`, vòng chân, `134 km/h SMASH!`, `SÂN 2D`, bảng di chuyển) và hiển thị đủ biểu đồ (`40 chạm`, `4 Smash`, `206.97 m`), nhấp cú `#6` tua chính xác tới khung `275 (5.50s)` `(clip thật không nhãn tay)`.
  - `cd frontend && npm test` (`4/4 OK`), `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=404670`), `python -m unittest tests/test_sessions_and_compare.py -v` (`2/2 OK`, `(clip giả)`).

## Nâng cấp v6.6: Tách luồng chạy Python xử lý AI lên Kaggle GPU (Không phải chạy AI trên máy local)
- [x] **Đóng gói tự động toàn bộ mã nguồn v6.6 vào Notebook Kaggle ([generate_kaggle_notebook.py](file:///d:/BadmintonTracking/scripts/generate_kaggle_notebook.py), [kaggle_badminton_studio.ipynb](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb))**:
  - Nhúng trực tiếp gói nén [badminton_ai_kaggle.zip](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) (`469.3 KB`, `60` tệp gồm `ai_core/`, `backend/`, `frontend/dist/`, `frontend/server.mjs`, `schema/`, `config/`) vào Cell 3 của notebook (`631.4 KB`), cài Node.js 20 + FFmpeg + thư viện AI ở Cell 1, tải trọng số ở Cell 2 và mở Cloudflare Tunnel công khai `https://xxxx.trycloudflare.com` ở Cell 4.
- [x] **Proxy định tuyến tác vụ Python từ Web Local -> Kaggle GPU ([server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx), [api.ts](file:///d:/BadmintonTracking/frontend/src/lib/api.ts))**:
  - Thêm API `GET /api/kaggle-status` và `POST /api/kaggle-config` (lưu `out/kaggle_config.json`), kèm thẻ `#kaggle-connect-card` dán link Cloudflare và hộp chọn `"Chỉ chạy Python trên Kaggle (tắt local)"` (`require_remote`).
  - Khi đã kết nối URL Kaggle GPU: toàn bộ `/api/upload-video`, `/api/auto-setup`, `/api/process`, `/api/process-status` và `/api/cancel-process` tự động chuyển tiếp qua Kaggle GPU xử lý; kết quả `match.json` hoàn tất được tải về lưu cùng video & ảnh thu nhỏ vào lịch sử máy cá nhân (`out/storage/`). Khi bật `require_remote` mà chưa dán link Kaggle, máy chủ chặn chạy Python local và trả mã lỗi `422` hướng dẫn rõ ràng.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `.\make.bat lint` (`exit 0`), kiểm tra giải nén archive trong `kaggle_badminton_studio.ipynb` (`IPYNB_ARCHIVE_OK: files=60`).
  - `cd frontend && npm test`: **5/5** tests đạt `(clip giả)`, bao gồm bài kiểm thử mới [`kaggle_proxy.test.mjs`](file:///d:/BadmintonTracking/frontend/tests/kaggle_proxy.test.mjs) xác nhận chặn chạy local (`HTTP 422`) khi bật `require_remote`, chuyển tiếp `/api/upload-video`, `/api/process`, `/api/process-status` qua server Kaggle giả lập (`executed_on: "kaggle"`) và lưu buổi hoàn tất vào ổ lưu trữ cục bộ.
  - `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=404670`, `(clip giả)`) và kiểm tra trực tiếp trên trình duyệt tại `http://127.0.0.1:3005` (`1280x840`, `[final_step_81.png](file:///C:/Users/ADMIN/.gemini/antigravity/brain/6866a065-c55c-4c3c-bdab-cb7261f075da/browser_evidence/90bd1ad8-5b1c-4f83-add2-403a88a5f7a2/final_step_81.png)`): thẻ `#kaggle-connect-card` và nút gạt `"Chỉ chạy Python trên Kaggle"` hiển thị sạch, `0` lỗi console/network.

## Nâng cấp v6.7: Ước lượng thời gian chờ trực tiếp, Bỏ "Bắt đầu từ", Chuẩn hóa độ dài phân tích theo FPS & Tăng tốc Upload / Xử lý
- [x] **Loại bỏ "Bắt đầu từ", mặc định "Toàn bộ video" & tính đúng độ dài phân tích theo FPS thực (`SetupPanel.tsx`, `WorkspacePage.tsx`, `VideoHudStage.tsx`, `matchAnalytics.ts`)**:
  - Gỡ bỏ hoàn toàn hàng `"Bắt đầu từ"` (`#start-frame-mode`), luôn chạy phân tích từ khung `#0` (`start_frame: 0`).
  - Đổi bộ chọn `#max-frames-select` sang tính theo **giây thực** (`analysisDurationSec`: mặc định `0` = `"Toàn bộ video"`, và `15s`, `30s`, `60s`, `180s`), tự động nhân với `fps` thực của video (`max_frames = round(sec * fps)`, khắc phục lỗi trước đây gán cứng `1.800 khung` cho `"1 phút"` khiến video `50 fps` chỉ chạy được `36 giây`).
  - Hiển thị ước lượng thời gian chờ trực tiếp ở 3 giai đoạn: khi chọn cấu hình (`#analysis-eta-badge` + từng mục dropdown theo chế độ Kaggle GPU vs Máy cá nhân), trong lúc tải video & tự động canh sân (đếm ngược live từ tốc độ truyền + đồng hồ pha canh sân 250ms), và trong lúc đang phân tích AI (cập nhật mượt theo tiến độ thực tế trên nút `#btn-process` và `#upload-status`).
- [x] **Tăng tốc Upload, Tự động canh sân & Đường ống xử lý (`ai_core/video_norm.py`, `ai_core/court.py`, `ai_core/players.py`, `ai_core/shuttle.py`, `ai_core/pipeline.py`, `frontend/server.mjs`)**:
  - [`ai_core/video_norm.py`](file:///d:/BadmintonTracking/ai_core/video_norm.py): Đổi tệp tải lên H.264 hợp lệ bằng `os.replace` thay cho `shutil.copyfile` (loại bỏ sao chép đĩa dư thừa), và chuyển preset chuyển mã sang `-preset ultrafast -threads 0`.
  - [`ai_core/court.py`](file:///d:/BadmintonTracking/ai_core/court.py): Rút gọn danh sách lấy mẫu và bổ sung dừng sớm khi đạt đồng thuận 3 khung hình rõ sân (`score >= 0.48`, sai số `<= 35px`).
  - [`frontend/server.mjs`](file:///d:/BadmintonTracking/frontend/server.mjs): Dò người chơi khởi tạo trên 4 mốc cận khung tốt nhất `(0, 12, -12, 24)` ở `imgsz=640`, dừng ngay khi đủ `4` VĐV trên sân (đánh đôi) / `2` VĐV (đánh đơn); bỏ bước kiểm tra đọc video lặp lại; dùng `fs.renameSync` thay `copyFileSync` trước khi chuyển lên Kaggle.
  - [`ai_core/players.py`](file:///d:/BadmintonTracking/ai_core/players.py), [`ai_core/shuttle.py`](file:///d:/BadmintonTracking/ai_core/shuttle.py), [`ai_core/pipeline.py`](file:///d:/BadmintonTracking/ai_core/pipeline.py): Bật `half=True` (FP16) trên CUDA GPU và `imgsz=960` trên CPU cho YOLO Pose; gộp batch `4` cửa sổ 8-khung kèm `torch.amp.autocast("cuda", dtype=torch.float16)` cho TrackNetV3 (không giữ toàn bộ tensor trên RAM); đặt `--player-stride 0` tự động chọn bước nhảy theo FPS (`3` cho `>=45fps`, `2` cho `<45fps`). Đóng gói lại [`badminton_ai_kaggle.zip`](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) và [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb).
- [x] **Khắc phục triệt để lỗi Cloudflare Error 1016 khi kết nối Kaggle ([scripts/generate_kaggle_notebook.py](file:///d:/BadmintonTracking/scripts/generate_kaggle_notebook.py), [frontend/server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx))**:
  - Chuyển Kaggle Cell 1 & Cell 4 sang chạy `cloudflared` chính thức với giao thức `--protocol http2` (tránh rớt kết nối QUIC UDP trong container Kaggle), chờ `node` + xác minh link trả `HTTP 200` từ `/api/kaggle-status` trước khi in ra để copy (tránh truy cập sớm trước khi đồng bộ DNS gây lỗi 1016), và tự động dự phòng sang SSH Tunnel `localhost.run` (`https://*.lhr.life`) kèm tự động mở lại link nếu tunnel bị ngắt.
  - Bổ sung kiểm tra DNS đối chiếu `1.1.1.1` / `8.8.8.8` và tự thử lại trong `POST /api/kaggle-config` để báo rõ nguyên nhân lỗi `1016` / `ENOTFOUND`.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `cd frontend && npm test` (**5/5** tests OK `(clip giả)`), `.\make.bat lint` (`exit 0`), kiểm tra cú pháp Python 5 cell trong `kaggle_badminton_studio.ipynb` (`IPYNB_SYNTAX_OK, cells= 5`).
  - `python -m unittest discover -s tests -p "test_*.py" -v`: **48/48 tests OK** (`clip giả`, trước khi bổ sung logic xử lý 1016 ở `server.mjs`); sau khi cập nhật `server.mjs`, đã chạy `cd frontend && npm test` (**5/5 OK**), `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=404670`, `(clip giả)`) và kiểm thử `POST /api/kaggle-config` trả về `HTTP 422` chẩn đoán rõ lỗi 1016 với link đã ngắt.
  - `node frontend/tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3005` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED`, ảnh `out/after_auto_calib_ui.png`, `(clip thật - video mẫu reference_match.mp4)`), và kiểm tra trực tiếp trên trình duyệt tại `http://127.0.0.1:3005/` (`390x844`, `[final_step_87.png](file:///C:/Users/ADMIN/.gemini/antigravity/brain/6866a065-c55c-4c3c-bdab-cb7261f075da/browser_evidence/90bd1ad8-5b1c-4f83-add2-403a88a5f7a2/final_step_87.png)`).

## Nâng cấp v6.8: Khắc phục gốc lỗi chứng chỉ TLS Node (`--use-system-ca`), Upload chia mảnh 8 MB & Canh sân bất đồng bộ
- [x] **Sửa lỗi chứng chỉ HTTPS & chẩn đoán sai "DNS 1016" ([frontend/package.json](file:///d:/BadmintonTracking/frontend/package.json), [start.bat](file:///d:/BadmintonTracking/start.bat), [frontend/proxy_utils.mjs](file:///d:/BadmintonTracking/frontend/proxy_utils.mjs), [frontend/server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs))**:
  - Chạy `node --use-system-ca server.mjs` trong `npm run start`, `npm run dev` và `start.bat` để Node.js sử dụng kho chứng chỉ gốc của Windows, xử lý triệt để lỗi `UNABLE_TO_VERIFY_LEAF_SIGNATURE` khi máy có antivirus/proxy quét HTTPS.
  - Gỡ bỏ đoạn kiểm tra sai bằng `resolve4` trên bản ghi chỉ có IPv6 (`AAAA`); bổ sung `explainFetchError` phân biệt rõ lỗi chứng chỉ HTTPS (`--use-system-ca`), link chết (`ENOTFOUND`), quá thời gian (`ETIMEDOUT`) và lỗi `530 / 1016` thật sự.
- [x] **Tải video lớn (>8 MB) theo từng mảnh 8 MB & tự động canh sân bất đồng bộ ([frontend/server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx))**:
  - Thêm API `POST /api/upload-chunk`, `POST /api/upload-complete` (`HTTP 202`) và `GET /api/upload-status` chạy bằng `spawn` bất đồng bộ (hỗ trợ cả chạy cục bộ lẫn chuyển tiếp qua Kaggle GPU), tránh vượt giới hạn 100 MB và timeout 100 giây của Cloudflare Quick Tunnel.
  - Hiển thị rõ mã `HTTP status` + nội dung phản hồi thực tế khi có lỗi không phải JSON, tự bỏ khóa `require_remote` nếu chưa có link kết nối hợp lệ ([SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx)).
- [x] **Cập nhật Notebook Kaggle ([scripts/generate_kaggle_notebook.py](file:///d:/BadmintonTracking/scripts/generate_kaggle_notebook.py), [scripts/pack_kaggle.py](file:///d:/BadmintonTracking/scripts/pack_kaggle.py))**:
  - Bao gồm toàn bộ `frontend/*.mjs` (gồm `proxy_utils.mjs`) vào [`badminton_ai_kaggle.zip`](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) (`61` tệp, `477.4 KB`) và [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) (`649.3 KB`), bổ sung tuỳ chọn `CLOUDFLARE_TUNNEL_TOKEN` cố định và cảnh báo rõ link tạm sẽ mất khi tắt Cell 4.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `cd frontend && npm test` (**6/6** tests OK `(clip giả)`, gồm test chunked upload `upload-chunk` -> `upload-complete` -> `upload-status` và test `explainFetchError`), `.\make.bat lint` (`exit 0`), kiểm tra nén/cú pháp Python notebook (`PACK_AND_IPYNB_OK, files= 61 cells= 5`).
  - Thử kết nối thực tế từ server local chạy `--use-system-ca` tới link Kaggle đang sống `https://temp-scuba-socks-prostores.trycloudflare.com`: trả **`HTTP 200` (`connected: true`)** (khắc phục hoàn toàn `UNABLE_TO_VERIFY_LEAF_SIGNATURE`).
  - `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=405317`, `(clip giả)`) và `node frontend/tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3005` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED`, `(clip thật - video mẫu reference_match.mp4)`).

## Hotfix v6.8.1: Lỗi `'str' object has no attribute 'type'` ở bước theo dõi đường cầu trên Kaggle
- [x] **Nguyên nhân**: bản tối ưu v6.7 trong [`ai_core/shuttle.py`](file:///d:/BadmintonTracking/ai_core/shuttle.py) gọi `device.type` trong khi `load_tracknet_model` trả `device` là chuỗi (`"cuda"`/`"cpu"`). Lỗi chỉ xuất hiện khi chạy mô hình thật; test cũ dùng bộ dò giả nên không chạm tới nhánh này.
- [x] **Sửa**: dùng `is_cuda = str(device).startswith("cuda")`. Thêm test hồi quy `test_tracknet_sequence_batches_with_string_device` ([`tests/test_shuttle_tracker.py`](file:///d:/BadmintonTracking/tests/test_shuttle_tracker.py), mô hình giả + `device="cpu"` dạng chuỗi, 19 khung để kiểm tra phần đệm và batch lẻ).
- [x] **Kiểm chứng**: `.\make.bat lint` (`exit 0`), `python -m unittest tests.test_shuttle_tracker tests.test_pipeline_and_backend tests.test_m4_optimization` (`8/8 OK`, `clip giả`); đóng gói lại `badminton_ai_kaggle.zip` (`477.5 KB`) và `kaggle_badminton_studio.ipynb` (`649.4 KB`). **Chưa kiểm chứng trên GPU Kaggle thật** (cần chạy lại Cell 3–4 với bản mới).
- [ ] **Còn lại**: thời gian chạy trên video dài chưa được đo thực tế trên Kaggle; ước lượng `0.22 s/giây video` hiện là giả định, chưa phải số liệu đo.

## Nâng cấp v6.9: Truyền luồng TrackNetV3 (RAM cố định), Batch YOLO (`batch=16` GPU) + `cap.grab()` & Nén JSON trận dài
- [x] **Streaming TrackNetV3 RAM cố định dưới ~50 MB ([ai_core/shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py))**:
  - Loại bỏ bước giải mã dồn toàn bộ `resized_rgb` vào RAM trước khi chạy TrackNetV3 (trước đây chiếm ~13.7 GB RAM với video 17 phút / 31.074 khung hình). Tách hàm dùng chung `_run_tracknetv3_windows`; `track_shuttle_in_video` lấy mẫu nền tĩnh qua `<=32` mốc phân bố đều (~15 MB) rồi đọc và suy luận cuốn chiếu theo từng cụm nhỏ (`64` khung trên CUDA GPU / `16` khung trên CPU).
- [x] **Batch YOLO11n-Pose + `cap.grab()` bỏ qua giải mã khung nhảy bước ([ai_core/players.py](file:///d:/BadmintonTracking/ai_core/players.py), [ai_core/pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py))**:
  - Thêm `detect_players_yolo_batch` (chạy `batch=16` FP16 trên CUDA GPU / `batch=4` trên CPU) và cho `detect_players_yolo_frame` gọi lại helper dùng chung này.
  - Ở pass 1 của `run_pipeline` khi dùng YOLO thật: các khung bỏ qua theo bước nhảy chỉ gọi `cap.grab()` (không giải mã BGR), chỉ giải mã `cap.read()` tại khung lấy mẫu rồi đẩy cả batch qua GPU một lượt.
- [x] **Nén JSON nhỏ gọn cho trận dài & cô lập test cấu hình Kaggle ([ai_core/pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [frontend/server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [matchAnalytics.ts](file:///d:/BadmintonTracking/frontend/src/lib/matchAnalytics.ts), [verify_webapp_v6.mjs](file:///d:/BadmintonTracking/frontend/tests/verify_webapp_v6.mjs))**:
  - Xuất JSON không thụt lề (`separators=(",", ":")`) khi `total_frames > 500` ở CLI pipeline và `JSON.stringify` gọn ở `server.mjs`; điều chỉnh tốc độ ước lượng GPU từ `0.22` lên `0.38` s/giây video trong `estimateAnalysisWaitSec` (`~6 phút 37 giây` cho video 17 phút — vẫn là ước lượng tham khảo, chưa đo trên T4 GPU); cô lập `KAGGLE_CFG_PATH` trong `verify_webapp_v6.mjs`.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build` (`0 errors`), `cd frontend && npm test` (**6/6** tests OK `(clip giả)`), `.\make.bat lint` (`exit 0`), đóng gói lại [`badminton_ai_kaggle.zip`](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) (`478.5 KB`) và [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) (`650.8 KB`).
  - `python -m unittest discover -s tests -p "test_*.py" -v`: **51/51 tests OK** in `46.039s` (`clip giả`, gồm 2 unit tests mới: `test_track_shuttle_in_video_streaming_chunks_and_progress` và `test_detect_players_yolo_batch_parses_multi_frame_results`).
  - Smoke test với trọng số thật `weights/yolo11n-pose.pt` + `weights/tracknetv3.pt` trên `fixtures/reference/reference_match.mp4` (`max_frames=32`, `player_stride=0`): `REAL_SMOKE_OK: frames=32, shots=5, players=4, elapsed_cpu=9.68s` `(clip thật - video mẫu reference_match.mp4)`, hợp lệ qua `MatchDocument.model_validate`.
  - `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=404669`, `(clip giả)`) và `node frontend/tests/verify_empty_and_upload.mjs` trên `http://127.0.0.1:3005` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED`, `(clip thật - video mẫu reference_match.mp4)`). *(Thời gian thực tế trên GPU Kaggle cho video dài 17 phút chưa được đo trực tiếp; cần import lại [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) và chạy trên Kaggle T4 để đo thật.)*

## Nâng cấp v6.10: Tự động phân biệt Đánh đơn / Đánh đôi & Thiết kế lại giao diện SmashLog 4 màn hình
- [x] **Tự động nhận diện thể thức Đánh đơn (`1v1`, `5.18m × 13.4m`) hay Đánh đôi (`2v2`, `6.1m × 13.4m`) ([ai_core/players.py](file:///d:/BadmintonTracking/ai_core/players.py), [ai_core/court.py](file:///d:/BadmintonTracking/ai_core/court.py), [frontend/server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx))**:
  - Thêm `detect_match_mode_from_frames` trong [`ai_core/players.py`](file:///d:/BadmintonTracking/ai_core/players.py): lọc bỏ khung hình cận cảnh và khán giả ngoài biên sân, gom hộp trùng nhau (`< 0.65m`), rồi bầu chọn đánh đơn hay đánh đôi qua tối đa `6` khung hình lấy mẫu (`imgsz=640`).
  - Thêm `adapt_calib_points_for_singles` trong [`ai_core/court.py`](file:///d:/BadmintonTracking/ai_core/court.py): tự căn lại 6 điểm góc sân vào đường biên đơn `5.18m` (`x=0.46m / 5.64m` khi đủ vạch trắng bên trong hoặc quy đổi chiều rộng chuẩn `5.18m`).
  - `/api/upload-video`, `/api/upload-complete` và `/api/auto-setup` dùng `mode="auto"` theo mặc định; trên giao diện Bước 2 hỗ trợ chuyển tay `Đơn (1 vs 1)` ↔ `Đôi (2 vs 2)` đồng bộ lại tọa độ sân và danh sách VĐV (`A1/B1` hoặc `A1/A2/B1/B2`).
- [x] **Thiết kế lại toàn bộ giao diện theo 4 màn hình SmashLog (không tính điểm trận đấu, không thuật ngữ kỹ thuật) ([App.tsx](file:///d:/BadmintonTracking/frontend/src/App.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx), [SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [VideoHudStage.tsx](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx), [CourtHeatmapCanvas.tsx](file:///d:/BadmintonTracking/frontend/src/components/CourtHeatmapCanvas.tsx), [GroupACharts.tsx](file:///d:/BadmintonTracking/frontend/src/components/GroupACharts.tsx), [GroupBCharts.tsx](file:///d:/BadmintonTracking/frontend/src/components/GroupBCharts.tsx), [HistoryPage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/HistoryPage.tsx))**:
  - **Màn hình 1 (Tải lên)**: Header SmashLog đáp ứng 2 hàng sạch trên `390x844` (không tràn mép phải), thanh 3 bước, vùng kéo thả viền nét đứt, thẻ kết nối Kaggle GPU và tối đa **3 trận đấu gần đây** (không hiển thị tỷ số).
  - **Màn hình 2 (Thiết lập trận)**: Bố cục 2 cột `7/5` với sân video + HUD 6 điểm và 4 thẻ thông số video bên trái; cột phải có tên/ngày thi đấu, nút chọn `Đơn (1 vs 1)` / `Đôi (2 vs 2)` kèm nhãn `Tự động nhận diện`, danh sách VĐV Đội A/B, độ dài phân tích mặc định `Toàn bộ video` và nút `Lưu & xem kết quả phân tích`.
  - **Màn hình 3 (Kết quả phân tích)**: Thẻ tiêu đề trận không tỷ số, 5 KPI (`Tổng số Rally`, `Rally dài nhất`, `Tổng chạm cầu`, `Smash nhanh nhất`, `Tổng quãng đường`), bảng so sánh kỹ thuật Đỏ vs Xám, Heatmap sân xanh đậm `#063B27`, phân bố độ dài Rally, Key Moments bấm nhảy tới video, biểu đồ Recharts, hồ sơ VĐV và `#shots-list`.
  - **Màn hình 4 (Lịch sử trận đấu)**: Lưới 3 cột với ảnh thu nhỏ `16:9` (không tỷ số), tìm kiếm/lọc/so sánh, hộp `Smash Max` & `Tổng Rallies`, xuất PDF và thẻ nét đứt `+ Thêm trận đấu mới`.
- [x] **Kiểm chứng**:
  - `cd frontend && npm run typecheck && npm run build && npm test`: `0` lỗi TypeScript, build Vite `632ms`, **6/6 tests OK** `(clip giả)`.
  - `.\make.bat lint`: `exit 0`; `python -m unittest discover -s tests -p "test_*.py" -v`: **53/53 tests OK** in `50.637s` (`clip giả`, gồm 2 test mới `test_detect_match_mode_from_frames_singles_and_doubles` trong [`tests/test_players_tracker.py`](file:///d:/BadmintonTracking/tests/test_players_tracker.py) và `test_adapt_calib_points_for_singles_with_none_and_reference_frame` trong [`tests/test_court_calib.py`](file:///d:/BadmintonTracking/tests/test_court_calib.py)).
  - Kiểm tra `detect_match_mode_from_frames` trên `fixtures/reference/reference_match.mp4` `(clip thật - video mẫu reference_match.mp4)`: trả `mode='doubles'` (`singles_votes=0.0, doubles_votes=2.0, frames_evaluated=2`). *(Lưu ý: do bộ dữ liệu hiện tại chưa có `clip thật` đánh đơn gắn nhãn tay, nhánh tự động nhận diện đánh đơn mới được kiểm chứng qua `detect_match_mode_from_frames` trên dữ liệu giả lập + `adapt_calib_points_for_singles` với `synthetic_dev_02`.)*
  - Playwright E2E sau sửa cuối (`out/empty_initial_ui.png`, `out/v6_history_390x844.png`, `out/v6_workspace_390x844.png`, `out/v6_workspace_1440x900.png`, `out/v6_after_intro_upload_390x844.png`, `out/hud_390x844.png`): `verify_m0.mjs` (`SYNC_OK: frame_idx=90`), `verify_m1_ui.mjs` (`CALIB_UI_OK`, `ASSIGN_UI_OK`), `verify_m3_ui.mjs` (`SUMMARY_UI_OK`), `verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=433562`, `(clip giả)`), `verify_empty_and_upload.mjs` trên `http://127.0.0.1:3005` (`ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED`, `(clip thật - video mẫu reference_match.mp4)`), và kiểm tra trực tiếp trên trình duyệt cho thấy `0` lỗi console, `0` nút/nhãn tỷ số và `0` từ khóa kỹ thuật cấm.
  - Đóng gói lại [`badminton_ai_kaggle.zip`](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) (`495.7 KB`) và [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) (`673.7 KB`).
- [ ] **Còn lại**: Cần mở/import lại [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) trên Kaggle và thử upload một `clip thật` đánh đơn do người dùng cung cấp để xác nhận thực tế ngoài môi trường Kaggle T4.

## Nâng cấp v6.11: Tăng độ chính xác & độ tin cậy Tracking Đường cầu, Người chơi, Vận tốc thật & Nhận diện cú Smash
- [x] **Theo dõi đường cầu ([ai_core/shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py))**:
  - Chuyển cửa sổ suy luận TrackNetV3 từ bước `8` rời rạc sang **cửa sổ trượt gối đầu bước `6` (chồng lấn `2` khung hình)** kết hợp trung bình heatmap, lọc biên trần nhà/bảng điểm (`peak < 0.62`), trọng tâm sub-pixel theo xác suất và bộ dự báo vận tốc hằng số giữ hướng tối đa `4` khung bị khuất.
  - Nâng cấp `clean_shuttle_trajectory` (kích hoạt các bộ lọc clip dài khi `n > 90`, ngưỡng bước nhảy chuẩn hóa theo đường chéo khung hình & FPS): khử khóa cầu tĩnh (cầu chết/giày trắng), lọc nhiễu nhảy cóc 1–2 khung liên tiếp, và nội suy Hermite bậc ba có xét chiều vận tốc kèm chặn bắc cầu teleport.
- [x] **Nhận diện & bám dấu người chơi + Tính quãng đường/vận tốc trung thực ([ai_core/players.py](file:///d:/BadmintonTracking/ai_core/players.py), [ai_core/pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [ai_core/metrics.py](file:///d:/BadmintonTracking/ai_core/metrics.py), [scripts/generate_kaggle_notebook.py](file:///d:/BadmintonTracking/scripts/generate_kaggle_notebook.py))**:
  - Sửa lỗi giảm độ phân giải khiến mất VĐV sân xa trên video `480p`–`720p` (`max(vw, vh) >= 480` dùng `imgsz=1280` GPU / `960` CPU với `conf=0.14`, lọc biên theo từng vùng trong/ngoài sân); trích xuất **cả 2 cổ tay** (`select_wrist_points`) và **độ cao vai** (`select_shoulder_y`); ưu tiên `yolo11s-pose.pt` trên GPU Kaggle (`Cell 2` tải sẵn cùng `yolo11n-pose.pt`).
  - Nâng cấp đặc trưng màu áo HSV định hướng theo keypoint vai–hông (`11` chiều) và tối ưu ghép ID toàn cục bằng **thuật toán Hungarian (`scipy.optimize.linear_sum_assignment`)** + dự báo vị trí theo vận tốc tắt dần; thay bước nhảy bậc thang giữa các keyframe trong `pipeline.py` bằng nội suy tuyến tính mượt `_interpolate_assigned_tracks`.
  - Loại bỏ kẹt vận tốc giả `6.8 m/s` trong [`ai_core/metrics.py`](file:///d:/BadmintonTracking/ai_core/metrics.py): khử nhiễu nhảy đơn khung trước khi làm mượt, không cộng dồn quãng đường/tốc độ đỉnh qua khoảng mất dấu `> 0.60s`, và tính tốc độ trên cửa sổ bền vững `0.30s`.
- [x] **Nhận diện cú đánh, định vị đỉnh va chạm Smash & Tốc độ cầu ([ai_core/shots.py](file:///d:/BadmintonTracking/ai_core/shots.py))**:
  - Bổ sung điểm chạm overhead (`y1 - 0.15 * bh` giới hạn trong tầm vươn thực tế `>= y1 - 0.55 * bh`) cùng cả hai cổ tay; dùng **NMS cục bộ theo gia tốc đỉnh 1-khung** để bắt đúng khung chạm vợt thay vì sớm 2–3 khung; lọc đỉnh rơi tự do do trọng lực; bắt buộc luân phiên đội A/B trong cùng pha cầu (`n > 90`) kèm tách pha cầu mới khi khoảng lặng `> 3.2s`.
  - Dùng **trung vị** vận tốc cục bộ (loại bỏ bước nhảy teleport và sai số thị sai homography sát biên xa), chuẩn hóa phân loại `Smash` / `Clear` / `Lift` theo chiều cao khung hình `frame_h`, và không gán nhầm pha vào khung giữa trận trên cao thành `"Serve"`.
- [x] **Kiểm chứng**:
  - Unit tests & Lint (`clip giả`): bổ sung test hồi quy vào [`test_shuttle_tracker.py`](file:///d:/BadmintonTracking/tests/test_shuttle_tracker.py), [`test_player_assignment.py`](file:///d:/BadmintonTracking/tests/test_player_assignment.py), [`test_metrics.py`](file:///d:/BadmintonTracking/tests/test_metrics.py) và [`test_shots_detector.py`](file:///d:/BadmintonTracking/tests/test_shots_detector.py); chạy lại `.\make.bat lint`, toàn bộ `57/57` Python unit/UI tests, `6/6` Node test và `verify_webapp_v6.mjs` đều đạt sau chỉnh sửa cuối.
  - Benchmark trực tiếp **BEFORE vs AFTER** trên video thật `(clip thật)` (không ghi đè `out/storage/`):
    - Trên `out/uploaded_input.mp4` (`854×480`, `25fps`, `sess_mwmy9jhn`):
      - **BEFORE** (toàn trận `21.954` khung): `big_steps(>60px)=845`, `static_runs=40`, `bbox_cov` sân xa `p3=6.3%`, `p4=24.9%`, `p2=21.6%`, tất cả VĐV kẹt `max_speed_mps=6.8`, đánh sai đội liên tiếp `same_team_consec=312/578 (54.0%)`, tốc độ ảo `Clear=369.2 km/h` tại `f=1191`.
      - **AFTER** (`[0:300]` & `[1150:1270]` quanh `f=1191`): `shuttle_vis=262/300 (87.3%)` & `120/120 (100.0%)`, **`static_runs=0`**, **`big_steps(>60px)=2` và `0`**; độ phủ VĐV tăng lên **`p1=87.3%, p2=87.3%, p3=66.7%, p4=68.7%`** (`[0:300]`) và **`p2=96.7%, p3=93.3%, p4=90.0%`** (`[1150:1270]`); vận tốc thực tế **`max_v_mps = {p1: 2.98, p2: 4.78, p3: 4.43, p4: 8.5}` / `{6.15, 5.17, 6.54, 2.46}`** (hết kẹt `6.8 m/s`); **`same_team_consec=0/6` và `0/4` (0%)**; **hết hoàn toàn cú Clear ảo `369 km/h`** (đỉnh tốc độ hợp lệ tại `[1150:1270]` là `107.2 km/h`).
    - Trên `fixtures/reference/reference_match.mp4` (`480×1040`, `30fps`, `180` khung đầu `(clip thật)`): `shuttle_vis=158/180 (87.8%)`, `static_runs=0`, `same_team_consec=0/1`, `p1=94.4%, p3=98.9%, p4=91.1%` (hết đỉnh tốc độ ảo `250–274 km/h`). *(Ghi chú: do video mẫu `reference_match.mp4` là clip ngắn đã gắn HUD gốc đè sẵn, `p1` ở vùng góc đáy đứng yên tương đối trong 6s đầu và `p2` bị che khuất sau đồng đội/overlay.)*
  - Đóng gói lại [`badminton_ai_kaggle.zip`](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) và [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb).
- [ ] **Còn lại**: Import lại [`kaggle_badminton_studio.ipynb`](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) lên Kaggle (Cell 2 tải thêm `yolo11s-pose.pt` chạy GPU) để tận dụng bộ tracking nâng cấp trên các video trận mới.

## Rà soát bám người, bám cầu và upload

- [x] Ghi nhận rủi ro gán tên sai frame, lệch tệp phát và tệp phân tích qua Kaggle, hiệu chỉnh sân thiếu xác nhận và phép đo tracking chưa đối chiếu được danh tính. Lập [kế hoạch](../tasks/plan.md) và [checklist triển khai](../tasks/todo.md) cho đường chạy local/Kaggle.
- [x] **Kiểm chứng**. `make.bat lint` qua. SHA-256 của `yolo11n-pose.pt` và `tracknetv3.pt` khớp manifest local. `python -m eval.run --split dev` báo `BLOCKED` (clip thật thiếu tệp/nhãn). Các test logic ghép người và test cầu chạy qua (clip giả/dữ liệu giả lập), có cảnh báo tương thích PyTorch/NumPy. Test HUD và proxy (clip giả) chưa chạy được do kết nối loopback trong sandbox trả `EACCES`.
- [ ] **Còn lại**. Cần clip thật người dùng đã test, mốc lỗi và môi trường chạy để tái hiện. Cần nhãn tay dev/test để chọn model, nghiệm thu độ chính xác và đo lại sau khi sửa upload. Ghi câu hỏi đầu vào trong [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md).

## Cập nhật gán VĐV và đường upload Node/Kaggle

- [x] **Gán VĐV ở đúng frame**. Auto-setup dùng cấu hình đầu vào YOLO giống bước phân tích và trả riêng frame dùng gán tên. Pipeline luôn lấy frame đó kể cả khi nằm giữa hai bước stride, rồi ghép ID xuôi và ngược. Web giữ mốc cho các điểm chấm tay, chỉ hiện điểm VĐV ở mốc đó và yêu cầu chấm sân nếu auto-setup thiếu tín hiệu.
  - **Kiểm chứng**. Test đồng đội đổi chỗ, test frame gán nằm giữa các frame lấy mẫu và Playwright xác nhận payload tách frame gán khỏi điểm bắt đầu. [Ảnh Playwright 390×844 (clip giả)](../out/player_anchor_390x844.png).
- [x] **Phát đúng bản đã phân tích**. Upload qua Kaggle chỉ công bố bản local sau khi chuẩn bị xong. Khi Kaggle chuyển mã, Node nhận bản đó theo luồng. Bản chuẩn bị lỗi giữ lại bản đã công bố trước. API đối chiếu phiên bản video và từ chối yêu cầu dùng bản cũ hoặc thiếu video. Đường Node tiếp tục chạy một video đang hoạt động tại một thời điểm.
  - **Kiểm chứng**. `npm test` qua đủ 6 test (clip giả). Proxy localhost kiểm byte bản chuyển mã, lỗi tải lại bản chuyển mã, yêu cầu cùng lúc, thiếu mảnh và phiên bản cũ. Notebook Kaggle đã đóng gói lại. Archive nhúng khớp mã nguồn và bản build.
- [x] **Giảm công việc chặn upload**. Node đọc video từ đĩa theo luồng khi chuyển sang Kaggle và đưa probe vào tiến trình bất đồng bộ. Thêm kiểm tổng dung lượng khi ghép mảnh, giới hạn thời lượng cho đường nhanh H.264 và timeout khi chờ xử lý. Dùng UTF-8 khi lưu phiên có tên tiếng Việt.
  - **Kiểm chứng**. `make.bat test` qua 60 test (clip giả và kiểm tra kỹ thuật trên clip thật tham chiếu), gồm hồi quy giới hạn thời lượng H.264 (clip thật tham chiếu). `make.bat lint`, `npm run typecheck` và `npm run build` qua. Có cảnh báo tương thích PyTorch/NumPy khi tải trọng số local.
- [ ] **Còn lại**. Cần xác nhận trên GPU Kaggle thật và clip gốc có lỗi, thêm phép đo đối chiếu nhãn tay trước khi chọn model/tham số đường cầu. Resume upload, ánh xạ timestamp cho video VFR và benchmark thời gian chờ vẫn nằm trong [checklist](../tasks/todo.md).

## Khởi động bản local

- Đã khởi động lại SmashLog tại `http://127.0.0.1:3000` và FastAPI tại `http://127.0.0.1:8000` ngày 21/11/2026. Có thể mở kết quả đã lưu ở `/?tab=summary&load=last`.
- **Kiểm chứng**. Trang React, tệp JavaScript của bản build, OpenAPI và endpoint kết quả gần nhất đều phản hồi thành công qua localhost.

## Chạy worker trên Kaggle

- Đã nhập notebook bản cập nhật ở chế độ riêng tư, bật GPU Tesla T4 và kết nối SmashLog local với tunnel tạm của phiên đang chạy.
- **Kiểm chứng**. Notebook báo CUDA khả dụng và worker sẵn sàng. SmashLog xác nhận kết nối tới link mới và định tuyến xử lý Python sang Kaggle. Còn bước phân tích clip thật để đánh giá tracking.

## Dò lại trong đoạn phân tích và thu gọn trạng thái

- [x] **Chặn sai mốc trước khi chạy AI**. Giao diện và API so mốc gán VĐV với khoảng phân tích. CLI kiểm tra lại theo số frame của video trước khi nạp model. Nút **Dò lại trong đoạn** tìm mốc mới trong khoảng đang chọn.
  - **Kiểm chứng**. Test biên đầu/cuối đoạn (clip giả) xác nhận yêu cầu sai mốc trả lỗi trước khi gọi Kaggle hoặc nạp model. Web local đã khởi động lại và trả thông báo ngắn với yêu cầu sai mốc.
- [x] **Dò sân theo phạm vi và tái dùng frame**. Ưu tiên tìm đồng thuận ở các mốc đầu, sau đó mới tìm xa hơn. Giữ lại ảnh tốt nhất để tránh giải mã lặp, bỏ lượt dò VĐV khi sân chưa rõ và bỏ lô thử xa nếu thể thức đã chọn và đã thấy đủ người ở cả hai nửa sân.
  - **Kiểm chứng**. Trên clip thật đang thử, lượt dò cũ chọn frame `16829`. Giới hạn ở `3 phút đầu` cho khung sân và mốc VĐV tại frame `90`, trả `4` ứng viên VĐV sau khoảng `6,7 giây` trên máy local (clip thật, kiểm tra kỹ thuật, chưa có nhãn tay). Trung vị bước dò hình học toàn clip từ `0,413 s` xuống `0,391 s` (clip thật, đo local).
- [x] **Một vùng cho tiến độ và lỗi**. Bỏ spinner trùng, thời gian chờ giả lập và phần trăm trong nút. Hiển thị lỗi ngắn theo cách xử lý, giữ chẩn đoán kỹ thuật trong log máy chủ. Đọc tiến độ worker theo dòng để tránh quét lại toàn bộ log.
  - **Kiểm chứng**. `make.bat test` qua `62` test (clip giả và kiểm tra kỹ thuật clip thật), `npm test` qua `8` test (clip giả), lint, typecheck và build đều qua. [Ảnh lỗi sai mốc](../out/workflow_range_390x844.png) và [ảnh một chỉ báo tiến độ](../out/workflow_loading_390x844.png) ở `390×844` (clip giả).
- [ ] **Còn lại**. Đã đóng gói notebook Kaggle mới và đối chiếu archive với mã nguồn. Cần đo thời gian xử lý trọn đoạn với clip thật có nhãn tay.

## Áp dụng bản sửa lên Kaggle

- [x] Đã nhập archive cập nhật vào notebook riêng tư đang dùng, chạy lại trên Tesla T4 và lưu tunnel mới trong SmashLog.
- **Kiểm chứng**. Notebook báo CUDA khả dụng và tải xong mã nguồn. SmashLog xác nhận kết nối tới worker mới. Gọi trực tiếp API Kaggle với mốc ngoài đoạn trả HTTP `422` và thông báo ngắn trước khi chạy AI (dữ liệu giả lập, chỉ gửi metadata).
- [ ] **Còn lại**. Đo thời gian và kiểm tra tracking toàn đoạn trên clip thật có nhãn tay.

## Mũi tên VĐV, nhật ký cạnh video và rà soát Smash

- [x] **HUD và nhật ký**. Gắn mũi tên và tên theo bbox của VĐV, tách nhãn khi các VĐV đứng sát nhau. Nhật ký nằm cạnh video trên desktop và ngay dưới trên điện thoại. Lọc theo loại cú và bấm để tua theo thời gian của video gốc. Nhật ký và thống kê dùng cùng nhãn từ JSON, hiển thị **Chưa phân loại** khi thiếu nhãn. Hỗ trợ mở kết quả phân tích gần nhất qua tham số `load=last`.
  - **Kiểm chứng**. Typecheck, build, lint và test Node qua. Playwright kiểm vị trí nhật ký, tua đúng frame và xác nhận bản ghi thiếu loại không được cộng vào tổng Smash. [HUD](../out/hud_390x844.png) và [nhật ký trên desktop](../out/shot_journal_1440x900.png) (clip giả). Trên video đang phân tích, bấm dòng `3:27,8` tua về `3:27,76` và hiển thị mũi tên [trong ảnh Playwright 390×844](../out/smash_review_ui_390x844.png) (clip thật).
- [x] **Cài đặt xử lý**. Đưa cấu hình Kaggle vào một mục có thể mở khi cần. Tài liệu trình bày phương án địa chỉ cố định với Cloudflare Access và cách xác minh luồng cấp phiên GPU qua API Kaggle. Đã đóng gói lại notebook. [Ảnh cài đặt Playwright (clip giả)](../out/processing_settings_390x844.png) · [Phương án tích hợp](KAGGLE_INTEGRATION.md).
- [ ] **Nhận diện Smash**. Kết quả hiện có ghi Clear trong đoạn `3:26–3:30` (clip thật). Tái phân tích cục bộ `150` frame (clip thật) cũng bỏ qua điểm chạm quanh `3:27,56` (clip thật). Cầu còn được theo dõi khi lao xuống, đồng thời một VĐV sân xa mất bbox. Kết quả JSON qua kiểm tra schema.
  - **Còn lại**. Cần xác nhận mốc chạm và VĐV thực hiện trên clip thật để đo lỗi phát hiện điểm chạm và kiểm lại phân loại. Tích hợp cấp phiên GPU và hostname cố định chưa triển khai.

## Rà soát bản quay màn hình và kế hoạch sửa tracking

- Đã đối chiếu bản ghi với dữ liệu phiên đang xem và lập [kế hoạch sửa tracking, vòng chân và cú đánh](KE_HOACH_SUA_TRACKING.md).
- **Kiểm chứng**. Trong đoạn 0:16–1:14 (clip thật), JSON có 47 cú, 34 Clear và một Smash (clip thật). Đã đối chiếu tọa độ chân với tâm vòng chiếu lại và kiểm frame chuyển sang cận cảnh (clip thật). Cần nhãn tay để đo độ chính xác và chọn thay đổi thuật toán.

## Sửa phép đo và cách đọc độ tin cậy

- HUD và thống kê dùng dữ liệu theo từng chỉ số. Trên phiên đã lưu, 582/601 sự kiện có cả dấu cầu và khung VĐV ở frame ghi chạm, 72% mẫu VĐV/frame có cả khung người và tọa độ sân (clip thật). Các tỷ lệ mô tả độ phủ. Nhãn rally và loại cú thể hiện nguồn AI. [Ảnh kiểm tra Playwright 390×844 (clip thật)](../out/measurement_quality_390x844.png).
- Tốc độ cầu ước tính từ dịch chuyển quan sát được sau cú đánh và thời gian giữa các frame. Bỏ hệ số nhân theo trục dọc và bỏ ước tính chỉ dựa vào khoảng cách giữa hai VĐV. Đã sửa chuẩn hóa vận tốc ảnh theo FPS và dấu mẫu số phép chiếu sân.
- Tách các điểm chạm đối diện đủ bằng chứng khi hai cửa sổ quan sát không chồng nhau. Bỏ việc tạo cú chạm cho đoạn chỉ thấy cầu. Chuyển động chạy đều không bị kẹp tốc độ và bước nhảy vị trí giữa hai đoạn chậm được ngắt trước khi cộng quãng đường. Khi lấy mẫu thưa, đo cả frame cuối. Vòng chân dùng điểm chân trên ảnh và ẩn khi mất khung người.
- **Kiểm chứng**. Kiểm tra hồi quy quỹ đạo có vận tốc biết trước, mất dấu, bước nhảy ID và cú trả nhanh (clip giả). Trên đoạn 150 frame của video đang xem (clip thật), bản phân tích ghi Smash ở 3:29,68 và cú trả ở 3:29,92. Còn bỏ sót quanh 3:27,56 (clip thật). Chưa có nhãn tay hoặc số đo vận tốc độc lập để nghiệm thu sai số tuyệt đối. [Ảnh phát lại (clip thật)](../out/measurement_smash_390x844.png).
- **Kiểm chứng bản cuối**. Bộ test dự án qua 67 bài (clip giả và kiểm kỹ thuật clip thật), frontend qua 9 bài (clip giả). Typecheck, build và lint qua. Phiên local `sess_mwq3mbcz` chứa kết quả chạy lại đoạn 6 giây (clip thật). Đã đóng gói notebook cập nhật.

## Rà soát phạm vi booking và check-in/check-out

- **Kiểm chứng**. Đã đối chiếu các route FastAPI, bộ xử lý HTTP của frontend, điều hướng React và tìm trong mã nguồn, fixtures, tests trên nhánh `main`. Các phiên lưu trữ và dữ liệu mẫu tìm thấy thuộc chức năng phân tích trận cầu lông. Chưa tìm thấy API, màn hình, dữ liệu mẫu hay bài test cho nghiệp vụ đặt sân, nhận sân và trả sân.
- **Còn lại**. Cần xác định repo, thư mục hoặc nhánh chứa tính năng booking để kiểm tra bảo mật, tính nhất quán trạng thái và giao diện khi chạy.

## Nâng cấp Web App SmashLog trọn vẹn 4 giai đoạn (UI/UX, AI Worker sẵn cấu hình, Xuất video HUD & Theo dõi đổi sân)

- [x] **Giai đoạn 1 — Giao diện, biểu tượng cầu lông và ngôn ngữ tiếng Việt thống nhất (`frontend/src/`)**:
  - Thêm bộ biểu tượng SVG cầu lông chuyên biệt trong [`BadmintonIcons.tsx`](file:///d:/BadmintonTracking/frontend/src/components/BadmintonIcons.tsx) và từ điển thuật ngữ cầu lông thống nhất trong [`domainCopy.ts`](file:///d:/BadmintonTracking/frontend/src/lib/domainCopy.ts).
  - Gỡ bỏ các chi tiết kỹ thuật dư thừa (thẻ `Kaggle GPU`, chỉ số frame `#debug-frame`, huy hiệu độ tin cậy, nhãn `Nhóm A/B`, `fps`, `CourtVision`), gom điều hướng về 3 tab + nút `+ Trận mới`, đồng bộ màu đội (`#DC2626` / `#334155`), sửa đơn vị vận tốc `m/s` và chuẩn hóa mốc thời gian `mm:ss`.
- [x] **Giai đoạn 2 — Cấu hình AI Worker sẵn phía máy chủ & Hàng đợi nhiều phiên (`frontend/aiWorkerClient.mjs`, `frontend/server.mjs`, `deploy/modal_worker.py`, `Dockerfile`, `docker-compose.yml`)**:
  - Đọc cấu hình AI worker từ biến môi trường (`AI_WORKER_MODE`, `AI_WORKER_URL`, `AI_WORKER_TOKEN`, `AI_WORKER_CF_ACCESS_*`) và vô hiệu hóa việc dán link Kaggle công khai (`HTTP 410` cho `POST /api/kaggle-config`).
  - Cô lập video tạm theo từng `draft_id` (`out/drafts/<draft_id>/input.mp4`) và thêm hàng đợi FIFO xử lý song song theo `AI_MAX_CONCURRENT_JOBS`.
  - Bổ sung worker GPU Modal L4 (`deploy/modal_worker.py`) và Docker build đa tầng (`Dockerfile`, `docker-compose.yml`).
- [x] **Giai đoạn 3 — Xuất và tải video đã ghép lớp HUD (`frontend/scripts/export_hud_video.mjs`, `ai_core/export_hud_video.py`, `frontend/server.mjs`)**:
  - Dùng chung [`hudRenderer.ts`](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts) đóng gói sang `dist/hudRenderer.mjs` với `@napi-rs/canvas` và FFmpeg `libx264`/`yuv420p` để xuất file MP4 có âm thanh gốc đồng bộ từng khung từ `start_frame`.
  - Bổ sung nút `#btn-download-video` (`Tải video`) trong [`WorkspacePage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx) và [`HistoryPage.tsx`](file:///d:/BadmintonTracking/frontend/src/pages/HistoryPage.tsx).
- [x] **Giai đoạn 4 — Theo dõi đổi sân, tái nhận diện VĐV đa vùng và sửa phân loại Smash gần-xa (`ai_core/players.py`, `ai_core/shots.py`, `ai_core/shuttle.py`, `ai_core/pipeline.py`, `frontend/src/lib/projection.ts`, `frontend/src/lib/hudRenderer.ts`)**:
  - Bổ sung trích xuất đặc trưng màu sắc theo 3 vùng áo/quần/giày (`extract_player_appearance`), tách neo khởi tạo bất biến và bộ sưu tập theo nửa sân để phân biệt đồng đội mặc áo giống nhau nhưng khác quần/giày.
  - Gỡ bỏ khóa cứng nửa sân `Y < 6.1` / `Y > 7.3`; hỗ trợ đi bộ liên tục qua đường lưới `Y = 6.7` và kiểm định giả thuyết đổi sân toàn cục `H0/H1` sau đoạn cắt/khuất góc nhìn để vòng màu dưới chân bám đúng cùng một người khi đổi sân.
  - Sửa đánh giá độ vồng theo dây cung (`chord_rise`) và điều kiện `fast_near_attack` cho cú đập cầu từ sân gần sang sân xa; tính nền tĩnh TrackNet theo từng phân đoạn khi có đoạn cắt cảnh; giữ vòng màu dưới chân hiển thị liên tục khi mắt cá bị che khuất tạm thời nếu vẫn còn khung người và tọa độ sân.
- **Kiểm chứng**:
  - Frontend: `cd frontend; npm run typecheck; npm run build; npm test` qua `10/10` test Node (`clip giả` / dữ liệu tổng hợp), kiểm tra file MP4 xuất ra bằng `ffprobe` (`h264`, `yuv420p`, đủ `450` khung hình).
  - Playwright UI: `verify_m0.mjs`, `verify_m1_ui.mjs`, `verify_m3_ui.mjs`, `verify_auto_calib_ui.mjs`, `verify_webapp_v6.mjs` đều qua (`clip giả`), chụp ảnh [390x844](../out/v6_workspace_390x844.png) và [1440x900](../out/v6_workspace_1440x900.png), PDF xuất `376660` byte.
  - Python: `.\make.bat lint` (`exit 0`), `.\make.bat test` qua `72/72` test (`clip giả` và kiểm tra kỹ thuật).
  - Cổng nghiệm thu `real` trong `python -m eval.run --split dev` vẫn ở trạng thái `BLOCKED` do chưa có 5 clip thật không HUD (`real_dev_01..03`, `real_test_01..02`) và nhãn tay.

## Bỏ tùy chọn độ dài phân tích và đồng bộ giới hạn video tối đa 15 phút (kèm 300 MB)

- [x] **Mặc định phân tích toàn bộ video, bỏ chọn độ dài trên giao diện ([SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx))**:
  - Gỡ bỏ hoàn toàn mục `TÙY CHỌN PHÂN TÍCH` / `#max-frames-select` trên giao diện thiết lập; `handleAutoDetect` và `handleStartProcess` luôn truyền `max_frames: 0` và `start_frame: 0` để xử lý toàn bộ video.
- [x] **Thống nhất giới hạn thời lượng tối đa 15 phút (`900s`) và dung lượng `300 MB` ([workflow.mjs](file:///d:/BadmintonTracking/frontend/workflow.mjs), [workflow.d.mts](file:///d:/BadmintonTracking/frontend/workflow.d.mts), [VideoHudStage.tsx](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx), [server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [video_norm.py](file:///d:/BadmintonTracking/ai_core/video_norm.py), [app.py](file:///d:/BadmintonTracking/backend/app.py))**:
  - Bổ sung `readLocalVideoDurationSec` kiểm tra metadata thời lượng phía trình duyệt trước khi upload để từ chối ngay video dài quá 15 phút mà không đẩy lên máy chủ; hiển thị chú thích `Tối đa 15 phút và 300 MB` ở màn hình tải video.
  - Đồng bộ `DEFAULT_MAX_DURATION_SEC = 900.0` trong `ai_core/video_norm.py`, `MAX_DURATION_SEC = 900.0` trong `backend/app.py` (kèm `MAX_UPLOAD_MB = 300.0`) và `MAX_VIDEO_DURATION_SEC` / `MAX_UPLOAD_BYTES` trong `frontend/server.mjs`.
- [x] **Kiểm chứng**:
  - Frontend: `cd frontend; npm run typecheck; npm run build; npm test` đạt `0` lỗi TypeScript, build Vite + esbuild thành công và `11/11` test Node qua (`clip giả`).
  - Playwright UI (`390x844`): `node frontend/tests/verify_m1_ui.mjs` (`CALIB_UI_OK`, `ASSIGN_UI_OK`, `PLAYER_ANCHOR_OK`, xác nhận không còn `#max-frames-select`, `max_frames=0`, chặn video >15 phút ở cả client và server, ảnh `out/upload_duration_limit_390x844.png`, `out/workflow_loading_390x844.png`, `(clip giả)`) và `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=376660`, `(clip giả)`).
  - Python: `.\make.bat lint` (`exit 0`) và `.\make.bat test` đạt `72/72` test (`clip giả` và kiểm tra kỹ thuật).

## Nâng cao độ chính xác tự động dò khung sân ([court.py](file:///d:/BadmintonTracking/ai_core/court.py), [server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [test_court_calib.py](file:///d:/BadmintonTracking/tests/test_court_calib.py))

- [x] **Sửa lỗi tính diện tích đa giác, gom cụm đường thẳng và chấm điểm vạch sân BWF**:
  - Sửa thứ tự 4 đỉnh từ chéo cánh bướm sang thuận chiều kim đồng hồ `[FL, FR, NR, NL]` kèm kiểm tra `cv2.isContourConvex` trong `score_court_corners` (trước đây khiến khung sân đối xứng chuẩn bị loại `-1.0`).
  - Thay gom cụm nối dây `_cluster_lines_by_intercept` bằng gom cụm theo trung bình có trọng số độ dài và khớp `cv2.fitLine` chuẩn Huber theo tỷ lệ chiều dài; mở rộng tập vạch kiểm tra đầy đủ đường biên, vạch giao cầu đôi `0.76m / 12.64m`, vạch hành lang đơn/đôi `0.46m`, vạch giao cầu gần `4.72m / 8.68m` và thưởng độ phủ vạch.
  - Thêm `MORPH_OPEN` (`9x9`) trước `MORPH_CLOSE` trong `_extract_court_mat_masks` để tách mặt thảm khỏi ánh phản chiếu/áp phích tường, dùng `score_wmask` theo mặt thảm và kiểm tra độ thuần thảm nội sân (`far_purity / near_purity >= 0.35`).
  - Siết đồng thuận đa khung hình trong `auto_detect_court_points` theo độ phân giải và ưu tiên cụm điểm cao (`score >= 0.50` khi có khung `>= 0.70`), đồng thời ở `frontend/server.mjs` luôn dò 12 vạch chuẩn ngoài cùng (`mode="doubles"`) trước khi co về vạch đánh đơn (`adapt_calib_points_for_singles`).
- [x] **Kiểm chứng**:
  - `.\make.bat lint` (`exit 0`), `.\make.bat test` đạt `73/73` test (`clip giả`, gồm test mới `test_score_and_detect_bwf_court_ignores_net_tape_and_keeps_symmetry` và sai số `<= 5px` trên `synthetic_dev_01..03`).
  - `cd frontend && npm test` đạt `11/11` test Node (`clip giả`).
  - Kiểm chứng trực quan trên `clip thật` không nhãn tay: `draft_9224a522-88c/input.mp4` (trận đơn) đạt `score=0.9097`, khớp 6 điểm đánh đơn và toàn bộ vạch sơn (`out/court_verify_lzj.png`); `sess_mwq4yllb/browser.mp4` (trận đôi) đạt `score=0.9047`, khớp toàn bộ 6 điểm và vạch sơn (`out/court_verify_browser.png`); `draft_ce6b58f1-716/input.mp4` (sân phong trào nhiều sân sát nhau) giữ 6 điểm trên mặt thảm xanh, không bắt nhầm khung tường phía trên (`out/court_verify_club_gym.png`).

## Cải thiện nhận diện sân góc chéo/cắt đáy và lọc-khôi phục VĐV ([court.py](file:///d:/BadmintonTracking/ai_core/court.py), [players.py](file:///d:/BadmintonTracking/ai_core/players.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [VideoHudStage.tsx](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx), [SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx))

- [x] **Mở rộng dò sân cho góc quay chéo và góc thấp cắt biên đáy ([court.py](file:///d:/BadmintonTracking/ai_core/court.py))**:
  - Thêm `_project_corners_from_role` nội suy toàn khung từ vạch phụ (`8.68m`, `12.64m`, `4.72m`) và `_add_oblique_candidates` cho camera đặt chéo góc sân; nâng ngưỡng chấp nhận `auto_detect_court_points` lên `>= 0.50` kèm kiểm tra `r_472`, `r_868` và độ xiên biên.
- [x] **Lọc khán giả ngồi ghế, nhận diện đơn/đôi theo trung vị và khôi phục VĐV che khuất ([players.py](file:///d:/BadmintonTracking/ai_core/players.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs))**:
  - Thêm `_is_seated_sideline_spectator`, siết `is_inside_court_polygon` (biên hẹp dọc hai bên, ngưỡng chiều cao `bh >= 0.09 * vh` ở sân gần), bỏ phiếu đơn/đôi theo trung vị 12 khung hình cùng cờ `auto_detected_mode`, và thêm `recover_missing_players_from_neighbors` (lấy trong phạm vi `±30` khung quanh `anchor_frame` ở `server.mjs`).
- [x] **Hoàn thiện thao tác chỉnh sửa khung sân và VĐV trên web ([VideoHudStage.tsx](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx), [SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx))**:
  - Kẹp tay nắm kéo điểm `P5/P6` ngoài khung vào mép canvas kèm đường dẫn đứt nét và kéo theo độ dời tương đối; bổ sung nút `#btn-reset-players` (`Chấm lại VĐV`), nút xóa từng VĐV, đồng bộ khung neo khi chạm trên video và bỏ qua tên file chỉ toàn dãy số dài kiểu TikTok.
- [x] **Kiểm chứng**:
  - Python: `.\make.bat lint` (`exit 0`) và `.\make.bat test` đạt `75/75` test (`clip giả`, gồm `test_detect_cropped_low_angle_and_oblique_bwf_courts` và `test_seated_spectator_rejected_and_missing_player_recovered_from_neighbors`).
  - Frontend: `cd frontend && npm run typecheck && npm run build && npm test` đạt `0` lỗi TypeScript, build Vite + esbuild thành công, `11/11` test Node qua (`clip giả`).
  - Playwright UI (`390x844`): `node frontend/tests/verify_m1_ui.mjs` (`CALIB_UI_OK`, `ASSIGN_UI_OK`, `PLAYER_ANCHOR_OK`), `node frontend/tests/verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=376660`), và kiểm tra Stage 4 (`STAGE4_UI_OK`, ảnh `out/stage4_offscreen_p6_390x844.png`, `out/stage4_setup_panel_390x844.png`) đều qua (`clip giả`).
  - Kiểm chứng trên `clip thật` không nhãn tay: `draft_1e32b23c-405/input.mp4` (`score=0.6895`, `singles` `6.5s/0.0d`, `2` VĐV `A1, B1`, ảnh `out/verify_stage4_tankdaydo.png`); `draft_654d6e92-34a/input.mp4` (`score=0.6676`, `singles` `2.0s/0.0d`, `2` VĐV `A1, B1`, ảnh `out/verify_stage4_hoaanxinhh.png`); `draft_9224a522-88c/input.mp4` (`score=0.9958`, `singles` `9.0s/0.0d`, `2` VĐV `A1, B1`); `sess_mwq4yllb/browser.mp4` (`score=1.0019`, `doubles` `0.0s/10.0d`). Clip đặt máy ngang cột lưới `draft_072d1080-8e7/input.mp4` (ngoài góc quay chuẩn sau sân) vẫn nhận nhầm một khung chữ nhật giữa sân (`score=0.5717`, `0` VĐV) và cần chấm tay hoặc đặt lại góc máy.

## Tinh chỉnh HUD, cải thiện phân biệt Net/Drop và tăng tốc xử lý CPU ([hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts), [shots.py](file:///d:/BadmintonTracking/ai_core/shots.py), [shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py), [players.py](file:///d:/BadmintonTracking/ai_core/players.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py))

- [x] **HUD tối giản và nâng cấp vòng tròn chân ([hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts))**:
  - Gỡ bỏ thẻ tốc độ cầu `km/h` nổi cạnh tâm ngắm đường cầu (giữ nguyên thông số ở thẻ `TỐC ĐỘ CẦU` góc trên trái) và hỗ trợ nội suy mượt điểm giữa 1 khung cho quỹ đạo cầu.
  - Vẽ lại vòng tròn dưới chân thành dạng nhiều lớp phối cảnh: quầng sáng ngoài dịu, vòng chính sắc nét, vòng viền sáng bên trong và nổi bật khi VĐV vừa đánh cầu.
- [x] **Phân biệt rõ Net Shot, Drop Shot, Lift và Clear ([shots.py](file:///d:/BadmintonTracking/ai_core/shots.py))**:
  - Ưu tiên đánh giá `Net` (`from_net <= 2.85`, `to_net <= 2.85`) và `Drop` (`from_net >= 2.15`, `to_net <= 2.80`) trước nhánh cầu bổng `Clear/Lift` (`to_net >= 2.85`), tránh trường hợp cú bỏ nhỏ/gài lưới bay chậm bị gán nhầm thành `Clear` hoặc `Lift`; neo tọa độ Y điểm đến trung gian theo vị trí chân người đỡ `next_pos_m[1]` để tránh sai số chiều cao trên không ở sân xa.
- [x] **Tăng tốc đường ống trên CPU ([shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py), [players.py](file:///d:/BadmintonTracking/ai_core/players.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py))**:
  - Trên CPU, dùng `imgsz=640` và `player_stride=0` tự động (`eff_stride=3` ở 25–44fps, `4` ở `>=45fps`) cho `YOLO11n-Pose`; chạy `TrackNetV3` với cửa sổ không chồng lấn `stride=8`, giới hạn luồng CPU vật lý `<=6`, và lấy mẫu 2 khung `shuttle_step=2` ở `>=24fps` kèm `cap.grab()` bỏ qua giải mã khung dư rồi nội suy Hermite mượt các điểm giữa.
- [x] **Kiểm chứng**:
  - Python: `.\make.bat lint` (`exit 0`) và `.\make.bat test` đạt `75/75` test trong `80.478s` (`clip giả`, gồm 3 kịch bản `Net`/`Drop`/`Lift` mới trong `test_clear_net_and_drop_classification`).
  - Frontend & Playwright (`390x844`): `npm run typecheck`, `npm run build`, `npm test` (`11/11` Node test), `verify_m0.mjs` (`SYNC_OK`, `HUD_OK`, ảnh `out/hud_390x844.png`), `verify_m1_ui.mjs` và `verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=376660`) đều qua (`clip giả`).
  - Đo hiệu năng và phân loại cú đánh trên `clip thật` `draft_1e32b23c-405/input.mp4` (`37.233s`, `1117` khung): tổng thời gian pipeline giảm còn `178.9s` (`4.80x` thời gian thực, dưới ngưỡng CPU `8.0x`, nhanh hơn khoảng `2.8x` so với ~`497s` trước tối ưu), nhận diện `4` pha và `12` cú đánh gồm `Clear: 6, Drop: 2, Net: 1, Lift: 1, Serve: 1` (và `1` pha không đủ quan sát tốc độ).
- [x] **Vòng tròn neon xoay kiểu game và đường cầu liên tục không nhấp nháy ([hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts), [projection.ts](file:///d:/BadmintonTracking/frontend/src/lib/projection.ts), [VideoHudStage.tsx](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx))**:
  - Cho phép `hudRenderer.ts` vẽ liên tục cả điểm nội suy hợp lệ từ `clean_shuttle_trajectory` và bỏ qua khe 1–2 khung mờ để đường cầu vàng mượt mà, không nhấp nháy, đồng thời vẫn không hiển thị thẻ tốc độ cạnh đường cầu.
  - Thêm góc pha `phaseRad` vào `projectFootRingPx` và nâng cấp vòng chân thành vòng AR neon phối cảnh bằng biến đổi ma trận cục bộ (`createRadialGradient` tỏa sáng nền sân, vòng chính `createConicGradient` hai luồng sáng trắng mượt không phân đoạn gãy khúc, viền mảnh bên trong và hai cung ngoài xoay ngược chiều), đồng bộ chuyển động 60fps trên `VideoHudStage.tsx`.
  - Kiểm chứng: `cd frontend && npm run typecheck && npm run build && npm test` (`11/11` test Node), `verify_m0.mjs` (`SYNC_OK`, `HUD_OK`, ảnh `out/hud_390x844.png`), `verify_m1_ui.mjs`, `verify_webapp_v6.mjs` (`WEBAPP_V6_OK`) và `python -m unittest tests/test_hud_overlay.py tests/test_web_sync.py` (`2/2` test Python) đều qua (`clip giả`), cổng `3000` đã phục vụ bản build `index-B8mp67Rl.js`.

## Bỏ giao diện căn sân 6 điểm (Phương án 2: tự đo ngầm), tăng tốc đường ống & hiệu ứng Game AR 60fps kèm Khung xương AR

- [x] **Schema v2.0 tương thích ngược & dữ liệu khung xương 13 khớp ([models.py](file:///d:/BadmintonTracking/schema/models.py), [validate.py](file:///d:/BadmintonTracking/schema/validate.py), [generate_mock.py](file:///d:/BadmintonTracking/fixtures/generate_mock.py))**:
  - Thêm `court.calibrated`, cho phép `null` cho `homography_img_to_court`, `reproj_error_m`, `from_court_m`, `to_court_m`, `speed_mps`, `dist_cum_m`, `total_distance_m`, `avg_speed_mps`, `max_speed_mps`, `zones_pct` khi không căn sân (tuân thủ Quy tắc 9).
  - Thêm `contact_px`, `landing_px` trên `Shot` và `pose_px` (13 khớp COCO: mũi, vai, khuỷu, cổ tay, hông, gối, cổ chân) trên `PlayerFrame`; xuất lại `schema/match.schema.json`, `frontend/src/types/match.ts` và `fixtures/mock_match.json`.
- [x] **Theo dõi không cần căn sân, tự đo ngầm khi vạch rõ & gộp lấy mẫu nền TrackNet ([players.py](file:///d:/BadmintonTracking/ai_core/players.py), [shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py), [shots.py](file:///d:/BadmintonTracking/ai_core/shots.py), [metrics.py](file:///d:/BadmintonTracking/ai_core/metrics.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [analytics.py](file:///d:/BadmintonTracking/backend/analytics.py))**:
  - Khi `calib_points` rỗng, `pipeline.py` âm thầm chạy `auto_detect_court_points`; nếu vạch sân rõ (`score >= 0.52`, `reproj_error_m <= 0.30`) thì tính thêm mét/km/h/Sân 2D, ngược lại chạy trọn vẹn theo dõi người, cầu, 7 loại cú đánh và trả `null` cho mét/km/h.
  - Bổ sung `filter_image_player_detections`, `_track_from_first_detection_px` (Hungarian + dự đoán vận tốc pixel + IoU + HSV đa vùng), `_classify_shot_type_uncalibrated`, `compute_uncalibrated_player_metrics`, làm mượt Savitzky-Golay cho `foot_px`/`bbox_px`/`pose_px`, và truyền `precomputed_bg_samples` từ Pass 1 sang `track_shuttle_in_video` để tránh đọc seek lặp lại video.
- [x] **Gỡ hoàn toàn giao diện căn sân 6 điểm & tối ưu upload ([server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [SetupPanel.tsx](file:///d:/BadmintonTracking/frontend/src/components/SetupPanel.tsx), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx), [CourtHeatmapCanvas.tsx](file:///d:/BadmintonTracking/frontend/src/components/CourtHeatmapCanvas.tsx), [matchAnalytics.ts](file:///d:/BadmintonTracking/frontend/src/lib/matchAnalytics.ts))**:
  - Gỡ `auto_detect_court_points` khỏi bước upload probe (chỉ chạy 1 lô YOLO chọn thể thức & VĐV).
  - Xóa lưới căn sân, banner P1–P6 và khóa nút phân tích theo sai số sân; bổ sung bản đồ nhiệt hoạt động/điểm chạm trên tọa độ khung hình camera khi video không có `homography_img_to_court`.
- [x] **Nội suy 60fps Catmull-Rom & bộ hiệu ứng Game AR + Khung xương AR ([hudInterpolator.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudInterpolator.ts), [hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts), [VideoHudStage.tsx](file:///d:/BadmintonTracking/frontend/src/components/VideoHudStage.tsx))**:
  - Nội suy đường cong Catmull-Rom giữa các khung hình cho trái cầu, bàn chân, thẻ tên (giảm chấn lò xo theo `dtSec`) và 13 khớp khung xương.
  - Thiết kế lại vòng chân 3D phối cảnh hoạt động cả khi không căn sân (bóng đổ sàn, cung sau mờ tạo chiều sâu, mũi tên hướng chạy, sóng xung kích khi chạm cầu), dải lụa sao chổi cầu đổi màu theo cú đánh, tâm ngắm 4 góc hở tâm, sóng chấn động + tia lửa lúc Smash, vệt cung vung vợt và 1 thanh HUD duy nhất giữa cạnh trên (không che bảng điểm góc trái).
  - Thêm công tắc `Khung xương` (`poseSkeleton`, tự bật khi xem chậm `< 0.75x` nếu người dùng chưa chỉnh tay) và 3 chế độ hiển thị `Game AR` / `Tối giản` / `Chi tiết` với nhãn ngắn gọn không cắt chữ.
- **Kiểm chứng**:
  - Schema & Mock: `python -m schema.validate --export`, `python -m fixtures.generate_mock --json-only`, `test_schema.py`, `test_mock_generator.py`, `test_r0_5_reference_hud.py` (`8/8 OK`, `clip giả`).
  - Python & Playwright: `.\make.bat lint` (`exit 0`), `.\make.bat test` (`77/77 OK`, gồm `tests/test_uncalibrated_pipeline.py` mới, `clip giả`).
  - Frontend: `cd frontend; npm run typecheck; npm run build; npm test` (`0` lỗi TS, `dist/hudRenderer.mjs` 47.8kb, `13/13` test Node gồm `hud_interpolator.test.mjs` và `export_hud_video.test.mjs`, `clip giả`).
  - E2E & đóng gói: `verify_m0.mjs` (`SYNC_OK`, `HUD_OK`), `verify_auto_calib_ui.mjs` (`AUTO_CALIB_UI_OK`), `verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=376589`), đóng gói `badminton_ai_kaggle.zip` (552.7 KB) và `kaggle_badminton_studio.ipynb` (749.8 KB) (`clip giả`).
  - Ảnh kiểm chứng trực quan (`390x844`, `clip giả`): [out/hud_390x844.png](file:///d:/BadmintonTracking/out/hud_390x844.png), [out/hud_skeleton_390x844.png](file:///d:/BadmintonTracking/out/hud_skeleton_390x844.png), [out/hud_settings_390x844.png](file:///d:/BadmintonTracking/out/hud_settings_390x844.png), [out/calib_ui_390x844.png](file:///d:/BadmintonTracking/out/calib_ui_390x844.png).
  - **Còn lại**: Cổng nghiệm thu `real` vẫn đang `BLOCKED` chờ 5 clip thật không HUD (`real_dev_01..03`, `real_test_01..02`) và nhãn tay để đo độ chính xác thực tế của đường ống không căn sân và chế độ tự đo ngầm.

## Nâng cấp Portfolio & Production Stack (Phase 1–3: Benchmark, README, CI, FastAPI + Redis/RQ + PostgreSQL + MinIO, Security)

- [x] **Phase 1 — Benchmark từng bước, Demo GIF, README & GitHub Actions CI**:
  - Thêm đo thời gian `timings_out` và `--benchmark-out` vào [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), tạo CLI [benchmark_pipeline.py](file:///d:/BadmintonTracking/scripts/benchmark_pipeline.py) và tách [auto_setup.py](file:///d:/BadmintonTracking/ai_core/auto_setup.py).
  - Xuất demo GIF Game AR HUD thật [hud_demo.gif](file:///d:/BadmintonTracking/docs/assets/hud_demo.gif) (`1.44 MB`), [hud_real_frame.png](file:///d:/BadmintonTracking/docs/assets/hud_real_frame.png), [hud_mobile_ar.png](file:///d:/BadmintonTracking/docs/assets/hud_mobile_ar.png), [hud_skeleton_ar.png](file:///d:/BadmintonTracking/docs/assets/hud_skeleton_ar.png).
  - Viết [README.md](file:///d:/BadmintonTracking/README.md) đầy đủ ở thư mục gốc (badge, demo GIF, 2 sơ đồ kiến trúc Mermaid, tech stack, bảng benchmark đo thật, giới hạn góc quay thực tế, quickstart 1 lệnh, cấu hình và REST API).
  - Thêm workflow CI [.github/workflows/ci.yml](file:///d:/BadmintonTracking/.github/workflows/ci.yml) với 3 job: `python-ci` (PyTorch CPU + compileall + schema + unittest), `frontend-ci` (typecheck + build + node test kèm `ffmpeg`), và `docker-validate` (`docker compose config -q`).
- [x] **Phase 2 — Tách kiến trúc Production (Dual-mode PostgreSQL/SQLite, MinIO S3/LocalDisk, Redis/RQ Worker, Multi-Container Docker)**:
  - Cập nhật [requirements.txt](file:///d:/BadmintonTracking/requirements.txt) (`redis>=5.0.0`, `rq>=1.16.0`, `psycopg[binary]>=3.1.0`, `boto3>=1.34.0`).
  - Tạo [db.py](file:///d:/BadmintonTracking/backend/db.py) hỗ trợ PostgreSQL (`DATABASE_URL`) và SQLite cục bộ (tự migration bảng `jobs` cũ).
  - Tạo [storage.py](file:///d:/BadmintonTracking/backend/storage.py) hỗ trợ S3/MinIO (`OBJECT_STORAGE_URL`) và `LocalStorageBackend` mặc định.
  - Tạo [queue_rq.py](file:///d:/BadmintonTracking/backend/queue_rq.py) (`JobQueueClient` với `job_timeout=1800`, `Retry(max=2, interval=[10, 30])`, hủy qua cờ Redis) và [worker.py](file:///d:/BadmintonTracking/backend/worker.py) (fallback `SimpleWorker` trên Windows, `Worker` trên Linux/Docker).
  - Nâng cấp [sessions.py](file:///d:/BadmintonTracking/backend/sessions.py) và [app.py](file:///d:/BadmintonTracking/backend/app.py) hợp nhất đầy đủ API tương thích React SPA (`/api/health`, `/api/system-status`, `/api/match`, `/api/upload-video`, `/api/upload-chunk`, `/api/upload-complete`, `/api/upload-status`, `/api/auto-setup`, `/api/process`, `/api/process-status`, `/api/cancel-process`, `/uploaded_input.mp4`, `/api/sessions/{id}/export/video*`), giữ nguyên tương thích ngược với `/api/jobs*` và `frontend/server.mjs`.
  - Tạo [nginx.conf](file:///d:/BadmintonTracking/deploy/nginx.conf), [.env.example](file:///d:/BadmintonTracking/.env.example), viết lại [Dockerfile](file:///d:/BadmintonTracking/Dockerfile) multi-stage (`web`, `api`, `worker`) và [docker-compose.yml](file:///d:/BadmintonTracking/docker-compose.yml) 6 dịch vụ (`web`, `api`, `worker`, `redis`, `postgres`, `minio`) kèm healthcheck.
- [x] **Phase 3 — Bảo vệ API**:
  - Tạo [security.py](file:///d:/BadmintonTracking/backend/security.py): `SlidingWindowRateLimiter` (Redis ZSET + fallback in-memory, trả `429 Retry-After`), `AuthGuard` tùy chọn (`AUTH_REQUIRED=true`, Bearer / `X-API-Key` / HS256 JWT stdlib), và `validate_uploaded_video_file` (`ffprobe` + kiểm tra 300 MB / 900s).
  - Thêm hỗ trợ header `Authorization: Bearer` tùy chọn từ `localStorage.smashlog_api_token` trong [api.ts](file:///d:/BadmintonTracking/frontend/src/lib/api.ts).
- **Kiểm chứng**:
  - **Benchmark CPU từng bước `(clip thật — tốc độ xử lý, không phải nhãn đánh giá độ chính xác)`**: `out/drafts/draft_1e32b23c-405/input.mp4` (`1024x576 @ 30.0 fps`, `240` khung = `8.0s`, `mode=singles`, `calibrated=True`, `stride=3`, `3` cú đánh, `240/240` khung có `pose_px`, Intel 12 nhân, PyTorch `2.3.1+cpu`): chuẩn hóa FFmpeg `1.713s` (`3.9%`), tự đo sân nền `3.627s` (`8.2%`), YOLO11-Pose `7.419s` (`16.7%`), ghép ID & làm mượt `0.059s` (`0.1%`), TrackNetV3 `29.250s` (`65.9%`), cú đánh/metrics/schema `0.020s` (`0.0%`), ghi JSON `0.026s` (`0.1%`), tổng pipeline `42.657s` (`5.33x` thời gian thực), tổng end-to-end `44.396s`.
  - **Lint, Schema & Compose**: `compileall` (`exit 0`), `schema.validate` cho `mock_match.json` và `reference_hud.json` (`OK`), `docker compose config -q` (`exit 0`).
  - **Python & Production Backend `(clip giả / kiểm thử đơn vị)`**: `.\make.bat test` đạt `83/83` test OK trong `134.998s` (gồm 6 test mới trong [test_production_backend.py](file:///d:/BadmintonTracking/tests/test_production_backend.py) cho SQLite migration, `translate_sql`, Local/S3 storage mock, RQ enqueue/retry/cancel mock, rate limiter `429`, AuthGuard `401` + HS256 JWT, parity endpoints `/api/upload-video` + `/api/process` + `/api/process-status`, và `timings_out`).
  - **Frontend & Playwright `(clip giả)`**: `npm run typecheck && npm run build && npm test` (`0` lỗi TS, `dist/hudRenderer.mjs` `47.8kb`, `13/13` test Node OK), `verify_m0.mjs` (`SYNC_OK`, `HUD_OK`), `verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=376589`).
  - **Đóng gói Kaggle**: `badminton_ai_kaggle.zip` (`571.0 KB`), `kaggle_badminton_studio.ipynb` (`774.2 KB`).
  - **Còn lại (theo yêu cầu tạm hoãn của người dùng)**: Đánh giá độ chính xác trên 5 clip thật không HUD (`real_dev_01..03`, `real_test_01..02`) tại `eval/run.py` vẫn giữ trạng thái `BLOCKED` cho đến khi người dùng cung cấp clip và nhãn tay.

## Nâng cấp UX HUD truyền hình tối giản, Logo trái cầu trắng, Khóa màu cố định & Bộ phân loại cú đánh ML Tier 2 (ShuttleSet)

- [x] **Logo trái cầu trắng & favicon ([App.tsx](file:///d:/BadmintonTracking/frontend/src/App.tsx), [index.html](file:///d:/BadmintonTracking/frontend/index.html), [ReportPage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/ReportPage.tsx))**:
  - Tách nền trắng ảnh trái cầu người dùng cung cấp thành PNG trong suốt `frontend/src/assets/logo-shuttlecock-white.png`, `logo-shuttlecock-dark.png`, và `favicon.png` (nền đỏ thương hiệu bo góc kèm trái cầu trắng).
  - Gắn vào thanh tiêu đề, chân trang, favicon trình duyệt và trang báo cáo A4.
- [x] **Khóa một màu duy nhất & thiết kế lại HUD không hộp viền dày ([matchAnalytics.ts](file:///d:/BadmintonTracking/frontend/src/lib/matchAnalytics.ts), [hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py))**:
  - Đường cầu, tâm ngắm, chấm cầu trên sân 2D và cung vung vợt cố định một màu vàng hổ phách `#FACC15` xuyên suốt video.
  - Màu người chơi khóa cố định theo vị trí (`#38BDF8`, `#F97316`, `#F43F5E`, `#A78BFA`) trên vòng chân, khung xương, thẻ tên, dấu chỉ và sân 2D; bỏ hoàn toàn đổi màu theo loại cú đánh khi vừa chạm cầu.
  - Bỏ mọi hộp bo tròn viền dày trên thanh thông số trên, thẻ tên VĐV, bảng di chuyển góc trái và khung sân 2D góc phải; thay bằng chữ đậm tương phản cao (`Barlow Condensed` / `Be Vietnam Pro`), vạch nhấn mảnh, bóng chữ rõ nét và dải mờ chuyển sắc toàn khung không lộ cạnh chữ nhật.
- [x] **Sửa lỗi gán lặp đội/người & huấn luyện bộ phân loại cú đánh ML Tier 2 trên dữ liệu thật ShuttleSet ([shot_classifier.py](file:///d:/BadmintonTracking/ai_core/shot_classifier.py), [train_shot_classifier.py](file:///d:/BadmintonTracking/scripts/train_shot_classifier.py), [shots.py](file:///d:/BadmintonTracking/ai_core/shots.py), [shot_classifier_metrics.json](file:///d:/BadmintonTracking/eval/shot_classifier_metrics.json))**:
  - Tải bộ dữ liệu thật `ShuttleSet` (44 trận đơn BWF, MIT, lưu cục bộ tại `data/shuttleset/` đã thêm vào `.gitignore`), ánh xạ sang hệ mét BWF bằng `homography.csv`, tách tập theo **match ID** không rò rỉ dữ liệu (`30` train / `7` val / `7` test = `4,907` cú đánh kiểm thử độc lập).
  - Huấn luyện và chọn mô hình gọn nhẹ `HistGradientBoosting` (`weights/shot_classifier_v1.joblib`, `967.8 KB`, 18 đặc trưng đối xứng trái/phải và gần/xa kèm ngữ cảnh cú trước).
  - Kết quả kiểm thử độc lập trên 7 trận BWF `(dữ liệu bảng tọa độ thật có nhãn tay ShuttleSet, KHÔNG phải đo end-to-end từ video TrackNetV3)`:
    - Quy tắc hình học Tầng 1 cũ: `accuracy=62.87%`, `macro_f1=0.6035`.
    - ML Tầng 2 (`HistGradientBoosting`): `accuracy=87.34%`, `macro_f1=0.8513`, `weighted_f1=0.8704` (`Clear F1=0.971`, `Net F1=0.971`, `Smash F1=0.874`, `Drop F1=0.861`, `Lift F1=0.828`, `Drive F1=0.602`).
  - Sửa lỗi ngưỡng `peak_rise_frac >= 0.039` khiến `Clear` nuốt cú đập tốc độ cao trong Tầng 1 (`>= 0.068` kèm `flight_sec >= 0.65` và chặn `speed_kmh < 95.0`), và tách pha cầu khi phát hiện cùng một đội xuất hiện hai lần liên tiếp sau khoảng trống dài.
  - So sánh trên hai phiên lưu sẵn `(clip thật, đếm phân bố nhãn, chưa có nhãn tay đối chiếu)`:
    - `sess_my8dapm4_8d67` (Lee Zii Jia vs Chen Long): `Clear` giảm `157 -> 112`, `Smash` tăng `18 -> 24`, `Net` tăng `21 -> 54`, `Drive` tăng `45 -> 75`, `None` giảm `24 -> 8`, số lần gán trùng đội liên tiếp trong cùng pha giảm `37 -> 0`.
    - `sess_my8c9qfo_ec54` (Hưng vs Minh): `Clear` giảm `8 -> 6`, `Net` tăng `0 -> 2`, `Drive` tăng `0 -> 1`, số lần gán trùng đội liên tiếp trong cùng pha giảm `4 -> 0`.
  - Giai đoạn 4 (triển khai Vercel / link công khai): tạm ngưng theo yêu cầu của người dùng.
- **Kiểm chứng**:
  - Frontend & Playwright (`390x844` + khung thật `1024x576`, `clip giả` & `clip thật`): `npm run typecheck && npm run build && npm test` (`0` lỗi TS, `dist/hudRenderer.mjs` `46.7kb`, `13/13` test Node OK), `verify_m0.mjs` (`SYNC_OK`, `HUD_OK`), `verify_webapp_v6.mjs` (`WEBAPP_V6_OK: pdf_bytes=390447`), đã kiểm tra trực quan [hud_real_frame.png](file:///d:/BadmintonTracking/docs/assets/hud_real_frame.png), [hud_mobile_ar.png](file:///d:/BadmintonTracking/docs/assets/hud_mobile_ar.png), [hud_skeleton_ar.png](file:///d:/BadmintonTracking/docs/assets/hud_skeleton_ar.png) và cập nhật [hud_demo.gif](file:///d:/BadmintonTracking/docs/assets/hud_demo.gif) (`1.41 MB`).

## Training Run #1 — Mô hình chuỗi BiGRU phân loại 7 cú đánh (`ShotSeqNet`), mô hình dự đoán di chuyển người chơi (`PlayerMotionNet`), và pipeline fine-tune GPU cho `TrackNetV3` / `YOLO11-Pose`

- [x] **Run #1A — `ShotSeqNet` BiGRU + `HistGradientBoosting v2` (`26D`, đủ 7 nhãn cú đánh)**:
  - Nâng cấp [shot_classifier.py](file:///d:/BadmintonTracking/ai_core/shot_classifier.py) từ 18 đặc trưng (6 nhãn, bỏ `Serve`) lên 26 đặc trưng đối xứng gồm vị trí người đánh, vị trí đối thủ, tầm với, khoảng cách đối thủ tới điểm rơi, vị trí cú trong pha cầu và ngữ cảnh cú trước; thêm mạng PyTorch `ShotSeqNet` (BiGRU 2 lớp + Residual MLP head) và hàm `predict_rally_shots_ml` suy luận toàn bộ pha cầu kèm mặt nạ chặn `Serve` giữa pha.
  - Huấn luyện bằng [train_shot_classifier.py](file:///d:/BadmintonTracking/scripts/train_shot_classifier.py) trên `3,323` pha cầu thật (`20,194` train / `5,042` val / `5,286` test cú đánh) từ `44` trận BWF trong `data/shuttleset/` (tách theo trận `30/7/7`, `seed=42`, không rò rỉ dữ liệu).
  - Kết quả kiểm thử độc lập trên 7 trận BWF `(dữ liệu bảng tọa độ thật ShuttleSet, KHÔNG phải đo end-to-end từ video TrackNetV3)`:
    - Quy tắc hình học Tầng 1: 7 nhãn `accuracy=65.49%`, `macro_f1=0.6597` | 6 nhãn (trừ `Serve`) `accuracy=62.84%`, `macro_f1=0.6035`.
    - Run 0 tham chiếu (`HGB v1`, 18D, 6 nhãn): `accuracy=87.34%`, `macro_f1=0.8513`, `Drive F1=0.602`.
    - `HGB v2` (`26D`, `sqrt_balanced`, `1,389.2 KB`): 7 nhãn `accuracy=88.52%`, `macro_f1=0.8763` | 6 nhãn `accuracy=87.63%`, `macro_f1=0.8561`.
    - `ShotSeqNet BiGRU` (`26D`, `1,298.5 KB`): 7 nhãn `accuracy=87.80%`, `macro_f1=0.8721` | 6 nhãn `accuracy=86.88%`, `macro_f1=0.8515`.
    - **Ensemble `ShotSeqNet + HGB v2` (`w=0.85`)**: 7 nhãn `accuracy=88.38%`, `macro_f1=0.8772` | 6 nhãn `accuracy=87.51%`, `macro_f1=0.8575` (`Serve F1=0.996`, `Clear F1=0.973`, `Net F1=0.961`, `Smash F1=0.865`, `Lift F1=0.846`, `Drop F1=0.845`, **`Drive F1=0.653`** tăng `+5.1%` so với Run 0).
  - Chi tiết số liệu lưu tại [shot_classifier_metrics.json](file:///d:/BadmintonTracking/eval/shot_classifier_metrics.json).
  - Kiểm tra đọc lại (không ghi đè file phiên lưu) trên 2 phiên thật `(clip thật, đếm phân bố nhãn, chưa có nhãn tay đối chiếu)`:
    - `sess_my8dapm4_8d67` (`335` cú đánh): `Clear 157 -> 121`, `None 24 -> 10`, `Net 21 -> 60`, `Drive 45 -> 71`, `Smash 18 -> 24`, `Drop 44 -> 25`, `Lift 19 -> 18`, `Serve 7 -> 6`.
    - `sess_my8c9qfo_ec54` (`12` cú đánh): `Clear 8 -> 7`, `Serve 1 -> 1`, `Drive 0 -> 2`, `Net 0 -> 1`, `None 1 -> 1`.
- [x] **Run #1B — `PlayerMotionNet` dự đoán di chuyển sân 2D (`24.7 KB`)**:
  - Tạo [player_motion.py](file:///d:/BadmintonTracking/ai_core/player_motion.py) chuẩn hóa xoay 180 độ đối xứng sân (bảo toàn thuận tay/trái tay giữa hai nửa sân) và tích hợp suy luận thuần NumPy vào bộ ghép ID Hungarian trong [players.py](file:///d:/BadmintonTracking/ai_core/players.py) khi mất dấu `>= 3` khung ngoài vùng đi bộ qua lưới `Y in [5.9, 7.5]`.
  - Huấn luyện bằng [train_player_motion.py](file:///d:/BadmintonTracking/scripts/train_player_motion.py) trên `94,456` chuyển động thật (`62,670` train / `15,589` val / `16,197` test) từ `44` trận BWF cùng split `seed=42`.
  - Kết quả kiểm thử độc lập trên 7 trận BWF `(dữ liệu bảng tọa độ thật ShuttleSet, KHÔNG phải chỉ số ID-switch trên pixel video)`:
    - Ưu tiên không điều kiện (dùng trong tracker khi mất dấu): giữ yên `1.505m` (`<=1m: 38.5%`), vận tốc đều suy giảm cũ `1.683m` (`<=1m: 30.3%`), **`PlayerMotionNet` `0.939m` (`median=0.784m`, `<=1m: 61.7%`)**.
    - Dự đoán có điều kiện vị trí cầu rơi: giữ yên `1.962m` (`<=1m: 21.1%`), **`PlayerMotionNet` `0.460m` (`<=1m: 95.1%`)**.
  - Chi tiết số liệu lưu tại [player_motion_metrics.json](file:///d:/BadmintonTracking/eval/player_motion_metrics.json).
- [x] **Run #1C — Pipeline fine-tune GPU cho `TrackNetV3` & `YOLO11-Pose` (sẵn sàng chạy trên Kaggle T4 khi có clip gán nhãn)**:
  - Tách `build_tracknetv3_model()` dùng chung trong [shuttle.py](file:///d:/BadmintonTracking/ai_core/shuttle.py) đảm bảo tương thích `strict=True`.
  - Tạo [train_tracknetv3.py](file:///d:/BadmintonTracking/scripts/train_tracknetv3.py) (focal weighted BCE loss, Gaussian heatmap `512x288`, hỗ trợ TrackNet CSV & JSON `gt_shuttle_px`, `--freeze-encoder`) và [train_yolo_pose.py](file:///d:/BadmintonTracking/scripts/train_yolo_pose.py).
  - Tuân thủ Quy tắc 8: KHÔNG ghi đè `weights/tracknetv3.pt` hay `weights/yolo11n-pose.pt` bằng dữ liệu giả; máy cục bộ chưa có GPU (`CUDA: False`) và chưa có bộ clip thật gán nhãn pixel từng khung hình (`real_dev_01..03`).
- [x] **Đóng gói Kaggle GPU**: Cập nhật [pack_kaggle.py](file:///d:/BadmintonTracking/scripts/pack_kaggle.py) và sinh lại [badminton_ai_kaggle.zip](file:///d:/BadmintonTracking/badminton_ai_kaggle.zip) (`3,276.5 KB`) + [kaggle_badminton_studio.ipynb](file:///d:/BadmintonTracking/kaggle_badminton_studio.ipynb) (`4,381.6 KB`) kèm 3 mô hình nhẹ vừa huấn luyện và script `scripts/train_*.py`.
- **Kiểm chứng**:
  - `python -m compileall -q schema fixtures ai_core backend eval scripts tests` (`exit 0`).
  - `tests/test_training_pipelines.py` (`3/3 OK`: đối xứng xoay 180 độ, liên tục `dt -> 0`, kiểm tra lỗi khi hỏng file trọng số, smoke test giảm loss và reload `strict=True` cho `TrackNetV3` trong thư mục tạm `(clip giả)`).
  - `python -m unittest discover -s tests -v`: `91/92 OK`, sau đó sửa fixture test `seq[3]` + `clear_feat` không hợp lý trong `tests/test_shot_classifier.py` và chạy lại đạt `6/6 OK` (tương đương `92/92` đạt).

## Training Run #2 (Version 2) — Theo dõi người chơi & phân loại 7 cú đánh bất biến góc quay (Rear, Rear Low, Oblique Corner, Side Net)

- [x] **Chẩn đoán nguyên nhân thất bại v1 trên 2 video góc máy thực tế của người dùng**:
  - `sess_my8vem0y_d596` (`1024x576`, `1,861` khung, góc ngang 90 độ `@nghesycaulong`): `TrackNetV3` bám tốt (`1,672/1,861` khung thấy cầu), nhưng `auto_detect_court_points` dựng nhầm hình thang sân sau lưng nên lọc xóa mất VĐV trái trong `97.9%` khung (`40/1861`) và VĐV phải trong `77.0%` khung (`428/1861`), chỉ bắt được `6` cú (toàn bộ `p1`).
  - `sess_my8c9qfo_ec54` (`1024x576`, `1,117` khung, góc chéo ~45 độ `@t.ankdaydo`): YOLO CPU chạy ở `imgsz=640` làm rớt VĐV xa (`p3`: `159/1117` khung) và giữ khán giả tĩnh bên rìa sân.
- [x] **Mô-đun hình học đa góc [multi_view.py](file:///d:/BadmintonTracking/ai_core/multi_view.py) & tích hợp [players.py](file:///d:/BadmintonTracking/ai_core/players.py), [shots.py](file:///d:/BadmintonTracking/ai_core/shots.py), [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [auto_setup.py](file:///d:/BadmintonTracking/ai_core/auto_setup.py), [server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs)**:
  - Nâng `imgsz=960` trên CPU cho video rộng `>= 800px`.
  - Bổ sung `suppress_static_spectators` (loại khán giả ngồi yên rìa sân), `estimate_play_axis` (tự động phân tách hai nửa sân dọc trục thi đấu ngang/chéo/dọc), và `validate_auto_homography` (tự bác bỏ ma trận H ảo khi làm rớt người chơi hoặc trên góc ngang `side`).
  - Mở rộng tầm với vợt theo cổ tay và nhảy đập trên góc ngang/chéo (`0.82 * bh`, mở rộng `34%` từ cổ tay) trong khi giữ ngưỡng chặt `0.55 * bh` ở góc sau sân.
  - Chuẩn hóa mô hình 3D-to-2D chiếu không rò rỉ nhãn (`synthesize_3d_shuttle_points`: đã gỡ sạch mọi tham số theo nhãn `label_hint`, chỉ dùng một mô hình lực cản không khí chung duy nhất).
- [x] **Huấn luyện Version 2 bằng [train_multiview_v2.py](file:///d:/BadmintonTracking/scripts/train_multiview_v2.py)** (cùng split trận `30/7/7`, `seed=42`, không rò rỉ trận):
  - **Phân loại 7 cú đánh đa góc (`MultiViewShotSeqNet v2` `930.4 KB` + `MultiViewHGB v2` `3,642.8 KB`, `28D`)** trên `21,144` cú đánh test (`7` trận BWF x `4` họ góc quay) `(dữ liệu bảng tọa độ thật ShuttleSet chiếu qua camera pinhole 3D đa góc, KHÔNG phải nhãn video end-to-end)`:
    - Tổng thể: heuristic v1 `35.90%` (`macro_f1=0.3474`) -> **Version 2 `84.38%` (`macro_f1=0.8395`)**.
    - `rear_broadcast`: `35.2%` (`0.345`) -> `84.3%` (`0.840`).
    - `rear_low_club`: `36.4%` (`0.380`) -> `80.8%` (`0.807`).
    - `oblique_corner`: `36.9%` (`0.338`) -> `84.5%` (`0.839`).
    - `side_net`: `35.1%` (`0.276`) -> **`87.9%` (`0.872`)**.
    - Từng nhãn: `Serve 0.997`, `Net 0.924`, `Clear 0.907`, `Lift 0.842`, `Smash 0.834`, `Drop 0.767`, `Drive 0.606`.
  - **Dự đoán di chuyển đa góc (`MultiViewPlayerMotionNet v2`, `24.9 KB`)** trên `19,148` chuyển động test `(dữ liệu bảng tọa độ thật ShuttleSet chiếu 3D đa góc)`:
    - Tổng thể sai số theo chiều cao VĐV (`bh`): giữ yên `0.771 bh`, vận tốc đều `0.760 bh`, **MV-MotionNet `0.554 bh`**.
    - `side_net`: giữ yên `0.936 bh`, vận tốc đều `0.918 bh`, **MV-MotionNet `0.471 bh` (`<=0.5bh: 66.2%`)**.
    - `oblique_corner`: giữ yên `0.797 bh`, vận tốc đều `0.783 bh`, **MV-MotionNet `0.558 bh` (`<=0.5bh: 56.7%`)**.
  - Chi tiết số liệu lưu tại [multiview_v2_metrics.json](file:///d:/BadmintonTracking/eval/multiview_v2_metrics.json).
- **Kiểm chứng**:
  - Benchmark thực tế không ghi đè dữ liệu lưu `(clip thật — đếm độ phủ VĐV và phân bố cú đánh, chưa có nhãn tay đối chiếu)`:
    - `sess_my8vem0y_d596` (`1,861` khung, góc ngang 90 độ, `view=side`, `old_H_valid=False`, `id_switches=0`): `p1` tăng `428 -> 1,733` khung (`93.1%`), `p3` tăng `40 -> 1,723` khung (`92.6%`); cú đánh tăng `6` (toàn `p1`) -> `56` (`p1=28, p3=28`, gồm `Drive 12, Clear 11, Smash 11, Lift 11, Net 10, Drop 1`).
    - `sess_my8c9qfo_ec54` (`1,117` khung, góc chéo, `old_H_valid=False`, `id_switches=0`): `p3` tăng `159 -> 992` khung (`88.8%`), `p1` `990 -> 734` khung (`65.7%`); cú đánh tăng `12 -> 21` (`p1=11, p3=10`, gồm `Clear 6, Drive 5, Drop 4, Lift 3, Serve 2, Net 1`).
  - `python -m compileall -q schema fixtures ai_core backend eval scripts tests` (`exit 0`).
  - `python -m unittest discover -s tests -v`: **`97/97` tests OK** (`164.553s`, gồm `5/5` test mới trong [test_multiview_v2.py](file:///d:/BadmintonTracking/tests/test_multiview_v2.py)).
  - `node --test frontend/tests/*.test.mjs`: **`13/13` tests OK**.

## Tính số mét di chuyển thật trên mọi góc quay (thay hiển thị phần trăm tương đối)

- [x] **Bộ giải homography đa góc quay [court_metric.py](file:///d:/BadmintonTracking/ai_core/court_metric.py) và tích hợp [pipeline.py](file:///d:/BadmintonTracking/ai_core/pipeline.py), [metrics.yaml](file:///d:/BadmintonTracking/config/metrics.yaml)**:
  - Tìm các cặp đường vạch sơn BWF theo mọi góc máy (ngang cạnh lưới, góc chéo, sau sân), chấm điểm trên cả `12` vạch sân và lọc ứng viên bằng vị trí bàn chân cùng kiểm tra chiều cao cơ thể (`1.3–2.3m`).
  - Lọc các cửa sổ tốc độ bất thường không thể là bước chạy người (`max_plausible_speed_mps: 9.0`, `speed_window_sec: 0.20`) bằng cách đánh dấu `null` thay vì kẹp giá trị.
  - Khi bộ giải sân sau truyền thống chưa đạt nhưng `metric_H` hợp lệ, pipeline vẫn xuất `dist_cum_m`, `kcal_cum`, `speed_mps`, `zones_pct` thật trong khi giữ `court.calibrated = false` để ẩn radar `SÂN 2D`.
- [x] **Cập nhật [hudRenderer.ts](file:///d:/BadmintonTracking/frontend/src/lib/hudRenderer.ts), [matchAnalytics.ts](file:///d:/BadmintonTracking/frontend/src/lib/matchAnalytics.ts), [GroupBCharts.tsx](file:///d:/BadmintonTracking/frontend/src/components/GroupBCharts.tsx), [analytics.py](file:///d:/BadmintonTracking/backend/analytics.py)**:
  - Bỏ nhãn `TƯƠNG ĐỐI` và cột `%`; bảng `DI CHUYỂN` luôn hiển thị `kcal` và `m` khi có số đo thật, hoặc `—` khi không đo được.
  - Mở khóa biểu đồ tốc độ, tổng quãng đường và giải thưởng dựa trên `hasMetricMovement` thay vì chỉ dựa vào `isCalibrated`.
- **Kiểm chứng**:
  - `sess_my8vem0y_d596` `(clip thật, góc ngang 90 độ, 1,861 khung, 56 cú đánh)`: khớp `12/12` vạch (`mean_rate=0.9532`, `implied_height_m=1.804`, `inside_frac=0.978`, `opposite_halves_frac=0.955`, `unmeasured_frames=383`); `p1=71.04m`, `avg=1.21m/s`, `max=6.15m/s`, `kcal=5.74`; `p3=51.30m`, `avg=0.94m/s`, `max=7.01m/s`, `kcal=4.45`.
  - `sess_my8c9qfo_ec54` `(clip thật, góc chéo, 1,117 khung, 21 cú đánh)`: khớp `12/12` vạch (`mean_rate=0.9538`, `implied_height_m=1.815`, `inside_frac=0.993`, `opposite_halves_frac=0.984`, `unmeasured_frames=136`); `p1=47.59m`, `avg=1.76m/s`, `max=6.99m/s`, `kcal=3.77`; `p3=68.09m`, `avg=2.02m/s`, `max=5.95m/s`, `kcal=5.10`.
  - `cd frontend && npm run typecheck && npm run build && npm test`: `0` lỗi TS, `dist/hudRenderer.mjs` `46.9kb`, **`14/14` test Node OK** `(clip giả)`.
  - `python -m unittest discover -s tests -v`: **`103/103` tests OK** (`69.194s`, gồm `6/6` test trong [test_court_metric.py](file:///d:/BadmintonTracking/tests/test_court_metric.py)) `(clip giả)`.
  - Playwright `verify_m0.mjs` (`390x844`, `clip giả`): `SYNC_OK: frame_idx=90`, `HUD_OK`, đã xem [hud_390x844.png](file:///d:/BadmintonTracking/out/hud_390x844.png).
  - Ảnh kết xuất HUD trên `sess_my8vem0y_d596` tại khung `1500` `(clip thật)`: [side_meters_390x844.png](file:///d:/BadmintonTracking/out/side_meters_390x844.png) và [side_meters_854x480.png](file:///d:/BadmintonTracking/out/side_meters_854x480.png) đều hiện `A1 4.9 kcal 61.0m`, `B1 4.0 kcal 46.9m`, ẩn `SÂN 2D`, không còn `%` hay `TƯƠNG ĐỐI`.
  - Gói Kaggle: `badminton_ai_kaggle.zip` (`700.0 KB`, `90` tệp, có `ai_core/court_metric.py`, `0` tệp `weights/`), `kaggle_badminton_studio.ipynb` (`946.2 KB`).

## Khôi phục video & tiến trình đang chạy khi tải lại trang

- [x] **Sửa lỗi mất video đang xử lý/thiết lập khi F5 ([server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs), [app.py](file:///d:/BadmintonTracking/backend/app.py), [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx))**:
  - `formatJobResponse` trong [server.mjs](file:///d:/BadmintonTracking/frontend/server.mjs) và `get_process_status` trong [app.py](file:///d:/BadmintonTracking/backend/app.py) trả thêm `draft_id`, `videoUrl`, `video_version`, `mode`, `title`, `initial_players`, `anchor_frame_idx`.
  - [WorkspacePage.tsx](file:///d:/BadmintonTracking/frontend/src/pages/WorkspacePage.tsx) lưu mã job đang chạy (`smashlog_active_job_id`) và video đang thiết lập (`smashlog_active_draft`) vào `sessionStorage`, gọi `onSessionSaved(st.session_id)` ngay khi hoàn tất để ghim `?session=...` lên URL, và tự kiểm tra `/api/process-status` khi mở lại trang để khôi phục video, danh sách VĐV, thanh tiến độ và nút hủy.
- **Kiểm chứng**:
  - `npm run typecheck && npm run build`: `0` lỗi TS, `dist/hudRenderer.mjs` `49.8kb`.
  - `node --test frontend/tests/kaggle_proxy.test.mjs`: `2/2 OK` (sửa `videoPayload` -> `playbackLocation`).
  - `python -m unittest tests.test_production_backend tests.test_pipeline_and_backend -v`: `8/8 OK`.
  - Playwright `390x844`: `CLEAN_H1: Tải video trận đấu cầu lông`, `RELOAD_VIDEO_SRC: /api/sessions/sess_my8vem0y_d596/video`, `HAS_PROGRESS_STATUS: true`, `HAS_CANCEL_BTN: true`, `HAS_42_PCT: true`, `RELOAD_PERSISTENCE_OK`; đã xem ảnh [reload_processing_390x844.png](file:///d:/BadmintonTracking/out/reload_processing_390x844.png).
  - Gói Kaggle: `badminton_ai_kaggle.zip` (`695.7 KB`), `kaggle_badminton_studio.ipynb` (`940.6 KB`).

