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
- [ ] **Task R0.5 (Đã xong phần video mẫu tham chiếu — Đang chờ 5 clip thật không HUD)**:
  - [x] Đã lưu video mẫu vào `fixtures/reference/reference_match.mp4`, trích xuất đủ 12 ảnh theo giây `fixtures/reference/sec_00.jpg` → `sec_11.jpg`, và dựng [`fixtures/reference_hud.json`](file:///d:/BadmintonTracking/fixtures/reference_hud.json) khớp 12 mốc giây ở Bảng mục 4 (qua `python -m schema.validate fixtures/reference_hud.json` và `tests/test_r0_5_reference_hud.py` `OK`).
  - [ ] **ĐANG CHỜ NGƯỜI DÙNG**: Copy 5 clip trận đấu thật **không có HUD** (`real_dev_01..03`, `real_test_01..02`) vào `fixtures/clips/` (và `real_walk_test` vào `fixtures/` khi sẵn sàng).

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

## Kết quả `python -m eval.run --split dev` hiện tại

- **Bảng 1 (`synthetic` — Hồi quy đơn vị, KHÔNG tính đạt cổng nghiệm thu)**:
  - Sân: `0.000 m (clip giả)` | Người chơi: `100.0% & 0 lần (clip giả)` | Quãng đường: `13.53 m / 0.97% (clip giả)` | Quả cầu: `100.0% (clip giả)` | Cú đánh: `P=1.00, R=1.00 (clip giả)` | Đồng bộ Web: `0 frame (clip giả)`.
- **Bảng 2 (`real` — Cổng nghiệm thu chính thức)**:
  - Toàn bộ 7 mô-đun: **`BLOCKED (clip thật: thiếu real_dev_01, real_dev_02, real_dev_03)`**.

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
