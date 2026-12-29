# Kế hoạch sửa tracking và nhận diện cú đánh trong SmashLog

## Đối chiếu bản ghi ngày 21/11/2026

Đã xem các khung hình trong bản quay màn hình dài khoảng 63 giây và đối chiếu đồng hồ, chỉ số frame trên HUD với kết quả phiên `sess_mwnjg5em`. Các mốc dưới đây dùng đồng hồ của **video trận gốc** để có thể tua lại. [Ảnh đối chiếu từ bản ghi](../out/review_recording_nov21.jpg)

| Mốc video trận | Dấu hiệu trên clip thật | Ý nghĩa khi sửa |
|---|---|---|
| 0:16,12 | B2 còn tọa độ chân trên sân nhưng thiếu khung người. | Vòng chân có thể xuất hiện dù tracker không xác nhận được người ở frame đó. |
| 0:16–1:14 | Trong 4.963 mẫu VĐV/frame có cả khung người và hai tọa độ chân, khoảng cách giữa tâm vòng chiếu lại lên ảnh và điểm chân do pipeline xuất có trung vị 1,7 px, phân vị 95 là 9,5 px ở độ phân giải gốc. Có thêm 122 mẫu còn tọa độ sân nhưng thiếu khung người. | Đây là độ lệch giữa hai đầu ra của hệ thống. Để biết lệch giày thật bao nhiêu, cần đối chiếu với điểm đế giày chấm tay. |
| Khoảng 0:47 và 0:57,88 | Có vệt vàng dài khi cầu đổi hướng. Ở khung cận cảnh 0:57,88, cả bốn VĐV thiếu khung người nhưng dữ liệu cầu vẫn báo nhìn thấy. | Cần kiểm riêng vị trí cầu và điều kiện để vẽ vệt. Một điểm báo nhìn thấy chưa chứng minh tracker bắt đúng cầu. |
| 0:16–1:14 và 3:26–3:30 | Đoạn đầu có 47 cú do AI ghi, gồm 34 Clear và một Smash ở 0:32,96. Đoạn 3:26–3:30 đã báo trước đó có bốn Clear. | Đây là phân bố dự đoán. Cần chấm cả các điểm chạm bị bỏ qua để đo số Smash bỏ sót. |

## Thứ tự triển khai và kiểm chứng

| Bước | Thay đổi dự kiến | Kiểm chứng trước khi chuyển bước |
|---|---|---|
| 1. Lập bộ đối chiếu | Trên video gốc, lấy các đoạn cầu nhanh, đồng đội giao nhau, bật nhảy, đổi góc quay và pha quanh 3:27,56. Đánh dấu danh tính, điểm giày chạm sàn, tâm cầu khi nhìn rõ, frame chạm vợt, người đánh và loại cú. Ghi riêng frame bị che và cú chưa xác định. | Đóng băng đầu ra hiện tại làm mốc so sánh. Chỉ hiệu chỉnh trên `real_dev_*`. Giữ riêng clip và nhãn test. |
| 2. Sân và danh tính VĐV | Trong `court.py`, `players.py` và `pipeline.py`, kiểm tra góc toàn sân còn khớp các vạch sau mỗi lần chuyển cảnh. Dừng phép chiếu khi sang cận cảnh. Kiểm đường ghép ID qua lúc đồng đội cắt ngang, dùng chuyển động, pose và đặc điểm trang phục đang có. Chỉ nối lại khi đủ bằng chứng. | Trên cùng đoạn đã chấm, đếm đổi ID, số frame mất người và thời gian bắt lại, tách sân gần và sân xa. Kiểm tra ID xuyên suốt pha bóng. |
| 3. Vòng chân trên mặt sàn | HUD đã chiếu vòng tròn theo phối cảnh. Tách điểm tiếp sàn phục vụ HUD khỏi quỹ đạo làm mượt phục vụ thống kê. Neo vòng theo chân trụ, ngắt khi mất điểm tựa hoặc nhảy. Làm nét vòng mảnh hơn theo phối cảnh và che đoạn viền giao với giày khi có đủ thông tin. | Đo độ lệch tâm vòng tới điểm tiếp sàn chấm tay và độ rung khi đứng yên. Xem lại ở tốc độ thường, chụp Playwright 390×844 ở tư thế đứng, chùng chân và bật nhảy. |
| 4. Tâm cầu và vệt cầu | Trong `shuttle.py`, so các điểm TrackNet đo trực tiếp với điểm sau nội suy, nhất là trước và sau cú đập. Truyền nguồn gốc điểm sang HUD. Ngắt vệt tại chuyển cảnh, khi mất dấu hoặc khi chuyển động chưa được xác nhận. | Đo sai số tâm cầu trên frame nhìn rõ, tỷ lệ mất cầu và số điểm dương giả trên frame cầu khuất. Kiểm trước và sau từng lần chạm. Đo thêm thời gian xử lý cùng clip trên cùng cấu hình GPU. |
| 5. Điểm chạm và loại cú | Trong `shots.py`, kiểm các ứng viên tiếp xúc bị gộp bởi khoảng cách thời gian tối thiểu. Dùng vị trí vợt/cổ tay và chuyển hướng cầu để tách cú đập với cú đỡ nhanh kế tiếp. Sau đó đối chiếu hướng cầu rời vợt, độ cao tiếp xúc và quỹ đạo cho từng loại cú. Giữ nhãn chưa phân loại hoặc tốc độ null khi thiếu bằng chứng. | Ghép mỗi điểm chạm dự đoán với tối đa một nhãn tay theo dung sai frame chốt trên dev. Báo precision/recall điểm chạm, tỷ lệ gán đúng người, ma trận nhầm loại cú và precision/recall Smash. Đếm cả Smash không có bản ghi chạm. |

Mỗi bước chia thành thay đổi nhỏ có test hồi quy. Nếu cần bổ sung trạng thái quan sát hoặc điểm tiếp sàn vào JSON, cập nhật đồng thời schema, mock, fixtures và kiểu TypeScript. Chỉ chọn bản đưa lên Kaggle sau khi so trước/sau trên cùng clip, xác nhận cải thiện trên dữ liệu giữ riêng và ghi thời gian xử lý. Hiện workspace có video gốc và kết quả đã lưu. Đầu vào còn thiếu để nghiệm thu là nhãn tay trên clip thật.

## Dữ liệu cần để nghiệm thu

Trong `gt_shots`, dùng `frame` tương đối với clip đã cắt, `player_id` theo danh tính đã gán và `shot_type` theo danh sách trong schema. Ghi cả các cú chưa xuất hiện trong nhật ký. Nếu không xác định được người hoặc loại, có thể để trống trường tương ứng. Precision Smash chỉ được tính khi mọi điểm chạm trong đoạn có nhãn loại cú.

`evaluate_shots` ghép mỗi dự đoán với tối đa một nhãn tay dựa trên khoảng cách giữa các frame. Trình đánh giá báo tỷ lệ nhận đúng người tại các điểm chạm đã ghép, cùng precision và recall Smash. Sai số tốc độ cần số đo tham chiếu độc lập trên cùng cú. Vị trí giày, tâm cầu và danh tính qua chuỗi frame cần nhãn riêng để đánh giá tracking.
