# Kết nối Kaggle trong phần Cài đặt xử lý

## Kết nối với địa chỉ cố định

SmashLog đã lưu địa chỉ worker và hỗ trợ `KAGGLE_REMOTE_URL`. Dùng Cloudflare Tunnel có tên với một hostname cố định để tránh dán lại địa chỉ sau mỗi lần khởi động notebook. Notebook đọc token của tunnel từ Kaggle Secrets. Node gửi thông tin xác thực bằng Cloudflare Access service token từ cấu hình máy chủ. Cần một hostname do chủ dự án quản lý và cấu hình tunnel, Access cùng thông tin xác thực một lần. [Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/concepts/) · [Access service tokens](https://developers.cloudflare.com/cloudflare-one/access-controls/service-credentials/service-tokens/)

Thêm cấu hình thông tin xác thực phía Node cho toàn bộ yêu cầu đến worker, gồm kiểm tra sẵn sàng, upload và tải kết quả. Giao diện chỉ nhận trạng thái kết nối, giữ thông tin cấu hình nhạy cảm ở máy chủ. Kiểm chứng bằng một lần khởi động lại notebook rồi dùng cùng hostname để tải một clip thật ngắn và nhận JSON kết quả.

## Khởi động GPU từ SmashLog

Kaggle công bố thao tác `create_notebook_session` để cấp phiên tương tác, `get_notebook_session_status` để đọc trạng thái và `cancel_notebook_session` để dừng phiên. Trước khi làm nút **Khởi động GPU**, thử với notebook riêng tư để xác nhận cả đường chạy worker, báo sẵn sàng và khôi phục khi phiên hết hạn. Phần Cài đặt xử lý có thể hiển thị các trạng thái Đang khởi động, Sẵn sàng và Phiên đã kết thúc dựa vào phản hồi thực. [Kaggle MCP](https://www.kaggle.com/docs/mcp) · [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

Kaggle CLI cũng hỗ trợ đăng nhập OAuth và quy trình chạy theo lô với `kernels push`, `status`, `logs` và `output`. Phương án theo lô cần quản lý dữ liệu đầu vào riêng tư cho mỗi lần chạy, chờ notebook hoàn thành rồi tải kết quả. Có thể thử riêng nếu luồng chạy worker tương tác không đủ ổn định. [Xác thực Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) · [Lệnh Kaggle Kernels](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
