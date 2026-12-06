# Ghi chú phương pháp chia VHE curated-v3

VHE không công bố danh sách TRAIN, DEV và TEST. Bài báo ghi 4.114 mẫu, trong khi file `event.json` phát hành có 4.111 mẫu. Đối chiếu ID xác nhận curated-v3 giữ đủ 4.111 mẫu qua adapter và unified. Chưa xác định được nguyên nhân chênh lệch với bài báo.

## Lý do chọn 80/10/10

Dành phần lớn dữ liệu để huấn luyện và giữ hai tập riêng để chọn checkpoint trên DEV và đánh giá cuối trên TEST. Tỷ lệ này kế thừa thiết lập VHE của curated-v2. TextEE dùng cùng tỷ lệ cho ACE05-en và RichERE, chia theo tài liệu. DocEE cũng dùng tỷ lệ này trong thiết lập normal, lấy mẫu theo loại sự kiện. Hai bài là tiền lệ cho tỷ lệ chia. Quy tắc gom theo văn bản của VHE do dự án chọn.

## Cách chia và kết quả

Chuẩn hóa khoảng trắng bằng `" ".join(text.split())`. Tính SHA-256 của chuỗi `"42\n" + normalized_text`, mã hóa UTF-8. Lấy 64 bit đầu của mã băm và lấy phần dư modulo 100. Gán phần dư 0–79 vào TRAIN, 80–89 vào DEV và 90–99 vào TEST. Các mẫu có cùng văn bản sau chuẩn hóa đi vào cùng một tập và đều được giữ lại. Đơn vị gom là văn bản trùng sau chuẩn hóa khoảng trắng.

| Phiên bản | TRAIN | DEV | TEST | Tổng |
| --- | ---: | ---: | ---: | ---: |
| curated-v2 | 3.267 | 406 | 397 | 4.070 |
| curated-v3 | 3.293 | 412 | 406 | 4.111 |

Mọi loại sự kiện xuất hiện trên DEV hoặc TEST đều có mặt trong TRAIN. Một mẫu không có sự kiện nằm trong TRAIN. Ba file split đã được tạo và đối chiếu đủ 4.111 ID. Khi triển khai, OneIE, Text2Event và các SLM dùng chung tập chia đã khóa. Ghi rõ phiên bản dữ liệu khi báo cáo các điểm cũ từ curated-v2.

## Nguồn trích dẫn

- Hoang et al. (2024), VHE. [Bài báo](https://aclanthology.org/2024.paclic-1.59.pdf) · [File dữ liệu phát hành](https://github.com/hoangthuytruc/vhe-dataset/blob/d5d7b03d016f1c25d33748424251cf346e5455bc/event-extraction/event.json)
- Huang et al. (2024), TextEE. [Phụ lục A, ACE05-en và RichERE](https://aclanthology.org/2024.findings-acl.760.pdf#page=15)
- Tong et al. (2022), DocEE. [Thiết lập normal](https://aclanthology.org/2022.naacl-main.291.pdf#page=6)
- Dự án. Báo cáo chuyển đổi OneIE VHE tại `.kaggle-deploy/history/runs/multi/VHE/native/conversion_report.json` trong workspace triển khai.
