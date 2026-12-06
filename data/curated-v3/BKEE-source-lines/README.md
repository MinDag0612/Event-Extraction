# BKEE với số mẫu khớp công bố

Bài báo BKEE, mục 2.1, công bố 1.066 tài liệu và 21.318 câu.
Ba file trong thư mục này giữ 21.318 bản ghi từ bản BRAT phát hành,
theo split gốc và không gộp các dòng. Đối chiếu số lượng trên các dòng
có ít nhất một ký tự trước dấu xuống dòng cho kết quả khớp bài báo.
Cách đếm này giữ cả 19 dòng chỉ có ký tự U+00A0. Bài báo không nêu
cụ thể quy ước cho những dòng đó.

| Split | Tài liệu | Bản ghi |
| --- | ---: | ---: |
| TRAIN | 632 | 12.601 |
| DEV | 223 | 4.675 |
| TEST | 211 | 4.042 |

Bản tài liệu đầy đủ nằm trong thư mục BKEE cùng cấp. Trường
`document_events` giữ annotation theo tọa độ tài liệu, gắn với dòng
chứa đầu trigger. Converter hiện tại cần hỗ trợ cấu trúc này và các
dòng chỉ có khoảng trắng trước khi dùng cho OneIE và Text2Event.

[Bài báo BKEE, mục 2.1](https://aclanthology.org/2024.lrec-main.217.pdf#page=2)
