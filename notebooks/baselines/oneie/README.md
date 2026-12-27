# OneIE curated-v2 dùng để đối chiếu với Qwen2.5-7B LoRA

Giữ `use_global_features=False` cho VHE, BKEE, PHEE và GENEVA vì baseline curated-v2 hiện có dùng cấu hình này. Cách làm giữ cùng một biến thể OneIE trên bốn bộ khi đổi giao thức chọn checkpoint. Bài báo OneIE dùng điểm global để mô hình hóa tương tác giữa các thành phần của đồ thị. Kết quả cần ghi là **OneIE adaptation (global features off)**. Cần một ablation trên curated-v2 để đo tác động của cờ này. [Lin et al., ACL 2020](https://aclanthology.org/2020.acl-main.713/)

## Giao thức đối chiếu

| Dataset | TRAIN | DEV | TEST | Max subword quan sát được trên TRAIN / DEV / TEST |
| --- | ---: | ---: | ---: | --- |
| VHE | 3.267 | 406 | 397 | 281 / 156 / 467 |
| BKEE | 9.341 | 4.039 | 3.728 | 185 / 171 / 161 |
| PHEE | 2.853 | 949 | 961 | 145 / 109 / 132 |
| GENEVA | 1.874 | 766 | 930 | 166 / 130 / 136 |

- Train từ đầu với toàn TRAIN, tối đa 20 epoch. Chấm toàn DEV mỗi epoch. Smoke test là tiến trình riêng, dùng 32 TRAIN và 8 DEV để kiểm tra runtime trước khi khởi tạo lại model cho lượt chính.
- Dùng bộ chấm SLM trong `src/metrics` để tính micro F1 của TI, TC, AI, AC trên gold curated-v2. Avg F1 là trung bình cộng bốn điểm. Checkpoint có Avg F1 cao nhất được chọn, hòa điểm lấy epoch sớm hơn. Chấm toàn TEST một lần bằng checkpoint đã chọn.
- Early stopping có patience 3, threshold 0.001 trên thang 0–1 và bỏ qua đếm hụt ở hai epoch đầu. Mức cải thiện để đặt lại đếm phải lớn hơn 0.001 so với mốc early stopping. Một cải thiện nhỏ hơn ngưỡng vẫn có thể tạo best checkpoint.
- Đối chiếu với lượt Qwen2.5-7B LoRA dùng cùng dữ liệu curated-v2 và cùng quy tắc chọn checkpoint. Cùng số epoch tối đa và quy tắc chấm giúp so sánh giao thức đánh giá. Cần công bố riêng cấu hình tối ưu, mức độ biểu diễn nhãn ở adapter và thời gian của từng mô hình. Adapter OneIE chiếu gold sang đồ thị native khi train. DEV và TEST vẫn dùng toàn bộ gold gốc, kể cả các cấu trúc adapter không biểu diễn được đầy đủ.
- Chỉ ghi kết quả TEST của SLM lên cùng bảng sau khi đã xác nhận chính xác phiên bản split, metric và checkpoint được chọn. Các lượt SLM có lịch huấn luyện hoặc quy tắc chọn model khác cần ghi cấu hình thực tế.

## Cấu hình OneIE

| Mục | Giá trị |
| --- | --- |
| Encoder | `bert-base-multilingual-cased`, revision `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` |
| Global features / coreference | Tắt / tắt |
| Beam size | 5, giữ cấu hình OneIE curated-v2 đã dùng |
| Giới hạn input | 512 subword, gồm token đặc biệt. Max quan sát được là 467 |
| Optimizer | AdamW, gradient clipping 5.0 |
| LR mBERT / head | `1e-5` / `1e-3` |
| Weight decay mBERT / head | `1e-5` / `1e-3` |
| Lịch LR | Warmup 3 epoch, sau đó giảm tuyến tính trong lịch 20 epoch |
| Train micro-batch / accumulation | 1 / 8, tương đương 8 câu mỗi cập nhật trên 1 GPU, trừ nhóm cuối epoch |
| DEV/TEST prediction batch / seed | 4 / 42 |

512 là giới hạn **input encoder** của OneIE. Với Qwen, 256 là giới hạn **token mới sinh** để tạo JSON. Báo cáo giữ đúng vai trò của từng tham số. Beam 5 là cấu hình của biến thể curated-v2 và chưa có ablation beam trên bốn bộ.

## Chạy và xem kết quả

Từ thư mục gốc repo, tạo bốn notebook Kaggle bằng lệnh sau.

```sh
python3 notebooks/baselines/oneie/build_kaggle.py .kaggle-deploy/oneie-curated-v2-fair
```

Notebook xác minh checksum của bundle Kaggle trước khi train. Trong Output, mở `<DATASET>-full/epochs.jsonl` để xem DEV và thời gian train/chấm từng epoch, `dev-predictions/` để xem từng câu, và `scores.json` để xem best epoch và điểm DEV/TEST. `best.pt` dùng để suy luận. Runner hiện lưu trọng số best và các prediction DEV theo epoch. Một lượt bị ngắt giữa chừng cần chạy lại từ đầu để tái tạo lịch huấn luyện.
