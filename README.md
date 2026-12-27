# Event Extraction

Dự án trích xuất sự kiện từ văn bản trên bốn bộ dữ liệu BKEE, GENEVA, PHEE và VHE. Các thí nghiệm so sánh hai baseline OneIE và Text2Event với các mô hình ngôn ngữ tinh chỉnh bằng LoRA.

## Thông tin đồ án

- **Trường** — Đại học Tôn Đức Thắng
- **Khoa** — Công nghệ Thông tin
- **Ngành** — Kỹ thuật phần mềm
- **Tác giả**
  - Tôn Minh Đăng — MSSV 523H0011
  - Phan Việt Quan — MSSV 523H0082
- **Giảng viên hướng dẫn** — ThS. Dung Cam Quang
- **Năm học** — 2026–2027

## Cấu trúc thư mục

- `data/` — Dữ liệu đã chuẩn hóa để huấn luyện và đánh giá.
  - `BKEE/`, `GENEVA/`, `PHEE/`, `VHE/` — Mỗi bộ có `train.jsonl`, `dev.jsonl` và `test.jsonl`.
- `src/` — Mã nguồn dùng chung cho dự án.
  - `adapter/` và `unified_format/` — Chuyển đổi dữ liệu về định dạng sự kiện thống nhất.
  - `baselines/` — Mã chuẩn bị dữ liệu, huấn luyện và suy luận cho các baseline.
  - `metrics/` — Tính precision, recall và F1 cho các tác vụ trích xuất sự kiện.
- `results/` — Dự đoán và điểm đánh giá đã lưu.
  - `baseline/` trong từng bộ kết quả — Kết quả của OneIE và Text2Event.
  - `slm/` trong từng bộ kết quả — Kết quả của các mô hình ngôn ngữ. Thư mục theo mô hình và bộ dữ liệu chứa dự đoán Dev theo epoch (nếu có) và kết quả Test của checkpoint đã chọn.
- `model/` — Notebook huấn luyện và suy luận theo mô hình.
  - `notebooks/train_and_prediction/` — Notebook huấn luyện và tạo dự đoán.
  - `notebooks/evaluation/` — Notebook đánh giá checkpoint.
- `notebooks/` — Notebook xử lý dữ liệu, thí nghiệm baseline và phân tích.
  - `adapters/` — Ví dụ chuyển đổi dữ liệu.
  - `baselines/` và `experiments/` — Notebook chạy baseline và các thí nghiệm bổ sung.
  - `metrics/` — Notebook chấm điểm và phân tích kết quả.
- `configs/` và `scripts/` — Cấu hình và lệnh chạy các thí nghiệm.
- `docs/` và `reports/` — Tài liệu kỹ thuật và báo cáo kết quả bổ sung.

## Hướng dẫn sử dụng thư mục bản nộp

1. Sao chép hoặc giải nén toàn bộ thư mục mã nguồn vào máy. Mở terminal tại thư mục chứa `README.md`.
2. Muốn xem kết quả đã lưu, mở `results/` và chọn mô hình cùng bộ dữ liệu cần xem.
3. Muốn kiểm tra lại điểm trên máy cá nhân, làm theo mục **Chấm lại dự đoán có sẵn**. Ví dụ chạy trên CPU.
4. Muốn huấn luyện hoặc suy luận lại, làm theo mục **Chạy notebook huấn luyện** để chọn notebook và chuẩn bị môi trường phù hợp.

## Cài đặt

Chạy các lệnh từ thư mục gốc của repo. Môi trường dự án dùng Python 3.11 và [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

Có thể chạy ví dụ chấm điểm bên dưới bằng Python 3.11 trực tiếp vì ví dụ chỉ dùng thư viện chuẩn và bộ chấm điểm trong repo.

## Dữ liệu bản nộp

| Bộ dữ liệu | Thư mục | Train | Dev | Test |
| --- | --- | ---: | ---: | ---: |
| BKEE | [`data/BKEE/`](data/BKEE/) | 12.601 | 4.675 | 4.042 |
| GENEVA | [`data/GENEVA/`](data/GENEVA/) | 1.968 | 783 | 933 |
| PHEE | [`data/PHEE/`](data/PHEE/) | 2.898 | 961 | 968 |
| VHE | [`data/VHE/`](data/VHE/) | 3.293 | 412 | 406 |

Mỗi thư mục chứa `train.jsonl`, `dev.jsonl` và `test.jsonl`. Mỗi dòng là một mẫu gồm ID, văn bản và nhãn sự kiện. Dùng Train để huấn luyện, Dev để chọn checkpoint và Test để báo cáo điểm. Các tệp đã có trong Git, có thể dùng ngay sau khi clone.

## Chấm lại dự đoán có sẵn

Ví dụ dưới đây chấm Qwen3-4B trên VHE Test bằng [bộ chấm điểm của dự án](src/metrics/). Lệnh ghép dự đoán với nhãn theo ID và in precision, recall, F1 cho TI, TC, AI và AC. Bước này chạy trên CPU và dùng dự đoán đã lưu trong [`results/`](results/).

```bash
python3 - <<'PY'
import json
from pathlib import Path

from src.metrics.evaluator import Evaluator


def load_by_id(path):
    samples = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            sample_id = sample["id"]
            if sample_id in samples:
                raise ValueError(f"ID trùng trong {path}: {sample_id}")
            samples[sample_id] = sample
    return samples


def parse_prediction(text):
    try:
        prediction = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"events": []}
    if isinstance(prediction, dict) and isinstance(prediction.get("events"), list):
        return prediction
    return {"events": []}


gold = load_by_id(Path("data/VHE/test.jsonl"))
prediction_path, = Path("results").glob(
    "*/slm/qwen3-4b/vhe/test-ordinary-predictions.jsonl"
)
saved = load_by_id(prediction_path)
if gold.keys() != saved.keys():
    raise ValueError("Danh sách ID của dự đoán và nhãn không khớp")

predictions = [parse_prediction(saved[sample_id]["prediction"]) for sample_id in gold]
scores = Evaluator().evaluate_on_all_sample(predictions, list(gold.values()))
print(json.dumps(scores, indent=2))
PY
```

Kết quả mẫu trên 406 mẫu VHE Test có F1 lần lượt **48,07** (TI), **44,10** (TC), **54,66** (AI) và **51,63** (AC) trên thang 0–100.

## Chạy notebook huấn luyện

1. **SLM.** Chọn notebook theo model và bộ dữ liệu trong [`model/`](model/). Mở notebook trong Kaggle hoặc Colab theo môi trường ghi trong notebook, bật GPU và bật Internet nếu cần tải trọng số. Kiểm tra ô cấu hình đầu vào, thư mục kết quả và checkpoint trước khi chạy. Một số notebook được lưu theo cấu hình của lần chạy gốc và kiểm tra checksum dữ liệu. Khi tái lập một lần chạy gốc, dùng đúng đầu vào mà notebook yêu cầu. Khi chạy thí nghiệm mới với dữ liệu bản nộp, cấu hình loader dùng ba split trong `data/<DATASET>/` và đối chiếu checksum với các tệp đó.
2. **OneIE.** Mở notebook tương ứng trong [`notebooks/baselines/`](notebooks/baselines/), gắn bundle OneIE có manifest mà notebook yêu cầu và chạy chế độ `check`. Khi kiểm tra thành công, bật GPU và chạy `smoke`, sau đó trỏ `SMOKE_RUN` đến kết quả smoke và chọn `full`. Xem [hướng dẫn cấu hình OneIE](docs/ONEIE_CURATED.md).
3. **Text2Event.** Mở notebook `Text2Event_*` theo bộ dữ liệu trong [`notebooks/experiments/`](notebooks/experiments/). Gắn các artifact được liệt kê ở ô cấu hình đầu notebook, gồm runtime, dữ liệu đã chuyển sang định dạng Text2Event và checkpoint khởi tạo nếu notebook yêu cầu. Chạy các ô kiểm tra đầu vào trước khi huấn luyện hoặc suy luận.

Các bundle và trọng số huấn luyện cần được cung cấp riêng theo cấu hình notebook. Dùng ví dụ chấm điểm để kiểm tra kết quả lưu trong repo mà không cần tải các artifact đó.

Để tái lập notebook phân tích dùng đường dẫn dữ liệu cũ, lấy snapshot trước khi dọn thư mục và đặt `EE_ARCHIVE` trỏ tới thư mục checkout đó. [Snapshot thí nghiệm](https://github.com/MinDag0612/Event-Extraction/tree/e4734e79f5bec76f2f4145de8750eb76cf446952)
