# Curated-v5 SLM results

Each row links to the model outputs and the final Kaggle session. The selected epoch maximizes full DEV average F1 across TI, TC, AI and AC. TEST uses ordinary greedy decoding on 406 VHE or 968 PHEE sentences. Scores range from 0 to 1.

| Model | Dataset | DEV epochs | Best epoch | DEV Avg F1 | TEST Avg F1 | Source |
|---|---|---:|---:|---:|---:|---|
| [phi-4-mini](phi-4-mini/phee/) | PHEE | 8 | 5 | 0.5061 | 0.5048 | [Kaggle](https://www.kaggle.com/code/phammily/phi-4-mini-phee-lora-curatedv5-resume-2900/versions/2) |
| [phi-4-mini](phi-4-mini/vhe/) | VHE | 10 | 7 | 0.5117 | 0.4776 | [Kaggle](https://www.kaggle.com/code/thuyngan0407/phi-4-mini-vhe-lora-curatedv5/versions/1) |
| [qwen2.5-7b](qwen2.5-7b/phee/) | PHEE | 10 | 10 | 0.5608 | 0.5550 | [Kaggle](https://www.kaggle.com/code/masterolway/qwen2-5-7b-phee-v5-resume-2179/versions/1) |
| [qwen2.5-7b](qwen2.5-7b/vhe/) | VHE | 8 | 5 | 0.5044 | 0.4780 | [Kaggle](https://www.kaggle.com/code/masterolway/qwen2-5-7b-vhe-lora-curatedv5/versions/1) |
| [qwen3-4b](qwen3-4b/phee/) | PHEE | 5 | 2 | 0.4741 | 0.4652 | [Kaggle](https://www.kaggle.com/code/thyphan3101/qwen3-4b-phee-v5-resume-1800/versions/1) |
| [qwen3-4b](qwen3-4b/vhe/) | VHE | 10 | 7 | 0.5242 | 0.4961 | [Kaggle](https://www.kaggle.com/code/xuanquangvo/qwen3-4b-vhe-v5-resume-4120/versions/1) |
| [sailor2-8b](sailor2-8b/phee/) | PHEE | 10 | 8 | 0.4867 | 0.4824 | [Kaggle](https://www.kaggle.com/code/thyphan3101/sailor2-8b-phee-v5-resume-3542/versions/1) |
| [sailor2-8b](sailor2-8b/vhe/) | VHE | 10 | 7 | 0.4853 | 0.4677 | [Kaggle](https://www.kaggle.com/code/xuanquangvo/sailor2-8b-vhe-v5-resume-4120/versions/1) |
| [seallms-v3-7b](seallms-v3-7b/phee/) | PHEE | 10 | 9 | 0.5535 | 0.5439 | [Kaggle](https://www.kaggle.com/code/thyphan3101/seallms-v3-7b-phee-v5-resume-2150/versions/1) |
| [seallms-v3-7b](seallms-v3-7b/vhe/) | VHE | 8 | 5 | 0.5023 | 0.4904 | [Kaggle](https://www.kaggle.com/code/phammily/seallms-v3-7b-vhe-lora-curatedv5/versions/1) |

## Files

- `epochs.jsonl` contains one DEV metrics record per completed epoch, including the earlier sessions of resumed runs.
- `dev-epochs/epoch-NN.jsonl` contains predictions for each DEV epoch. The selected epoch is also stored at the dataset folder root with its metrics.
- `test-ordinary-*` contains the main TEST predictions and scores. Where available, `test-schema-*` records a separate constrained decoding run.
- Timing fields for resumed sessions can cover only a segment of an epoch or evaluation.

Predictions were checked against the split IDs and rescored using the [shared evaluator](../../../src/metrics/) and the [PHEE splits](../../../data/PHEE/) and [VHE splits](../../../data/VHE/). The Qwen3-4B PHEE metrics for epochs 1–4 come from the [initial session](https://www.kaggle.com/code/xuanquangvo/qwen3-4b-phee-lora-curatedv5/versions/1).
