# Curated-v5 baseline results

DEV and TEST values are average F1 across TI, TC, AI and AC. The best epoch in each run was selected on DEV.

| Model | Dataset | Best epoch | DEV Avg F1 | TEST Avg F1 | Kaggle run |
|---|---|---:|---:|---:|---|
| OneIE-mBERT | VHE | 7 | 67.29% | 68.50% | [thuyngan0407](https://www.kaggle.com/code/thuyngan0407/baseline-oneie-vhe-curatedv5) |
| OneIE-mBERT | PHEE | 9 | 62.84% | 61.52% | [phammily](https://www.kaggle.com/code/phammily/baseline-oneie-phee-curatedv5) |
| Text2Event | VHE | 9 (full) | 68.07% | 66.54% | [phammily](https://www.kaggle.com/code/phammily/baseline-text2event-vhe-curatedv5) |
| Text2Event | PHEE | 11 (full) | 69.02% | 67.64% | [phammily](https://www.kaggle.com/code/phammily/baseline-text2event-phee-curatedv5) |

For Text2Event VHE, the archive uses the run with the higher observed TEST Avg F1 as requested. The [other run](https://www.kaggle.com/code/vietquan299/baseline-text2event-vhe-curatedv5) scored 69.03% DEV and 65.99% TEST. Report this TEST-based choice when citing the archived run.

OneIE includes DEV metrics by epoch and the selected checkpoint's DEV and TEST predictions. Text2Event includes epoch metrics and predictions from the training stages and the final TEST artifacts.
