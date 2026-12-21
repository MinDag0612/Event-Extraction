# Curated-v4 results

Open `summary.csv` for the selected epoch, DEV and TEST average F1, and links to the detailed metrics and prediction files. Scores are fractions from 0 to 1. The main TEST column uses ordinary decoding for SLMs. Constraint-based TEST results have their own columns when available.

Match predictions to DEV or TEST gold by `id` within the same dataset and split. The gold data is in `data/curated-v4/datasets/` at revision `200e1fd3c3f77b3b3634b771f98571e753789122`. OneIE and Text2Event predictions contain structured events. SLM TEST files store raw generated JSON in `prediction`.

The snapshot includes 25 completed runs. For Qwen BKEE, `dev-epoch-scores.csv` has DEV scores for epochs 1–7. The archived DEV prediction files cover epochs 1–4 and 7.

SeaLLMs BKEE uses epoch 10. The [resumed TEST run](https://www.kaggle.com/code/vietquan299/seallms-v3-7b-bkee-v4-test-2720/versions/2) retained 2,720 predictions and generated the remaining 1,322. The metrics cover all 4,042 sentences. The timing field covers only the resumed segment. SeaLLMs and Sailor2 DEV scores and predictions are available for the epochs archived in the completed Kaggle outputs.
