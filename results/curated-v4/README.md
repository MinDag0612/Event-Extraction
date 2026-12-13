# Curated-v4 results

Open `summary.csv` for the selected epoch, DEV and TEST average F1, and links to the detailed metrics and prediction files. Scores are fractions from 0 to 1. The main TEST column uses ordinary decoding for SLMs. Constraint-based TEST results have their own columns when available.

Match predictions to DEV or TEST gold by `id` within the same dataset and split. The gold data is in `data/curated-v4/datasets/` at revision `200e1fd3c3f77b3b3634b771f98571e753789122`. OneIE and Text2Event predictions contain structured events. Phi and Qwen TEST files store raw generated JSON in `prediction`.

The snapshot includes 16 completed runs. Qwen BKEE is marked pending TEST.
