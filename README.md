# Perishable replenishment

How much should a store order when yesterday's sales were cut short by an empty shelf?

Work in progress.

## Data

FreshRetailNet-50K, Dingdong-Inc, CC BY 4.0
(https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). The raw files are not
redistributed here. Put `train.parquet` and `eval.parquet` in a folder and point the
environment variable `SHELFLIFE_DATA` to it.
