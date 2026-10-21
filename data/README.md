# Data

The datasets are not part of this repository.

## FreshRetailNet-50K

Run `python dfa/frn_download.py`, or download `data/train.parquet` and `data/eval.parquet` from
<https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K> into

```
data/frn50k/data/train.parquet
data/frn50k/data/eval.parquet
```

## VN2 inventory planning competition

Obtain the competition files from the organisers (<https://www.supchains.com/vn2-inventory-competition>)
and place them in

```
data/vn2-inventory-competition/Data/Week 0 - 2024-04-08 - Initial State.csv
data/vn2-inventory-competition/Data/Week 0 - In Stock.csv
data/vn2-inventory-competition/Data/Week 0 - Master.csv
data/vn2-inventory-competition/Data/Week 8 - 2024-06-03 - Sales.csv
```

Only these four files are read.
