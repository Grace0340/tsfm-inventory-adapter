"""Download the FreshRetailNet-50K parquet files from Hugging Face into data/frn50k/data."""
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent.parent / "data" / "frn50k"
OUT.mkdir(parents=True, exist_ok=True)
for split in ["train", "eval"]:
    path = hf_hub_download("Dingdong-Inc/FreshRetailNet-50K", f"data/{split}.parquet", repo_type="dataset", local_dir=OUT)
    df = pd.read_parquet(path, columns=["store_id", "product_id", "dt"])
    print(split, path, df.shape, df["dt"].min(), df["dt"].max())
