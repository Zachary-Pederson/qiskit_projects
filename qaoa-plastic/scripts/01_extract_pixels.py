"""One-time, slow step: GeoTIFF patches -> data/interim/pixels.parquet."""
import argparse

from qplastic.data.marida import extract

p = argparse.ArgumentParser()
p.add_argument("--root", required=True, help="folder containing the MARIDA patches")
p.add_argument("--splits-dir", required=True, help="folder containing train_X.txt etc.")
p.add_argument("--out", default="data/interim/pixels.parquet")
a = p.parse_args()

df = extract(a.root, a.splits_dir, a.out)
print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
