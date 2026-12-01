# MARIDA feature selection with QAOA

This project benchmarks feature selection for marine-debris pixel classification in Sentinel-2 imagery. The first experiment compares a random forest using all 15 candidate features with the same model using five features selected by a random draw, exact QUBO search, or statevector-simulated QAOA. The candidate pool contains 11 Sentinel-2 bands and four computed indices.

## Reproduce the pilot

Download [MARIDA v1.0.0](https://zenodo.org/records/5151941) and extract it into `data/raw/marida_source` so that it contains `patches` and `splits`. This run used the patch, mask, and official split files from [the authors' Source Cooperative distribution](https://source.coop/ntua/marida). The release uses class ID 1 for marine debris. The floating debris index follows [MARIDA's reference random forest code](https://github.com/marine-debris/marine-debris.github.io/blob/8de83a3394edfbe867d9fa825439666369ec6282/semantic_segmentation/random_forest/engineering_patches.py#L42-L49).

From the project root, using the existing Mac environment in the parent directory:

```sh
../.venv/bin/python -m pip install . pytest
export PYTHONPATH=src
../.venv/bin/python -m pytest -q
../.venv/bin/python scripts/01_extract_pixels.py \
  --root data/raw/marida_source/patches --splits-dir data/raw/marida_source/splits
../.venv/bin/python scripts/05_run_first_experiment.py \
  --seed 0 --reps 1 --out results/tables/marida_pilot_rerun.json
```

On the PC, use the existing parent environment's `..\venv\Scripts\python.exe` in place of `../.venv/bin/python` and set `$env:PYTHONPATH = 'src'` in PowerShell. The experiment output path must be new. Raw data and generated pixel tables stay local.

## Protocol

- Train and test patches follow the official scene-disjoint splits. The model uses all 15 MARIDA labels and is evaluated on annotated test pixels. Feature relevance and redundancy use a capped per-class sample drawn only from the training split.
- Each method uses the same seed, the same 300,000-pixel training sample, and the same 125-tree random forest settings. The validation split is held aside. The reported F1 is the held-out class-1 F1, and the JSON also includes macro F1 and debris IoU.
- The energy gap is the selected subset's QUBO energy minus the minimum from enumerating all 3,003 five-feature subsets. Selection runtime is wall time for each selector. The JSON reports shared QUBO construction and classifier fit/prediction/scoring times separately. The all-feature baseline has no selection runtime or five-feature energy gap.
- QAOA uses a 15-qubit statevector simulator, one layer, a COBYLA evaluation budget of 300, and 1,024 final bitstring samples. The JSON shows the raw sampled subset and whether it needed a cardinality repair. This pilot uses one seed and one depth.

## First run

| Features | Marine-debris F1 | QUBO energy gap | Selection wall time | Classifier wall time |
| --- | ---: | ---: | ---: | ---: |
| All 15 | 0.7641 | — | — | 5.404 s |
| Random 5 | 0.5785 | 2.904396 | 0.053 ms | 3.234 s |
| Exact QUBO 5 | 0.6206 | 0.000000 | 4.878 ms | 4.610 s |
| QAOA 5 | 0.6206 | 0.000000 | 61.799 ms | 4.616 s |

Exact QUBO and QAOA selected B1, B12, NDVI, NDMI, and FDI. The sampled QAOA subset already had five features and required no repair. The full-feature classifier had the highest debris F1. The five-feature QUBO optimum is defined by the selection objective, while F1 measures downstream classification.

The downloaded class masks contain 194,863 labeled test pixels, including 381 marine-debris pixels, across 359 test patches from 15 scenes. The [paper](https://doi.org/10.1371/journal.pone.0262247) reports 194,843 test pixels for those 359 patches. This experiment uses the labels in the downloaded masks.
