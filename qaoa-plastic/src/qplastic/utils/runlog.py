import json
import time
from pathlib import Path

import yaml

RUNS = Path("results/runs")


def new_run(cfg):
    run_id = time.strftime("%Y%m%d-%H%M%S")
    d = RUNS / run_id
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (RUNS / "LATEST").write_text(run_id)
    return d


def resolve_run(name):
    if name == "latest":
        name = (RUNS / "LATEST").read_text().strip()
    return RUNS / name


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())
