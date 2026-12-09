"""Generate deterministic LoS satellite replay files from a scenario YAML."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..scenarios import SATELLITE_CONFIG, load_config, project_path
from .los import generate_los_pass, los_env_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=SATELLITE_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--decision-hz", type=float)
    parser.add_argument("--duration-s", type=float)
    args = parser.parse_args()
    scenario = load_config(args.config)
    config = scenario.satellite()
    generation = scenario.generation
    if not generation:
        parser.error("the satellite YAML requires generation settings")
    split = generation["split"]
    if set(split) != {"train", "val", "test"} or not all(split.values()):
        parser.error("generation needs nonempty train, val and test seed lists")
    seeds = sorted(seed for part in split.values() for seed in part)
    args.out = project_path(args.out) if args.out else scenario.pool
    if args.decision_hz is None:
        args.decision_hz = generation["decision_hz"]
    if args.duration_s is None:
        args.duration_s = generation["duration_s"]
    budget = los_env_config()
    for field in ("pt_watt", "sigma2_watt", "gs_gain_db"):
        if getattr(config, field) != getattr(budget, field):
            parser.error(f"{field} disagrees with the dynamic LoS link budget")
    if any(type(seed) is not int or seed < 0 for seed in seeds) or len(seeds) != len(set(seeds)):
        parser.error("the three splits require distinct nonnegative integer seeds")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory for generated traces")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        trace = generate_los_pass(seed, decision_hz=args.decision_hz, duration_s=args.duration_s)
        path = args.out / f'pass_s{seed}.safetensors'
        trace.save(path)
        records.append({"seed": seed, "file": path.name, "samples": trace.t_len})
        print(f"{path}: H={tuple(trace.h.shape)}", flush=True)
    manifest = {"generator": "dynamic-los-beam-cluster-v1", "split": split, "records": records,
                "decision_hz": args.decision_hz, "duration_s": args.duration_s}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'Saved {len(records)} passes to {args.out}')


if __name__ == '__main__':
    main()
