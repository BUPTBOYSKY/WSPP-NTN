"""Evaluate the LLM policy and its PPO baseline on the same held-out samples."""

import argparse
import json

import torch

from src.scenarios import UAV_CONFIG, load_config, project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=UAV_CONFIG)
    parser.add_argument("--compare", nargs="+", default=["llm", "ppo"], metavar="METHOD[=PATH]",
                        help="llm or ppo, optionally followed by an explicit policy path")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", help="optional path for the comparison JSON")
    args = parser.parse_args()
    try:
        scene = load_config(args.config)
        defaults = {"llm": scene.llm["output"], "ppo": scene.ppo["output"]}
        runs = {}
        for entry in args.compare:
            method, _, path = entry.partition("=")
            if method not in defaults or method in runs:
                parser.error("choose llm and/or ppo once each")
            runs[method] = project_path(path or defaults[method])
        torch.set_num_threads(1)
        if scene.kind == "satellite":
            from src.satellite.comparison import compare
        else:
            from src.uav.comparison import compare
        result = compare(scene, runs, args.split, args.device)
        print(f"{scene.kind} / {args.split}, {len(result['seeds'])} seeds")
        print(f"Objective: {result['primary_metric']} ({result['unit']})")
        for name, metrics in result["policies"].items():
            print(name, json.dumps(metrics, allow_nan=False))
        if args.out:
            path = project_path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
