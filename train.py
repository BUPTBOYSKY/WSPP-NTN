"""Train PPO for the selected scenario and save its validation-selected checkpoint."""

import argparse
import math

import torch

from src.scenarios import UAV_CONFIG, load_config, project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=UAV_CONFIG)
    parser.add_argument("--out", help="fresh run directory, relative to the project")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reward-metric", "--spec-reward", choices=("mean_user_mbps",),
                        help="UAV training and validation objective in Mbit/s")
    parser.add_argument("--device")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--episodes", type=int, help="complete training episodes")
    budget.add_argument("--updates", "--iters", type=int, help="PPO rollout/update iterations")
    parser.add_argument("--batch", "--envs", type=int, help="parallel environments")
    parser.add_argument("--rollout-steps", type=int, help="satellite iteration budget only")
    parser.add_argument("--validate-every", type=int)
    args = parser.parse_args()
    try:
        scene = load_config(args.config)
        settings = scene.ppo
        if args.reward_metric and scene.kind != "uav":
            raise ValueError("--reward-metric requires a UAV scenario")
        run = project_path(args.out or settings["output"])
        seed = settings["seed"] if args.seed is None else args.seed
        device = args.device or settings["device"]
        interval = (
            settings["validate_every"] if args.validate_every is None else args.validate_every
        )
        torch.set_num_threads(1)
        torch.empty(0, device=device)
        if scene.kind == "satellite":
            from src.solver.satellite_training import episode_schedule, train

            episodes = args.episodes
            if args.updates is None and episodes is None:
                episodes = settings["episodes"]
            if episodes is not None:
                if args.rollout_steps is not None:
                    raise ValueError("--episodes uses every decision in each satellite pass")
                updates, batch, steps = episode_schedule(
                    episodes, args.batch, scene.pool / "manifest.json"
                )
            else:
                updates = args.updates
                batch = 128 if args.batch is None else args.batch
                steps = 2048 if args.rollout_steps is None else args.rollout_steps
            options = argparse.Namespace(
                iters=updates,
                batch=batch,
                rollout_steps=steps,
                epochs=settings["epochs"],
                minibatch=settings["minibatch"],
                hidden=settings["hidden"],
                lr=settings["lr"],
                eval_every=interval,
                seed=seed,
                device=device,
                episodes=episodes,
            )
            train(run, scene.satellite(), scene.pool, options)
        else:
            from src.solver.uav_ppo import train

            if args.rollout_steps is not None:
                raise ValueError("UAV rollouts use the mission length in the scenario")
            envs = settings["envs"] if args.batch is None else args.batch
            updates = settings["updates"] if args.updates is None else args.updates
            if args.episodes is not None:
                if args.batch is None:
                    envs = math.gcd(envs, args.episodes)
                if envs < 1 or args.episodes < 1 or args.episodes % envs:
                    raise ValueError("--episodes must be positive and divisible by --batch")
                updates = args.episodes // envs
            train(
                run,
                scene.uav(),
                seed=seed,
                updates=updates,
                envs=envs,
                validate_every=interval,
                hidden=settings["hidden"],
                device=device,
                spec_reward=args.reward_metric or settings["reward_metric"],
            )
        print(f"Saved the validation-selected policy to {run}")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
