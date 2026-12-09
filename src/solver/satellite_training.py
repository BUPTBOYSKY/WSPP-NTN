"""Train the satellite Dirichlet PPO on the seed-disjoint replay pool."""

import json
import math
from argparse import Namespace
from pathlib import Path

import torch

from ..satellite.env import BatchedRSMAEnv, EnvConfig
from ..satellite.evaluate import evaluate, load_split, load_traces, split_traces
from ..scenarios import relative_path
from .ppo import DirichletPPO, collect_rollout


def episode_schedule(
    episodes: int, batch: int | None, manifest_path: Path
) -> tuple[int, int, int]:
    """Use one full pass per rollout so completed training episodes are exact."""
    batch = math.gcd(100, episodes) if batch is None else batch
    if episodes <= 0 or batch <= 0 or episodes % batch:
        raise ValueError("--episodes must be positive and divisible by --batch")
    manifest = json.loads(manifest_path.read_text())
    lengths = {record["samples"] for record in manifest["records"]}
    if len(lengths) != 1 or next(iter(lengths)) <= 0:
        raise ValueError("Episode counting requires equal, positive trace lengths")
    return episodes // batch, batch, next(iter(lengths))


def train(run: Path, config: EnvConfig, pool: Path, args: Namespace) -> dict:
    """Select the actor by validation reward. The evaluation entry owns final testing."""
    device = args.device
    torch.empty(0, device=device)
    if min(args.iters, args.batch, args.rollout_steps, args.epochs, args.minibatch,
           args.hidden, args.eval_every) < 1 or args.batch * args.rollout_steps < 2:
        raise ValueError("positive budgets and at least two rollout samples are required")
    if args.seed < 0 or args.lr <= 0:
        raise ValueError("use a nonnegative seed and positive learning rate")
    run.mkdir(parents=True, exist_ok=False)
    checkpoint = run / "policy.pt"
    split = split_traces(load_traces(pool), load_split(pool))
    split_seeds = {
        name: sorted({int(trace.meta["seed"]) for trace in part})
        for name, part in split.items()
    }
    print(f"drop seeds: {split_seeds}", flush=True)

    env = BatchedRSMAEnv(
        split["train"], config, batch=args.batch, device=device, seed=args.seed
    )
    agent = DirichletPPO(
        env.obs_dim, env.n_streams, config.pt_watt,
        hidden=args.hidden, lr=args.lr, seed=args.seed, device=device,
    )
    env.reset(seed=args.seed)

    best_val = float("-inf")
    best_iteration = 0
    best_state = None
    for it in range(1, args.iters + 1):
        states, actions, logps, rewards = collect_rollout(env, agent, args.rollout_steps)
        agent.update(
            states, actions, logps, rewards,
            epochs=args.epochs,
            minibatch=args.minibatch,
        )
        print(f"update {it}/{args.iters}: train reward {rewards.mean().item():.3f}")
        if it % args.eval_every == 0 or it == args.iters:
            results = evaluate(
                split["val"], config, device=device, seed=0,
                policies={"ppo": agent},
            )
            val_mean = results["ppo"]["mean_rate"]
            if val_mean > best_val:
                best_val = val_mean
                best_iteration = it
                best_state = {
                    "actor": {name: value.detach().cpu().clone()
                              for name, value in agent.actor.state_dict().items()},
                    "critic": {name: value.detach().cpu().clone()
                               for name, value in agent.critic.state_dict().items()},
                }
            print("         eval: " + "  ".join(
                f"{k}={m['mean_rate']:.2f}" for k, m in results.items()))

    if best_state is not None:
        agent.actor.load_state_dict(best_state["actor"])
        agent.critic.load_state_dict(best_state["critic"])

    torch.save(
        {
            "actor": agent.actor.state_dict(),
            "critic": agent.critic.state_dict(),
            "obs_dim": env.obs_dim,
            "n_streams": env.n_streams,
            "pt_watt": config.pt_watt,
            "traces": relative_path(pool),
            "iters": args.iters,
            "seed": args.seed,
            "config": config.model_dump(mode="json"),
            "split_seeds": split_seeds,
            "selected_iteration": best_iteration or args.iters,
        },
        checkpoint,
    )
    return {"selected_iteration": best_iteration, "validation_mean_rate": best_val}
