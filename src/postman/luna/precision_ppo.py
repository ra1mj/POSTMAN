"""Train the original Luna residual PPO layout on a spatial endpoint curriculum."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .control import OBSERVATION_SIZE, POLICY_VERSION, PRECISION_WBC, LunaPolicy, default_policy
from .model import ACTION_SIZE, DT, JOINTS, LunaModel, default_urdf
from .precision_env import EPISODE, PrecisionEnv
from .precision_workspace import describe, load_workspace
from .supermimic import atomic_json

FORMAT = "luna-680-endpoint-ppo-v1"
EPOCHS = 2
MINIBATCHES = 2


def mlp(output: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(OBSERVATION_SIZE, 128), nn.ELU(), nn.Linear(128, 96),
                         nn.ELU(), nn.Linear(96, output))


def actor_from_file(path: Path, robot: LunaModel, device):
    policy = LunaPolicy(path, robot)
    actor = mlp(ACTION_SIZE).to(device)
    with torch.no_grad():
        for layer, (weight, bias) in zip(actor[::2], policy.layers):
            layer.weight.copy_(torch.from_numpy(weight))
            layer.bias.copy_(torch.from_numpy(bias))
    return actor, policy.profile


def log_prob(action, mean, scale):
    return -.5 * ((action - mean) / scale).square().sum(dim=-1)


class Learner:
    def __init__(self, robot, bank, actor, args, device):
        # Keep the training dynamics fixed across resume. The SDK boundary envelope is evaluated
        # with the exported profile during checkpoint selection and independent tests.
        training_profile = replace(PRECISION_WBC, position_margin=0.)
        self.env = PrecisionEnv(robot, bank, args.num_envs, device, profile=training_profile)
        self.device = device
        self.actor = actor
        self.critic = mlp(1).to(device)
        self.rollout_steps = args.rollout_steps
        self.parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optim = torch.optim.Adam(self.parameters, lr=2.1e-4, fused=True)
        self.counters = {"simulation_steps": 0, "ppo_minibatch_updates": 0}
        self.state = self.env.reset(self.env.sample(0.), train=True)

    @torch.no_grad()
    def collect(self, std, fraction):
        states, actions, values, rewards, masks, probs = [], [], [], [], [], []
        for _ in range(self.rollout_steps):
            states.append(self.state)
            mean = self.actor(self.state)
            action = mean + std * torch.randn_like(mean)
            actions.append(action)
            values.append(self.critic(self.state).squeeze(-1))
            probs.append(log_prob(action, mean, std))
            self.state, reward = self.env.step(action)
            rewards.append(reward)
            ended = self.env.age >= EPISODE
            masks.append(0. if ended else 1.)
            if ended:
                self.state = self.env.reset(self.env.sample(fraction), train=True)
        self.counters["simulation_steps"] += len(states) * self.env.count
        next_value = self.critic(self.state).squeeze(-1)
        advantages = []
        gae = torch.zeros_like(next_value)
        for reward, value, mask in zip(rewards[::-1], values[::-1], masks[::-1]):
            td = reward + mask * .99 * next_value - value
            gae = td + mask * .99 * .95 * gae
            advantages.append(gae)
            next_value = value
        advantage = torch.cat(advantages[::-1])
        returns = torch.cat(values) + advantage
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-7)
        batch = tuple(torch.cat(x) for x in (states, actions, probs, values))
        return (*batch, advantage, returns), torch.stack(rewards).mean()

    def update(self, batch, std):
        n = len(batch[0])
        metrics = []
        for _ in range(EPOCHS):
            for indices in torch.randperm(n, device=self.device).chunk(MINIBATCHES):
                obs, a, old_prob, old_v, advantages, returns = (tensor[indices] for tensor in batch)
                mean = self.actor(obs)
                diff = log_prob(a, mean, std) - old_prob
                ratio = diff.exp()
                actor_loss = -torch.minimum(ratio * advantages,
                                            ratio.clamp(.8, 1.2) * advantages).mean()
                v = self.critic(obs).squeeze(-1)
                v_clipped = old_v + (v - old_v).clamp(-.5, .5)
                critic_loss = torch.maximum((v - returns).square(),
                                             (v_clipped - returns).square()).mean()
                loss = actor_loss + .30 * critic_loss
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters, 1.)
                self.optim.step()
                metrics.append(torch.stack((actor_loss.detach(), critic_loss.detach(),
                                            ((ratio - 1) - diff).mean().detach())))
        self.counters["ppo_minibatch_updates"] += EPOCHS * MINIBATCHES
        return torch.stack(metrics).mean(0)

    def save(self, run: Path, signature: dict, iteration: int):
        tmp = run / "latest.tmp"
        torch.save({"signature": signature, "iteration": iteration, "counters": self.counters,
                    "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "optim": self.optim.state_dict(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(self.device)}, tmp)
        os.replace(tmp, run / "latest.pt")

    def restore(self, path, signature):
        data = torch.load(path, map_location=self.device, weights_only=True)
        if data["signature"] != signature:
            raise ValueError("PPO checkpoint and requested run configuration differ")
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.optim.load_state_dict(data["optim"])
        self.counters = data["counters"]
        torch.set_rng_state(data["rng"].cpu())
        torch.cuda.set_rng_state(data["cuda_rng"].cpu(), self.device)
        iteration = int(data["iteration"])
        fraction = min(1., iteration / max(1., signature["iterations"] * .12))
        self.state = self.env.reset(self.env.sample(fraction), train=True)
        return iteration


def atomic_export(path: Path, actor, robot: LunaModel, iteration: int):
    layers = {}
    for i, layer in enumerate(actor[::2]):
        layers[f"weight_{i}"] = layer.weight.detach().cpu().numpy()
        layers[f"bias_{i}"] = layer.bias.detach().cpu().numpy()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **layers, format=POLICY_VERSION,
                            urdf_sha256=robot.fingerprint, joints=JOINTS,
                            wbc_profile=PRECISION_WBC.name, ppo_iterations=iteration)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--warm-start", type=Path, default=default_policy())
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=68044)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.iterations, args.num_envs, args.rollout_steps, args.save_every, args.log_every) < 1:
        parser.error("the training counts must be positive")
    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / ".train.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another trainer owns the run directory")
    checkpoint = args.run / "latest.pt"
    if checkpoint.exists() != args.resume:
        parser.error("choose a new run or explicitly resume the existing checkpoint")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    robot = LunaModel(args.urdf)
    bank = load_workspace(args.workspace, robot)
    signature = {"format": FORMAT, "seed": args.seed,
                 "num_envs": args.num_envs, "rollout_steps": args.rollout_steps,
                 "steps_per_ep": EPISODE,
                 "iterations": args.iterations, "urdf": robot.fingerprint, "dt": DT,
                 "workspace_sha256": hashlib.sha256(args.workspace.read_bytes()).hexdigest(),
                 "warm_start_sha256": hashlib.sha256(args.warm_start.read_bytes()).hexdigest(),
                 "wbc_profile": PRECISION_WBC.name, "epochs": EPOCHS, "minibatches": MINIBATCHES,
                 "workspace": describe(bank)}
    actor, _ = actor_from_file(args.warm_start, robot, device)
    learner = Learner(robot, bank, actor, args, device)
    completed = learner.restore(checkpoint, signature) if args.resume else 0
    start = time.monotonic()
    prior = completed
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    atomic_json(args.run / "config.json", signature)

    def progress(state, **metrics):
        elapsed = (time.monotonic() - start) / max(1, completed - prior)
        record = {"state": state, "pid": os.getpid(), "iteration": completed,
                  "target": args.iterations, "num_envs": args.num_envs,
                  "secs_per_iteration": elapsed, **learner.counters, **metrics}
        atomic_json(args.run / "status.json", record)
        print(json.dumps(record), flush=True)

    try:
        for index in range(completed, args.iterations):
            if stopping:
                break
            fraction = index / args.iterations
            curriculum = min(1., index / max(1., args.iterations * .12))
            exploration = .069 + .131 * (1. - fraction) ** .75
            lr = .000028 + .000182 * .5 * (1. + math.cos(math.pi * fraction))
            learner.optim.param_groups[0]["lr"] = lr
            batch, reward = learner.collect(exploration, curriculum)
            updates = learner.update(batch, exploration)
            completed = index + 1
            if completed == 1 or completed % args.log_every == 0:
                actor_loss, critic_loss, kl = updates.tolist()
                if not np.isfinite([actor_loss, critic_loss, kl]).all():
                    raise FloatingPointError(f"non-finite PPO update at {completed}")
                progress("training", reward=float(reward), approx_kl=kl, noise_std=exploration,
                         actor_loss=actor_loss, critic_loss=critic_loss)
            if completed % args.save_every == 0:
                learner.save(args.run, signature, completed)
                atomic_export(args.run / f"actor_{completed:05d}.npz", learner.actor, robot,
                              completed)
    except Exception as error:
        progress("failed", error=str(error))
        raise
    learner.save(args.run, signature, completed)
    atomic_export(args.run / "actor.npz", learner.actor, robot, completed)
    progress("complete" if completed == args.iterations else "interrupted")


if __name__ == "__main__":
    main()
