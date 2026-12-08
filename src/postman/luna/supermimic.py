"""Learn a Luna motion tracker by differentiating returns through a shared world model."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import DT, HOME, JOINTS, LunaModel, default_urdf
from .supermimic_motion import (
    FORMAT,
    FRAME_COUNT,
    JOINT_SCALE,
    PREDICTION_OFFSETS,
    Motions,
    append_motions,
    make_motions,
)
from .supermimic_sim import CONTROL_SIZE, STATE_SIZE, WarpLuna

GAMMA = 0.99
LAMBDA = 0.95
REFERENCE_SIZE = CONTROL_SIZE * len(PREDICTION_OFFSETS)


def _mlp(*widths: int) -> nn.Sequential:
    layers = []
    for index, (ins, outs) in enumerate(zip(widths[:-1], widths[1:])):
        if index:
            layers.append(nn.ELU())
        layers.append(nn.Linear(ins, outs))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _mlp(REFERENCE_SIZE, 96, 32)
        self.decoder = _mlp(STATE_SIZE + 32, 128, 96, CONTROL_SIZE)
        nn.init.uniform_(self.decoder[-1].weight, -.001, .001)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, state, goal):
        latent = self.encoder(goal.flatten(-2)).tanh()
        return self.decoder(torch.cat((state, latent), -1)).tanh()


class Dynamics(nn.Module):
    def __init__(self, velocity_scale):
        super().__init__()
        self.network = _mlp(STATE_SIZE + CONTROL_SIZE + 2, 160, 160, STATE_SIZE)
        self.register_buffer("integration_scale", DT * velocity_scale / JOINT_SCALE)
        nn.init.uniform_(self.network[-1].weight, -.001, .001)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, state, command, context):
        q, qd, base = state.split((22, 22, 3), -1)
        dq = command[..., :22] - q
        vx_error = command[..., 22:] - base
        known_qd = .73 * qd + .27 * dq * context[..., :1] / (4 * self.integration_scale)
        known_q = q + .5 * (qd + known_qd) * self.integration_scale
        known_base = base + .40 * vx_error * context[..., 1:]
        features = torch.cat((state, dq, vx_error, context), -1)
        q_error, v_error, b_error = self.network(features).split((22, 22, 3), -1)
        return torch.cat((known_q + .04 * q_error, known_qd + .35 * v_error,
                          known_base + .35 * b_error), -1)


def decode(state, action, goal, bounds, lead):
    q = state[..., :22]
    target = goal[..., :22] + .13 * action[..., :22]
    target = (q + (target - q).clamp(-lead, lead)).clamp(bounds[:, 0], bounds[:, 1])
    base = (goal[..., 22:] * (1. + .22 * action[..., 22:])).clamp(-1., 1.)
    return torch.cat((target, base), dim=-1)


def weight_reward(state, previous_goal, goal, action, integration):
    q, velocity, base = state.split((22, 22, 3), dim=-1)
    q_cost = (q - goal[..., :22]).square().mean(-1)
    speed_ref = (goal[..., :22] - previous_goal[..., :22]) / integration
    v_cost = (velocity - speed_ref).square().mean(-1)
    b_cost = (base - goal[..., 22:]).square().mean(-1)
    return -(2.0 * q_cost + .045 * v_cost + .35 * b_cost + .004 * action.square().mean(-1))


class Replay:
    """Contiguous per-environment windows, preserving the end state before reset."""

    def __init__(self, frames, count, device):
        self.capacity = frames
        sizes = {"state": STATE_SIZE, "next": STATE_SIZE, "control": CONTROL_SIZE, "context": 2}
        self.data = {key: torch.empty((frames, count, width), device=device)
                     for key, width in sizes.items()}
        self.data.update({key: torch.empty((frames, count), device=device, dtype=torch.int32)
                          for key in ("clip", "phase", "episode")})
        self.cursor = self.size = 0
        self.count = count
        self.device = device

    def add(self, **transition):
        for key, value in transition.items():
            self.data[key][self.cursor].copy_(value)
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, length, batch):
        if length > self.size:
            raise ValueError("insufficient replay sequence")
        oldest = self.cursor - self.size
        starts = torch.randint(self.size - length + 1, (batch,), device=self.device)
        offsets = torch.arange(length, device=self.device)[:, None]
        times = (oldest + starts + offsets) % self.capacity
        worlds = torch.randint(self.count, (batch,), device=self.device)
        return {key: value[times, worlds] for key, value in self.data.items()}


class UpdateGraph:
    """Reuse the same CUDA kernels after the optimiser buffers have warmed up."""

    def __init__(self, update):
        self.update = update
        self.warmup = 2
        self.graph = None

    def __call__(self, batch):
        if self.warmup:
            self.warmup -= 1
            return self.update(batch)
        if self.graph is None:
            self.static = {key: value.clone() for key, value in batch.items()}
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.result = self.update(self.static)
        else:
            for key, value in batch.items():
                self.static[key].copy_(value)
        self.graph.replay()
        return self.result


class Learner:
    def __init__(self, sim: WarpLuna, motions: Motions, args):
        device = sim.device
        self.device = device
        self.args = args
        self.sim = sim
        self.motions = torch.as_tensor(motions.normalized(), device=device)
        self.offsets = torch.tensor(PREDICTION_OFFSETS, device=device)
        self.bounds = (sim.bounds - sim.home[:, None]) / JOINT_SCALE
        self.lead = .16 * sim.joint_rate / JOINT_SCALE
        self.integration = DT * sim.joint_rate / JOINT_SCALE
        self.actor = Actor().to(device)
        self.world = Dynamics(sim.joint_rate).to(device)
        self.critic = _mlp(STATE_SIZE + REFERENCE_SIZE + 2, 128, 96, 1).to(device)
        self.optimizers = {
            name: torch.optim.Adam(network.parameters(), lr=lr, fused=True,
                                   capturable=args.cuda_graphs)
            for name, network, lr in (("world", self.world, .00025),
                                      ("actor", self.actor, .00015),
                                      ("critic", self.critic, .00030))
        }
        self.replay = Replay(192, sim.count, device)
        self.clip = torch.zeros(sim.count, dtype=torch.long, device=device)
        self.phase = torch.zeros_like(self.clip)
        self.episode = torch.zeros_like(self.clip)
        self.context = torch.ones((sim.count, 2), device=device)
        self.accumulated_steps = self.warmup_steps = 0
        self.reset(torch.ones_like(self.clip, dtype=torch.bool))
        self.model_update = UpdateGraph(self._fit_model) if args.cuda_graphs else self._fit_model
        self.actor_update = UpdateGraph(self._imagine) if args.cuda_graphs else self._imagine

    def reset(self, mask):
        clip = torch.randint(len(self.motions), self.clip.shape, device=self.device)
        phase = torch.randint(FRAME_COUNT - 56, self.phase.shape, device=self.device)
        self.clip = torch.where(mask, clip, self.clip)
        self.phase = torch.where(mask, phase, self.phase)
        self.episode += mask
        context = .8 + .4 * torch.rand_like(self.context)
        self.context = torch.where(mask[:, None], context, self.context)
        self.sim.reset(mask, self.motions[self.clip, self.phase], perturb=True)

    def goal(self, clip, time):
        index = (time[..., None] + self.offsets).clamp(max=FRAME_COUNT - 1)
        return self.motions[clip[..., None], index]

    def _critic_input(self, state, goal, context):
        return torch.cat((state, goal.flatten(-2), context), -1)

    @torch.no_grad()
    def collect(self, steps, warmup=False):
        state = self.sim.state()
        for _ in range(steps):
            goal = self.goal(self.clip, self.phase)
            action = self.actor(state, goal)
            action = (action + (.28 if warmup else .20) * torch.randn_like(action)).clamp(-1., 1.)
            control = decode(state, action, goal[:, 0], self.bounds, self.lead)
            position = state[:, :22] + self.context[:, :1] * (control[:, :22] - state[:, :22])
            position = position.clamp(self.bounds[:, 0], self.bounds[:, 1])
            velocity = (control[:, 22:] * self.context[:, 1:]).clamp(-1., 1.)
            next_state = self.sim.step(torch.cat((position, velocity), -1))
            self.replay.add(state=state, next=next_state, control=control, context=self.context,
                            clip=self.clip, phase=self.phase, episode=self.episode)
            self.phase += 1
            self.reset(self.phase >= FRAME_COUNT - 1)
            state = self.sim.state()
        self.accumulated_steps += steps * self.sim.count
        if warmup:
            self.warmup_steps += steps * self.sim.count
        q_error = state[:, :22] - self.motions[self.clip, self.phase, :22]
        return torch.rad2deg(JOINT_SCALE * q_error.abs().mean())

    def _optimize(self, name, module, loss):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()

    def fit_model(self):
        data = self.replay.sample(self.args.model_horizon, self.args.model_batch)
        return self.model_update(data)

    def _fit_model(self, data):
        self.world.requires_grad_(True)
        state = data["state"][0]
        valid = data["episode"] == data["episode"][0]
        loss = state.new_zeros(())
        for index in range(self.args.model_horizon):
            state = self.world(state, data["control"][index], data["context"][index])
            q, v, base = (state - data["next"][index]).square().split((22, 22, 3), dim=-1)
            error = 5 * q.mean(-1) + .25 * v.mean(-1) + .75 * base.mean(-1)
            mask = valid[index]
            loss = loss + (error * mask).sum() / mask.sum().clamp(min=1)
        loss = loss / self.args.model_horizon
        self._optimize("world", self.world, loss)
        self.world.requires_grad_(False)
        return loss.detach()

    def imagine(self):
        data = self.replay.sample(1, self.args.actor_batch)
        return self.actor_update(data)

    def _imagine(self, data):
        state, context = data["state"][0], data["context"][0]
        clip, phase = data["clip"][0].long(), data["phase"][0].long()
        self.critic.requires_grad_(False)
        goal = self.goal(clip, phase)
        trajectory = []
        rewards = []
        prev_ref = self.motions[clip, phase]
        value = state.new_zeros(state.shape[0])
        for i in range(self.args.horizon):
            actor = self.actor(state, goal)
            target = goal[:, 0]
            control = decode(state, actor, target, self.bounds, self.lead)
            trajectory.append(self._critic_input(state, goal, context).detach())
            state = self.world(state, control, context).clamp(-8., 8.)
            reward = weight_reward(state, prev_ref, target, actor, self.integration)
            rewards.append(reward.detach())
            value = value + GAMMA**i * reward
            prev_ref = target
            goal = self.goal(clip, phase + i + 1)
        # Freezing the weights retains dV/ds and df/d(a,s) for the analytic actor gradient.
        bootstrap = self.critic(self._critic_input(state, goal, context)).squeeze(-1)
        actor_loss = -(value + GAMMA**self.args.horizon * bootstrap).mean()
        self._optimize("actor", self.actor, actor_loss)
        self.critic.requires_grad_(True)
        obs = torch.stack(trajectory)
        predicted = self.critic(obs).squeeze(-1)
        next_value = returns = bootstrap.detach()
        targets = []
        for i in range(len(rewards) - 1, -1, -1):
            returns = rewards[i] + GAMMA * ((1. - LAMBDA) * next_value + LAMBDA * returns)
            targets.append(returns)
            next_value = predicted[i].detach()
        target = torch.stack(targets[::-1])
        critic_loss = (predicted - target).square().mean()
        self._optimize("critic", self.critic, critic_loss)
        return actor_loss.detach(), critic_loss.detach()


def atomic_json(path: Path, value: dict):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def checkpoint(path: Path, learner: Learner, signature: dict, step: int):
    tmp = path.with_suffix(".tmp")
    torch.save({"signature": signature, "iteration": step,
                "sim_steps": learner.accumulated_steps, "warmup_steps": learner.warmup_steps,
                "actor": learner.actor.state_dict(), "world": learner.world.state_dict(),
                "critic": learner.critic.state_dict(),
                "optim": {name: opt.state_dict() for name, opt in learner.optimizers.items()},
                "replay": learner.replay.data, "cursor": learner.replay.cursor,
                "size": learner.replay.size, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(learner.device)}, tmp)
    os.replace(tmp, path)


def restore(path: Path, learner: Learner, signature: dict):
    data = torch.load(path, map_location=learner.device, weights_only=True)
    if data["signature"] != signature:
        raise ValueError("checkpoint config, motion library, or robot fingerprint differs")
    for name in ("actor", "world", "critic"):
        getattr(learner, name).load_state_dict(data[name])
        learner.optimizers[name].load_state_dict(data["optim"][name])
        for group in learner.optimizers[name].param_groups:
            group["capturable"] = learner.args.cuda_graphs
    for key, value in data["replay"].items():
        learner.replay.data[key].copy_(value)
    learner.replay.cursor, learner.replay.size = data["cursor"], data["size"]
    learner.accumulated_steps, learner.warmup_steps = data["sim_steps"], data["warmup_steps"]
    torch.set_rng_state(data["rng"].cpu())
    torch.cuda.set_rng_state(data["cuda_rng"].cpu(), learner.device)
    learner.episode[:] = learner.replay.data["episode"][:learner.replay.size].max()
    learner.reset(torch.ones_like(learner.clip, dtype=torch.bool))
    return data["iteration"]


def export_actor(path: Path, actor: Actor, robot: LunaModel, iterations: int):
    weights = {name: tensor.detach().cpu().numpy() for name, tensor in actor.state_dict().items()}
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **weights, format=FORMAT, urdf_sha256=robot.fingerprint,
                            iterations=iterations, joints=JOINTS, dt=DT, home=HOME,
                            offsets=PREDICTION_OFFSETS)
    os.replace(temporary, path)


@torch.inference_mode()
def evaluate_rollout(sim: WarpLuna, frames: torch.Tensor, actor: Actor | None):
    device = sim.device
    all_active = torch.ones(len(frames), device=device, dtype=torch.bool)
    bounds = (sim.bounds - sim.home[:, None]) / JOINT_SCALE
    lead = .16 * sim.joint_rate / JOINT_SCALE
    offsets = torch.tensor(PREDICTION_OFFSETS, device=device)
    sim.reset(all_active, frames[:, 0], perturb=False)
    state = sim.state()
    q_sq = torch.zeros((len(frames), 22), device=device)
    base_sq = torch.zeros((len(frames), 3), device=device)
    for t in range(FRAME_COUNT - 1):
        goal = frames[:, (t + offsets).clamp(max=FRAME_COUNT - 1)]
        residual = actor(state, goal) if actor is not None else torch.zeros_like(goal[:, 0])
        state = sim.step(decode(state, residual, goal[:, 0], bounds, lead))
        q_sq += ((state[:, :22] - goal[:, 0, :22]) * JOINT_SCALE).square()
        base_sq += ((state[:, 44:] - goal[:, 0, 22:]) * sim.base_rate).square()
    return q_sq.cpu().numpy() / (FRAME_COUNT - 1), base_sq.cpu().numpy() / (FRAME_COUNT - 1)


def summarize_errors(q_sq, base_sq):
    return {
        "joint_rmse_deg": float(np.rad2deg(np.sqrt(q_sq.mean()))),
        "base_linear_rmse_mps": float(np.sqrt(base_sq[:, :2].mean())),
        "base_yaw_rmse_radps": float(np.sqrt(base_sq[:, 2].mean())),
    }


def evaluate(robot: LunaModel, actor: Actor, device: torch.device, seed: int) -> dict:
    motion = make_motions(robot.bounds, 32, seed)
    frames = torch.as_tensor(motion.normalized(), device=device)
    sim = WarpLuna(robot, len(frames), device)
    result = {"seed": seed, "held_out_motions": len(frames), "per_family": {}}
    for label, policy in (("reference_only", None), ("supermimic", actor)):
        q_sq, base_sq = evaluate_rollout(sim, frames, policy)
        result[label] = summarize_errors(q_sq, base_sq)
        for num, name in enumerate(motion.names):
            mask = motion.family == num
            result["per_family"].setdefault(name, {})[label] = summarize_errors(q_sq[mask],
                                                                              base_sq[mask])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urdf", type=Path, default=default_urdf())
    p.add_argument("--run", type=Path, default=Path("outputs/luna_supermimic"))
    p.add_argument("--motion-file", type=Path, action="append", default=[])
    p.add_argument("--iterations", type=int, default=30_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--collect-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--model-horizon", type=int, default=8)
    p.add_argument("--model-batch", type=int, default=1024)
    p.add_argument("--actor-batch", type=int, default=1024)
    p.add_argument("--variants", type=int, default=256)
    p.add_argument("--warmup", type=int, default=96)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=680)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cuda-graphs", action="store_true", help="capture the fixed learner updates")
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()
    if min(args.iterations, args.num_envs, args.collect_steps, args.horizon, args.model_horizon,
           args.warmup, args.save_every, args.log_every) <= 0 or args.model_horizon > 192:
        p.error("positive training counts and a model horizon within the replay capacity required")
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / ".train.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error("another trainer owns this run directory")
    save = run / "latest.pt"
    if save.exists() != args.resume:
        p.error("use --resume for an existing run, or choose a new --run")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    robot = LunaModel(args.urdf)
    motions = make_motions(robot.bounds, args.variants, args.seed)
    for path in args.motion_file:
        motions = append_motions(motions, path, robot.bounds)
    signature = {"format": FORMAT, "urdf": robot.fingerprint, "num_envs": args.num_envs,
                 "seed": args.seed, "collect_steps": args.collect_steps, "dt": DT,
                 "model_horizon": args.model_horizon, "horizon": args.horizon,
                 "model_batch": args.model_batch, "actor_batch": args.actor_batch,
                 "clips": len(motions.frames), "families": list(motions.names),
                 "motion_sha256": hashlib.sha256(motions.frames.data).hexdigest()}
    atomic_json(run / "config.json", signature)
    print(json.dumps(signature, ensure_ascii=False), flush=True)
    learner = Learner(WarpLuna(robot, args.num_envs, device), motions, args)
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    completed = restore(save, learner, signature) if args.resume else 0
    beginning, started = completed, time.monotonic()

    def progress(state, stats=None):
        elapsed = (time.monotonic() - started) / max(1, completed - beginning)
        record = {"state": state, "pid": os.getpid(), "iteration": completed,
                  "target": args.iterations, "sim_steps": learner.accumulated_steps,
                  "warmup_steps": learner.warmup_steps, "num_envs": args.num_envs,
                  "secs_per_iteration": elapsed,
                  **(stats or {})}
        atomic_json(run / "status.json", record)
        print(json.dumps(record), flush=True)

    if not args.resume:
        progress("world_model_warmup")
        for index in range(args.warmup):
            learner.collect(args.collect_steps, warmup=True)
            if learner.replay.size >= args.model_horizon:
                loss = learner.fit_model()
                if (index + 1) % 32 == 0:
                    progress("world_model_warmup", {"warmup_round": index + 1,
                                                   "world_loss": float(loss)})
        checkpoint(save, learner, signature, completed)
        started = time.monotonic()

    try:
        for index in range(completed, args.iterations):
            if stopping:
                break
            collect_error = learner.collect(args.collect_steps)
            loss = learner.fit_model()
            actor_loss, critic_loss = learner.imagine()
            completed = index + 1
            if completed == 1 or completed % args.log_every == 0:
                names = ("collect_joint_mae_deg", "world_loss", "actor_loss", "critic_loss")
                numbers = torch.stack((collect_error, loss, actor_loss, critic_loss)).tolist()
                stats = dict(zip(names, numbers))
                if not all(np.isfinite(value) for value in stats.values()):
                    raise FloatingPointError(f"non-finite loss at iteration {completed}: {stats}")
                progress("training", stats)
            if completed % args.save_every == 0:
                checkpoint(save, learner, signature, completed)
                export_actor(run / "actor.npz", learner.actor, robot, completed)
                if completed % 1000 == 0:
                    milestone = run / f"actor_{completed:05d}.npz"
                    export_actor(milestone, learner.actor, robot, completed)
    except Exception as error:
        progress("failed", {"error": str(error)})
        raise

    checkpoint(save, learner, signature, completed)
    export_actor(run / "actor.npz", learner.actor, robot, completed)
    if completed == args.iterations and not args.skip_eval:
        progress("evaluating")
        results = evaluate(robot, learner.actor, device, args.seed + 10_001)
        atomic_json(run / "evaluation.json", results)
    progress("complete" if completed == args.iterations else "interrupted")


if __name__ == "__main__":
    main()
