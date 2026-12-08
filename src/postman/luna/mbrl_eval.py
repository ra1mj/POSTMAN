"""Matched-budget PPO baseline and benchmark evaluation for Luna 680 MBRL."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .mbrl_env import (
    ACTION_DIM,
    EPISODE,
    OBS_DIM,
    WarpLunaMbrlEnv,
    make_scenarios,
    reactive_wbc_action,
)
from .model import DT, JOINTS, LunaModel, default_urdf
from .supermimic import atomic_json
from .tdmpc import MILESTONES, MppiPlanner, load_tdmpc_torch, validate_tdmpc

PPO_FORMAT = "postman-luna-mbrl-ppo-v2"


class MbrlPpoActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, ACTION_DIM),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


def _log_prob(action: torch.Tensor, mean: torch.Tensor, std: float) -> torch.Tensor:
    return -0.5 * ((action - mean) / std).square().sum(dim=-1)


def export_ppo(path: Path, actor: MbrlPpoActor, robot: LunaModel, sim_steps: int) -> None:
    payload = {
        "format": PPO_FORMAT,
        "urdf_sha256": robot.fingerprint,
        "joints": JOINTS,
        "sim_steps": np.int64(sim_steps),
        **{k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()},
    }
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    os.replace(tmp, path)


def load_ppo_actor(path: Path, robot: LunaModel, device: torch.device) -> tuple[MbrlPpoActor, int]:
    actor = MbrlPpoActor().to(device)
    with np.load(path, allow_pickle=False) as data:
        if data["format"].item() != PPO_FORMAT or data["urdf_sha256"].item() != robot.fingerprint:
            raise ValueError("PPO checkpoint format or URDF fingerprint mismatch")
        state = {k: torch.as_tensor(data[k], device=device) for k in actor.state_dict()}
        actor.load_state_dict(state)
        return actor, int(data["sim_steps"])


class MbrlPpoLearner:
    """Matched-budget Model-Free PPO baseline on WarpLunaMbrlEnv."""

    def __init__(self, env: WarpLunaMbrlEnv, device: torch.device, rollout_steps: int = 8):
        self.env = env
        self.device = device
        self.rollout_steps = rollout_steps
        self.actor = MbrlPpoActor().to(device)
        self.critic = nn.Sequential(
            nn.Linear(OBS_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        ).to(device)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optim = torch.optim.Adam(self.params, lr=3e-4, fused=(device.type == "cuda"))
        self.sim_steps = 0
        self.obs = self.env.reset(self.env.sample_split(0), randomize=True)

    @torch.no_grad()
    def collect(self, std: float) -> tuple[tuple[torch.Tensor, ...], float]:
        states, actions, values, rewards, masks, logps = [], [], [], [], [], []
        for _ in range(self.rollout_steps):
            states.append(self.obs)
            mean = self.actor(self.obs)
            action = (mean + std * torch.randn_like(mean)).clamp(-1.0, 1.0)
            actions.append(action)
            values.append(self.critic(self.obs).squeeze(-1))
            logps.append(_log_prob(action, mean, std))
            next_obs, reward, done, _ = self.env.step(action)
            rewards.append(reward)
            masks.append((~done).float())
            self.sim_steps += self.env.count
            if bool(done.any()):
                next_obs = self.env.reset_where(done, self.env.sample_split(0), randomize=True)
            self.obs = next_obs

        next_v = self.critic(self.obs).squeeze(-1)
        advs = []
        gae = torch.zeros_like(next_v)
        for r, v, m in zip(rewards[::-1], values[::-1], masks[::-1]):
            td = r + m * 0.98 * next_v - v
            gae = td + m * 0.98 * 0.95 * gae
            advs.append(gae)
            next_v = v
        adv = torch.cat(advs[::-1])
        ret = torch.cat(values) + adv
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-7)
        batch = tuple(torch.cat(x) for x in (states, actions, logps, values))
        return (*batch, adv, ret), float(torch.stack(rewards).mean())

    def update(self, batch: tuple[torch.Tensor, ...], std: float) -> tuple[float, float]:
        n = len(batch[0])
        a_losses, c_losses = [], []
        for _ in range(3):
            for idx in torch.randperm(n, device=self.device).chunk(4):
                obs, a, old_lp, _, adv, ret = (t[idx] for t in batch)
                mean = self.actor(obs)
                ratio = (_log_prob(a, mean, std) - old_lp).exp()
                a_loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                v = self.critic(obs).squeeze(-1)
                c_loss = nn.functional.smooth_l1_loss(v, ret, beta=5.0)
                loss = a_loss + 0.35 * c_loss
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.optim.step()
                a_losses.append(a_loss.detach())
                c_losses.append(c_loss.detach())
        return float(torch.stack(a_losses).mean()), float(torch.stack(c_losses).mean())


@torch.no_grad()
def evaluate_controller(
    env: WarpLunaMbrlEnv,
    mode: str,
    *,
    split: int = 2,
    servo_shift: bool = False,
    ppo_actor: MbrlPpoActor | None = None,
    tdmpc_tuple: tuple | None = None,
    mppi_candidates: int = 256,
) -> dict[str, object]:
    indices = torch.as_tensor(env.split_indices(split), dtype=torch.long, device=env.device)
    if len(indices) != env.count:
        raise ValueError("evaluation env count must match split size")
    obs = env.reset(indices, servo_shift=servo_shift)
    planner = None
    if mode == "tdmpc_mppi":
        assert tdmpc_tuple is not None
        world, critic, policy = tdmpc_tuple
        planner = MppiPlanner(
            world, critic, policy, len(indices), env.device,
            horizon=30, knots=6, candidates=mppi_candidates, iterations=3, temperature=0.15,
        )

    total_ret = torch.zeros(len(indices), device=env.device)
    power_sum = torch.zeros(len(indices), device=env.device)
    com_sum = torch.zeros(len(indices), device=env.device)
    max_com = torch.zeros(len(indices), device=env.device)
    max_zmp = torch.zeros(len(indices), device=env.device)
    accel_sum = torch.zeros(len(indices), device=env.device)
    slew_sum = torch.zeros(len(indices), device=env.device)
    jerk_sum = torch.zeros(len(indices), device=env.device)
    max_roll = torch.zeros(len(indices), device=env.device)
    max_crouch = torch.zeros(len(indices), device=env.device)
    prev_act = torch.zeros((len(indices), ACTION_DIM), device=env.device)
    for _ in range(EPISODE):
        if mode == "reactive_wbc":
            action = reactive_wbc_action(obs, env.home_hands)
        elif mode == "ppo_wbc":
            assert ppo_actor is not None
            action = ppo_actor(obs)
        elif mode == "tdmpc_prior":
            assert tdmpc_tuple is not None
            action = tdmpc_tuple[2].act(obs)
        elif mode == "tdmpc_mppi":
            assert planner is not None
            action, _ = planner.plan(obs)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        slew_sum += (action - prev_act).norm(dim=-1)
        prev_act = action
        obs, reward, _, info = env.step(action)
        total_ret += reward
        power_sum += info["power_watts"]
        com_sum += info["com_shift_m"]
        max_com = torch.maximum(max_com, info["com_shift_m"])
        max_zmp = torch.maximum(max_zmp, info["zmp_shift_m"])
        accel_sum += info["base_accel_mps2"]
        jerk_sum += info["action_jerk"]
        max_roll = torch.maximum(max_roll, info["roll_sway_deg"])
        max_crouch = torch.maximum(max_crouch, info["crouch_drop_m"])

    # Measure single-environment control latency for real-time deployment comparison
    obs_1 = obs[:1]
    single_planner = None
    if mode == "tdmpc_mppi":
        assert tdmpc_tuple is not None
        single_planner = MppiPlanner(
            tdmpc_tuple[0], tdmpc_tuple[1], tdmpc_tuple[2], 1, env.device,
            horizon=30, knots=6, candidates=mppi_candidates, iterations=3, temperature=0.15,
        )
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        if mode == "reactive_wbc":
            _ = reactive_wbc_action(obs_1, env.home_hands)
        elif mode == "ppo_wbc":
            assert ppo_actor is not None
            _ = ppo_actor(obs_1)
        elif mode == "tdmpc_prior":
            assert tdmpc_tuple is not None
            _ = tdmpc_tuple[2].act(obs_1)
        elif mode == "tdmpc_mppi":
            assert single_planner is not None
            _ = single_planner.plan(obs_1)
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    def summarize(mask: torch.Tensor) -> dict[str, float]:
        if not bool(mask.any()):
            return {"count": 0}
        goal_err = torch.where(info["is_push"] > 0.5, info["d_box"], info["d_nav"])[mask]
        return {
            "count": int(mask.sum()),
            "success_pct": float(100.0 * info["success"][mask].float().mean()),
            "collision_pct": float(100.0 * info["ever_collided"][mask].float().mean()),
            "final_goal_error_mean_m": float(goal_err.mean()),
            "final_goal_error_median_m": float(goal_err.median()),
            "mean_episode_return": float(total_ret[mask].mean()),
            "mean_power_watts": float((power_sum[mask] / float(EPISODE)).mean()),
            "mean_energy_joules": float((power_sum[mask] * DT).mean()),
            "mean_com_shift_mm": float(1000.0 * (com_sum[mask] / float(EPISODE)).mean()),
            "max_com_shift_mm": float(1000.0 * max_com[mask].mean()),
            "max_zmp_shift_mm": float(1000.0 * max_zmp[mask].mean()),
            "mean_base_accel_mps2": float((accel_sum[mask] / float(EPISODE)).mean()),
            "mean_action_slew": float((slew_sum[mask] / float(EPISODE)).mean()),
            "mean_action_jerk": float((jerk_sum[mask] / float(EPISODE)).mean()),
            "max_roll_sway_deg": float(max_roll[mask].max()),
            "max_crouch_drop_mm": float(1000.0 * max_crouch[mask].max()),
        }

    all_mask = torch.ones(len(indices), dtype=torch.bool, device=env.device)
    push_mask = info["is_push"] > 0.5
    gaunt_mask = (info["is_gauntlet"] > 0.5) & (~push_mask)
    nav_mask = (~push_mask) & (~gaunt_mask)
    return {
        "overall": summarize(all_mask),
        "gauntlet": summarize(gaunt_mask),
        "navigation": summarize(nav_mask),
        "push": summarize(push_mask),
        "inference_ms_per_step": float(inf_ms),
    }


def train_ppo_baseline(
    train_env: WarpLunaMbrlEnv,
    val_env: WarpLunaMbrlEnv,
    robot: LunaModel,
    ppo_run: Path,
    iterations: int,
    rollout_steps: int,
    log_every: int = 50,
) -> dict[int, Path]:
    ppo_run.mkdir(parents=True, exist_ok=True)
    learner = MbrlPpoLearner(train_env, train_env.device, rollout_steps=rollout_steps)
    saved: dict[int, Path] = {}
    best_score = -math.inf
    best_path: Path | None = None

    for index in range(iterations):
        frac = index / max(1, iterations)
        std = 0.30 - 0.22 * frac
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * frac))
        learner.optim.param_groups[0]["lr"] = 3e-4 * (0.15 + 0.85 * cos_decay)
        batch, rew = learner.collect(std)
        a_loss, c_loss = learner.update(batch, std)
        step = index + 1
        for milestone in MILESTONES:
            if milestone not in saved and (learner.sim_steps >= milestone or step == iterations):
                m_path = ppo_run / f"ppo_step_{milestone // 1000:04d}k.npz"
                export_ppo(m_path, learner.actor, robot, learner.sim_steps)
                saved[milestone] = m_path
                val_res = evaluate_controller(val_env, "ppo_wbc", split=1, ppo_actor=learner.actor)
                ov = val_res["overall"]
                score = ov["success_pct"] / 100.0 - 0.25 * ov["collision_pct"] / 100.0
                if score > best_score:
                    best_score = score
                    best_path = m_path
        if step == 1 or step % log_every == 0:
            print(json.dumps({"ppo_iter": step, "sim_steps": learner.sim_steps,
                              "reward": round(rew, 3), "a_loss": round(a_loss, 4),
                              "c_loss": round(c_loss, 4)}), flush=True)

    final_path = ppo_run / "ppo_final.npz"
    export_ppo(final_path, learner.actor, robot, learner.sim_steps)
    if best_path is None:
        best_path = final_path
    tmp = ppo_run / "best_ppo.tmp"
    shutil.copyfile(best_path, tmp)
    os.replace(tmp, ppo_run / "best_ppo.npz")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--tdmpc-run", type=Path, default=Path("outputs/luna_mbrl_tdmpc"))
    parser.add_argument("--ppo-run", type=Path, default=Path("outputs/luna_mbrl_ppo"))
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--seed", type=int, default=680)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-ppo-train", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    robot = LunaModel(args.urdf)
    scenarios = make_scenarios(seed=args.seed)

    train_env = WarpLunaMbrlEnv(robot, scenarios, args.num_envs, device)
    val_env = WarpLunaMbrlEnv(robot, scenarios, len(train_env.split_indices(1)), device)
    test_env = WarpLunaMbrlEnv(robot, scenarios, len(train_env.split_indices(2)), device)

    if not args.skip_ppo_train:
        train_ppo_baseline(
            train_env, val_env, robot, args.ppo_run, args.iterations, args.rollout_steps
        )

    ppo_best, _ = load_ppo_actor(args.ppo_run / "best_ppo.npz", robot, device)
    world, critic, policy, _ = load_tdmpc_torch(args.tdmpc_run / "best_tdmpc.npz", robot, device)
    tdmpc_best = (world, critic, policy)

    # 1. Main held-out test comparison across all 4 controllers
    main_test = {
        "reactive_wbc": evaluate_controller(test_env, "reactive_wbc", split=2),
        "ppo_wbc": evaluate_controller(test_env, "ppo_wbc", split=2, ppo_actor=ppo_best),
        "tdmpc_prior": evaluate_controller(
            test_env, "tdmpc_prior", split=2, tdmpc_tuple=tdmpc_best
        ),
        "tdmpc_mppi": evaluate_controller(
            test_env, "tdmpc_mppi", split=2, tdmpc_tuple=tdmpc_best
        ),
    }

    # 2. Sample-efficiency comparison across matched env step milestones
    sample_eff = {}
    for milestone in MILESTONES:
        tag = f"{milestone // 1000:04d}k"
        p_path = args.ppo_run / f"ppo_step_{tag}.npz"
        t_path = args.tdmpc_run / f"tdmpc_step_{tag}.npz"
        entry: dict[str, object] = {}
        if p_path.is_file():
            actor_m, steps_p = load_ppo_actor(p_path, robot, device)
            entry["ppo_wbc"] = {"sim_steps": steps_p, **evaluate_controller(
                test_env, "ppo_wbc", split=2, ppo_actor=actor_m
            )}
        if t_path.is_file():
            w_m, c_m, pi_m, steps_t = load_tdmpc_torch(t_path, robot, device)
            entry["tdmpc_prior"] = {"sim_steps": steps_t, **evaluate_controller(
                test_env, "tdmpc_prior", split=2, tdmpc_tuple=(w_m, c_m, pi_m)
            )}
            entry["tdmpc_mppi"] = {"sim_steps": steps_t, **evaluate_controller(
                test_env, "tdmpc_mppi", split=2, tdmpc_tuple=(w_m, c_m, pi_m)
            )}
        sample_eff[tag] = entry

    # 3. Servo-gain shift & 50 ms action delay stress test
    stress_test = {
        "reactive_wbc": evaluate_controller(test_env, "reactive_wbc", split=2, servo_shift=True),
        "ppo_wbc": evaluate_controller(test_env, "ppo_wbc", split=2, servo_shift=True,
                                       ppo_actor=ppo_best),
        "tdmpc_prior": evaluate_controller(test_env, "tdmpc_prior", split=2, servo_shift=True,
                                           tdmpc_tuple=tdmpc_best),
        "tdmpc_mppi": evaluate_controller(test_env, "tdmpc_mppi", split=2, servo_shift=True,
                                          tdmpc_tuple=tdmpc_best),
    }

    # 4. Also summarize validation progression of TD-MPC checkpoints
    val_summary = {}
    for milestone in MILESTONES:
        tag = f"{milestone // 1000:04d}k"
        t_path = args.tdmpc_run / f"tdmpc_step_{tag}.npz"
        if t_path.is_file():
            w_m, c_m, pi_m, _ = load_tdmpc_torch(t_path, robot, device)
            val_summary[tag] = validate_tdmpc(val_env, w_m, c_m, pi_m, split=1)

    report = {
        "seed": args.seed,
        "test_episodes": len(train_env.split_indices(2)),
        "main_test": main_test,
        "sample_efficiency": sample_eff,
        "servo_shift_stress_test": stress_test,
        "tdmpc_validation_curve": val_summary,
    }
    atomic_json(args.tdmpc_run / "evaluation.json", report)
    print(json.dumps(main_test, indent=2), flush=True)


if __name__ == "__main__":
    main()
