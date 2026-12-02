"""Train & compare FlashSAC vs RSL-RL PPO on expanded wide-domain Luna 680 Industrial Cell."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

import postman.tasks  # noqa: F401
from postman.tasks.industrial_cell.env_cfgs import luna680_industrial_cell_env_cfg
from postman.tasks.industrial_cell.flash_sac import FlashSACAgent, FlashSACConfig
from postman.tasks.industrial_cell.mdp import _compute_snapshot, sample_industrial_scenarios

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/luna_industrial_cell"


def _noisy_pocket_explore(a_obs: torch.Tensor, noise_std: float = 0.14) -> torch.Tensor:
    """Actor-obs-only exploratory controller used purely for replay coverage."""
    dev = a_obs.device
    n = a_obs.shape[0]
    oh_dx_b = a_obs[:, 63]
    byaw_sin = a_obs[:, 49]
    crouch = a_obs[:, 69]
    ws_ready = (oh_dx_b < -0.22) & (byaw_sin.abs() < 0.6) & (crouch < 0.08)

    tote_b = a_obs[:, 70:72] * 2.0
    t_yaw = torch.atan2(a_obs[:, 72], a_obs[:, 73] + 1.0)
    g_yaw = torch.atan2(a_obs[:, 76], a_obs[:, 77] + 1.0)
    tg_yaw = a_obs[:, 80]

    pL = a_obs[:, 92:95] * 0.25
    pR = a_obs[:, 95:98] * 0.25
    tg_b = a_obs[:, 98:100] * 0.35
    hrL = a_obs[:, 51:54] * 0.30
    hrR = a_obs[:, 54:57] * 0.30
    hz_L = 0.9295 + hrL[:, 2]
    hz_R = 0.9295 + hrR[:, 2]
    in_p = (
        (pL[:, :2].norm(dim=-1) < 0.038)
        & (pR[:, :2].norm(dim=-1) < 0.038)
        & (hz_L < 0.930)
        & (hz_R < 0.930)
    )

    vx_ws = ((tote_b[:, 0] - 0.42) * 2.6).clamp(-0.8, 1.0)
    vy_ws = (tote_b[:, 1] * 2.6).clamp(-1.0, 1.0)
    wz_ws = (2.2 * torch.where(in_p, g_yaw, t_yaw)).clamp(-1.0, 1.0)

    aligned_xy = (pL[:, :2].norm(dim=-1) < 0.025) & (pR[:, :2].norm(dim=-1) < 0.025)
    keep_down = aligned_xy | in_p
    dz_L = torch.where(keep_down, pL[:, 2] - 0.005, 1.035 - hz_L)
    dz_R = torch.where(keep_down, pR[:, 2] - 0.005, 1.035 - hz_R)

    rot_L = torch.stack((-torch.cos(t_yaw), -torch.sin(t_yaw)), dim=-1) * (
        0.12 * tg_yaw[:, None]
    ).clamp(-0.04, 0.04)
    rot_R = -rot_L
    push = (tg_b * 0.85).clamp(-0.14, 0.16)
    dxy_L = pL[:, :2] + torch.where(in_p[:, None], push + rot_L, torch.zeros_like(push))
    dxy_R = pR[:, :2] + torch.where(in_p[:, None], push + rot_R, torch.zeros_like(push))

    des_L = torch.stack(
        (hrL[:, 0] + dxy_L[:, 0], hrL[:, 1] + dxy_L[:, 1], hrL[:, 2] + dz_L), dim=-1
    )
    des_R = torch.stack(
        (hrR[:, 0] + dxy_R[:, 0], hrR[:, 1] + dxy_R[:, 1], hrR[:, 2] + dz_R), dim=-1
    )
    off_scale = torch.tensor([0.40, 0.38, 0.22], device=dev)
    bias_L = torch.tensor([0.05, -0.21, 0.18], device=dev)
    bias_R = torch.tensor([0.05, 0.21, 0.18], device=dev)
    raw_L = (des_L / off_scale) - bias_L
    raw_R = (des_R / off_scale) - bias_R

    act = torch.zeros((n, 10), device=dev)
    act[:, 0] = torch.where(ws_ready, vx_ws, 0.0)
    act[:, 1] = torch.where(ws_ready, vy_ws, 0.0)
    act[:, 2] = torch.where(ws_ready, wz_ws, 0.0)
    act[:, 3:6] = torch.where(ws_ready[:, None], raw_L.clamp(-1.0, 1.0), 0.0)
    act[:, 6:9] = torch.where(ws_ready[:, None], raw_R.clamp(-1.0, 1.0), 0.0)
    if noise_std > 0.0:
        act = (act + torch.randn_like(act) * noise_std).clamp(-1.0, 1.0)
    return act


def evaluate_policy(
    *,
    num_episodes: int,
    device: str,
    seed: int,
    policy_kind: str,
    checkpoint: Path | None,
    stress_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate a deterministic policy across held-out wide-domain industrial scenarios."""
    prior_only = policy_kind == "nominal_guide"
    cfg = luna680_industrial_cell_env_cfg(
        play=False,
        stress_mode=stress_mode,
        prior_only=prior_only,
        visual_meshes=False,
    )
    cfg.scene.num_envs = num_episodes
    env = ManagerBasedRlEnv(cfg=cfg, device=device)

    scenarios = sample_industrial_scenarios(
        num_episodes, device=device, stress_mode=stress_mode, rng_seed=seed
    )
    env._scenario_override = scenarios

    policy_fn: Callable[[Any], torch.Tensor]
    venv: RslRlVecEnvWrapper | None = None
    if policy_kind == "nominal_guide":
        obs, _ = env.reset()
        policy_fn = lambda _o: torch.zeros(  # noqa: E731
            (num_episodes, env.action_manager.total_action_dim), device=device
        )
    elif policy_kind == "flashsac":
        assert checkpoint is not None
        obs, _ = env.reset()
        agent = FlashSACAgent.load(checkpoint, num_envs=num_episodes, device=device)
        policy_fn = lambda o: agent.act_inference(o["actor"])  # noqa: E731
    elif policy_kind == "ppo":
        assert checkpoint is not None
        venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
        rl_cfg = dataclasses.asdict(load_rl_cfg("Postman-Luna680-IndustrialCell"))
        rl_cfg["logger"] = "tensorboard"
        runner = MjlabOnPolicyRunner(venv, rl_cfg, log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        ppo_pi = runner.get_inference_policy(device=device)
        obs = venv.get_observations()
        policy_fn = ppo_pi
    else:
        raise ValueError(f"unknown policy_kind: {policy_kind}")

    max_steps = int(round(cfg.episode_length_s / (cfg.decimation * cfg.sim.mujoco.timestep)))
    ep_return = torch.zeros(num_episodes, device=device)
    ever_collided = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    final_state: dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        for step_i in range(max_steps):
            actions = policy_fn(obs)
            if venv is not None:
                obs, rew, _, _ = venv.step(actions)
            else:
                obs, rew, _, _, _ = env.step(actions)
            ep_return += rew
            ever_collided |= env._industrial_state["ep_collided"]
            if step_i == max_steps - 2:
                final_snap = _compute_snapshot(env)
                final_state = {
                    "ep_collided": ever_collided.clone()
                    | env._industrial_state["ep_collided"].clone(),
                    "ep_min_gantry_clear": env._industrial_state["ep_min_gantry_clear"].clone(),
                    "ep_max_roll_deg": env._industrial_state["ep_max_roll_deg"].clone(),
                    "ep_power_sum": env._industrial_state["ep_power_sum"].clone(),
                    "ep_steps": env._industrial_state["ep_steps"].clone(),
                    "tote_pos_err": final_snap["tote_pos_err"].clone(),
                    "tote_yaw_err": final_snap["tote_yaw_err"].clone(),
                    "docked": final_snap["docked"].clone(),
                }

    docked = final_state["docked"]
    collided = final_state["ep_collided"]
    success = docked & (~collided)
    pos_mm = (final_state["tote_pos_err"] * 1000.0).cpu().numpy()
    yaw_deg = np.rad2deg(final_state["tote_yaw_err"].abs().cpu().numpy())
    min_oh_cm = (final_state["ep_min_gantry_clear"] * 100.0).cpu().numpy()
    roll_deg = final_state["ep_max_roll_deg"].cpu().numpy()
    steps = final_state["ep_steps"].clamp(min=1).float()
    power_w = (final_state["ep_power_sum"] / steps).cpu().numpy()

    env.close()
    return {
        "episodes": int(num_episodes),
        "success_rate": float(success.float().mean().item()),
        "docked_rate": float(docked.float().mean().item()),
        "collision_rate": float(collided.float().mean().item()),
        "median_tote_pos_err_mm": float(np.median(pos_mm)),
        "p90_tote_pos_err_mm": float(np.percentile(pos_mm, 90)),
        "median_tote_yaw_err_deg": float(np.median(yaw_deg)),
        "min_gantry_clearance_cm": float(np.min(min_oh_cm)),
        "p05_gantry_clearance_cm": float(np.percentile(min_oh_cm, 5)),
        "median_gantry_clearance_cm": float(np.median(min_oh_cm)),
        "max_roll_sway_deg": float(np.max(roll_deg)),
        "mean_power_w": float(np.mean(power_w)),
        "mean_return": float(ep_return.mean().item()),
    }


def train_flashsac(
    *,
    out_dir: Path,
    num_envs: int,
    interaction_steps: int,
    eval_every: int,
    seed: int,
    eval_seed: int,
) -> tuple[Path, dict[str, Any]]:
    """Train asymmetric off-policy FlashSAC on RTX 4090 mujoco_warp."""
    ckpt_dir = out_dir / "flashsac_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = luna680_industrial_cell_env_cfg(
        play=False, stress_mode=False, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    obs_dict, _ = env.reset()
    env.episode_length_buf = torch.randint(
        0, 60, (num_envs,), device="cuda:0", dtype=env.episode_length_buf.dtype
    )

    sac_cfg = FlashSACConfig(
        actor_obs_dim=int(obs_dict["actor"].shape[-1]),
        critic_obs_dim=int(obs_dict["critic"].shape[-1]),
        action_dim=int(env.action_manager.total_action_dim),
        seed=seed,
        n_step=3,
        gamma=0.985,
        actor_num_blocks=2,
        actor_hidden_dim=256,
        critic_num_blocks=2,
        critic_hidden_dim=512,
        critic_num_bins=101,
        buffer_max_length=1_500_000,
        buffer_min_length=65_536,
        sample_batch_size=2048,
        lr_decay_steps=max(2000, (interaction_steps - 128) * 4),
        amp_dtype="bfloat16",
    )
    agent = FlashSACAgent(sac_cfg, num_envs=num_envs, device="cuda:0")

    done_mask = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
    warmup_mean = torch.zeros((num_envs, sac_cfg.action_dim), device="cuda:0")
    warmup_std = torch.full((num_envs, sac_cfg.action_dim), 0.35, device="cuda:0")
    ep_succ_buf: list[float] = []
    ep_coll_buf: list[float] = []
    history: list[dict[str, float]] = []
    best_score = -1e9
    best_ckpt = out_dir / "flashsac_best.pt"
    last_info: dict[str, float] = {}

    print(
        f"[FlashSAC] Training ({num_envs} envs x {interaction_steps} steps = "
        f"{num_envs * interaction_steps:,} RL steps on cuda:0 BF16)..."
    )
    t0 = time.perf_counter()
    for step_idx in range(1, interaction_steps + 1):
        a_obs = obs_dict["actor"]
        c_obs = obs_dict["critic"]
        if agent.can_update():
            action = agent.act_training(a_obs, done_mask)
            if step_idx <= 3500:
                qtr = num_envs // 4
                action[:qtr] = _noisy_pocket_explore(a_obs[:qtr], noise_std=0.12)
        else:
            half = num_envs // 2
            action = agent.noise.sample(warmup_mean, warmup_std, done_mask)
            action[:half] = _noisy_pocket_explore(a_obs[:half], noise_std=0.14)

        next_obs_dict, rew, term, trunc, _ = env.step(action)
        done_now = term.bool() | trunc.bool()
        next_a = next_obs_dict["actor"].clone()
        next_c = next_obs_dict["critic"].clone()
        if done_now.any():
            st = env._industrial_state
            next_a[done_now] = st["final_actor_obs"][done_now]
            next_c[done_now] = st["final_critic_obs"][done_now]
            ep_succ_buf.extend(st["last_ep_success"][done_now].float().tolist())
            ep_coll_buf.extend(st["last_ep_collided"][done_now].float().tolist())

        agent.store_transition(
            actor_obs=a_obs,
            critic_obs=c_obs,
            action=action,
            reward=rew,
            terminated=term,
            truncated=trunc,
            next_actor_obs=next_a,
            next_critic_obs=next_c,
        )
        obs_dict = next_obs_dict
        done_mask = done_now

        if agent.can_update():
            agent.cfg.actor_bc_alpha = 0.05 * max(0.0, 1.0 - step_idx / 2500.0)
            for _ in range(4):
                last_info = agent.update()

        if step_idx % 250 == 0:
            elapsed = time.perf_counter() - t0
            tot_steps = step_idx * num_envs
            recent_s = float(np.mean(ep_succ_buf[-512:])) * 100.0 if ep_succ_buf else 0.0
            recent_c = float(np.mean(ep_coll_buf[-512:])) * 100.0 if ep_coll_buf else 0.0
            print(
                f"[FlashSAC {step_idx:5d}/{interaction_steps}] env_steps={tot_steps:>9,} "
                f"sps={tot_steps / elapsed:6.0f} q_loss={last_info.get('critic_loss', 0):.3f} "
                f"train_succ={recent_s:5.1f}% coll={recent_c:4.1f}%"
            )

        if step_idx % eval_every == 0 or step_idx == interaction_steps:
            cp = ckpt_dir / f"flashsac_{step_idx}.pt"
            agent.save(cp)
            metrics = evaluate_policy(
                num_episodes=128,
                device="cuda:0",
                seed=eval_seed + 99,
                policy_kind="flashsac",
                checkpoint=cp,
                stress_mode=False,
            )
            metrics["env_steps"] = float(step_idx * num_envs)
            metrics["step"] = float(step_idx)
            history.append(metrics)
            score = (
                metrics["success_rate"]
                - 2.0 * metrics["collision_rate"]
                - 1e-4 * metrics["median_tote_pos_err_mm"]
            )
            print(
                f"  -> [Eval @ {step_idx * num_envs:,} steps] "
                f"succ={metrics['success_rate'] * 100:5.1f}% "
                f"coll={metrics['collision_rate'] * 100:4.2f}% "
                f"pos={metrics['median_tote_pos_err_mm']:5.1f}mm "
                f"yaw={metrics['median_tote_yaw_err_deg']:4.1f}deg "
                f"oh_min={metrics['min_gantry_clearance_cm']:4.1f}cm"
            )
            if score >= best_score:
                best_score = score
                shutil.copy2(cp, best_ckpt)

    train_sec = time.perf_counter() - t0
    total_ctrl_steps = interaction_steps * num_envs
    env.close()
    return best_ckpt, {
        "train_seconds": train_sec,
        "total_ctrl_steps": total_ctrl_steps,
        "ctrl_steps_per_sec": total_ctrl_steps / max(train_sec, 1e-6),
        "phys_steps_per_sec": (total_ctrl_steps * 5.0) / max(train_sec, 1e-6),
        "updates": agent.update_step,
        "history": history,
    }


def train_ppo(
    *,
    out_dir: Path,
    num_envs: int,
    iterations: int,
    seed: int,
    eval_seed: int,
) -> tuple[Path, dict[str, Any]]:
    """Train matched-budget RSL-RL PPO comparison baseline on same expanded domain."""
    ckpt_dir = out_dir / "ppo_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = luna680_industrial_cell_env_cfg(
        play=False, stress_mode=False, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = num_envs
    rl_cfg = load_rl_cfg("Postman-Luna680-IndustrialCell")
    tcfg = dataclasses.asdict(rl_cfg)
    tcfg["seed"] = seed
    tcfg["logger"] = "tensorboard"
    tcfg["max_iterations"] = iterations
    tcfg["save_interval"] = max(25, iterations // 6)

    print(f"[PPO] Launching matched wide-domain PPO ({num_envs} envs x {iterations} iters)...")
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    env.episode_length_buf = torch.randint(
        0, 60, (num_envs,), device="cuda:0", dtype=env.episode_length_buf.dtype
    )
    runner = MjlabOnPolicyRunner(venv, tcfg, log_dir=str(ckpt_dir), device="cuda:0")
    t0 = time.perf_counter()
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    train_sec = time.perf_counter() - t0
    final_ckpt = ckpt_dir / f"model_{iterations}.pt"
    runner.save(str(final_ckpt))
    env.close()

    total_ctrl_steps = iterations * num_envs * tcfg["num_steps_per_env"]
    history: list[dict[str, float]] = []
    best_score = -1e9
    best_ckpt = out_dir / "ppo_best.pt"
    ckpts = sorted(
        ckpt_dir.glob("model_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1,
    )
    for cp in ckpts:
        it_str = cp.stem.split("_")[1]
        if not it_str.isdigit() or int(it_str) == 0:
            continue
        it_num = int(it_str)
        metrics = evaluate_policy(
            num_episodes=128,
            device="cuda:0",
            seed=eval_seed + 99,
            policy_kind="ppo",
            checkpoint=cp,
            stress_mode=False,
        )
        metrics["env_steps"] = float(it_num * num_envs * tcfg["num_steps_per_env"])
        metrics["iteration"] = float(it_num)
        history.append(metrics)
        score = (
            metrics["success_rate"]
            - 2.0 * metrics["collision_rate"]
            - 1e-4 * metrics["median_tote_pos_err_mm"]
        )
        print(
            f"[PPO Eval @ {int(metrics['env_steps']):,}] "
            f"succ={metrics['success_rate'] * 100:5.1f}% "
            f"coll={metrics['collision_rate'] * 100:4.2f}% "
            f"pos={metrics['median_tote_pos_err_mm']:5.1f}mm"
        )
        if score >= best_score:
            best_score = score
            shutil.copy2(cp, best_ckpt)

    return best_ckpt, {
        "train_seconds": train_sec,
        "total_ctrl_steps": total_ctrl_steps,
        "ctrl_steps_per_sec": total_ctrl_steps / max(train_sec, 1e-6),
        "phys_steps_per_sec": (total_ctrl_steps * 5.0) / max(train_sec, 1e-6),
        "history": history,
    }


def _plot_comparison_curves(
    sac_hist: list[dict[str, float]],
    ppo_hist: list[dict[str, float]],
    out_png: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=170)
    if sac_hist:
        x_s = [h["env_steps"] / 1e6 for h in sac_hist]
        ax1.plot(
            x_s,
            [h["success_rate"] * 100 for h in sac_hist],
            "o-",
            color="#0284c7",
            lw=2.4,
            label="FlashSAC Success (%)",
        )
        ax2.plot(
            x_s,
            [h["median_tote_pos_err_mm"] for h in sac_hist],
            "o-",
            color="#059669",
            lw=2.4,
            label="FlashSAC Median Err (mm)",
        )
    if ppo_hist:
        x_p = [h["env_steps"] / 1e6 for h in ppo_hist]
        ax1.plot(
            x_p,
            [h["success_rate"] * 100 for h in ppo_hist],
            "s--",
            color="#d97706",
            lw=2.0,
            label="RSL-RL PPO Success (%)",
        )
        ax2.plot(
            x_p,
            [h["median_tote_pos_err_mm"] for h in ppo_hist],
            "s--",
            color="#dc2626",
            lw=2.0,
            label="RSL-RL PPO Median Err (mm)",
        )

    ax1.set_title("Expanded Wide-Domain Success Rate (Zero Collision)")
    ax1.set_xlabel("Environment Steps (Millions, 512 GPU Envs)")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.axhline(55.0, color="#64748b", ls=":", lw=1.4, label="55 mm Dock Threshold")
    ax2.set_title("Precision KLT Tote Docking Error")
    ax2.set_xlabel("Environment Steps (Millions)")
    ax2.set_ylabel("Median Position Error (mm)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=("flashsac", "ppo", "both"), default="both")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--flashsac-steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--ppo-iters", type=int, default=192)
    parser.add_argument("--eval-episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20261201)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    sac_ckpt = out_dir / "flashsac_best.pt"
    ppo_ckpt = out_dir / "ppo_best.pt"
    if not args.eval_only:
        sac_meta: dict[str, Any] = {"history": []}
        ppo_meta: dict[str, Any] = {"history": []}

        if args.algo in ("flashsac", "both"):
            sac_ckpt, sac_meta = train_flashsac(
                out_dir=out_dir,
                num_envs=args.num_envs,
                interaction_steps=args.flashsac_steps,
                eval_every=args.eval_every,
                seed=args.seed,
                eval_seed=args.eval_seed,
            )
        if args.algo in ("ppo", "both"):
            ppo_ckpt, ppo_meta = train_ppo(
                out_dir=out_dir,
                num_envs=args.num_envs,
                iterations=args.ppo_iters,
                seed=args.seed,
                eval_seed=args.eval_seed,
            )

        _plot_comparison_curves(
            sac_meta.get("history", []),
            ppo_meta.get("history", []),
            out_dir / "training_curve.png",
        )
        (out_dir / "training_metrics.json").write_text(
            json.dumps({"flashsac": sac_meta, "ppo": ppo_meta}, indent=2)
        )

    summary: dict[str, Any] = {
        "task_id": "Postman-Luna680-IndustrialCell",
        "backend": "mujoco_warp (cuda:0)",
        "domain_envelope": {
            "init_x": [-0.30, 0.20],
            "init_y": [-0.42, 0.42],
            "init_yaw": [-0.42, 0.42],
            "obs1_y": [-0.38, 0.38],
            "obs2_y": [-0.38, 0.38],
            "oh_z_bottom": [1.44, 1.62],
            "oh_yaw": [-0.16, 0.16],
            "tote_x": [3.42, 3.50],
            "tote_y": [-0.40, 0.40],
            "tote_yaw": [-0.40, 0.40],
            "goal_x": [3.62, 3.76],
            "goal_y": [-0.46, 0.46],
            "goal_yaw": [-0.28, 0.28],
            "tote_friction_scale": [0.70, 1.40],
            "tote_mass_scale_e2a": [0.74, 1.43],
        },
        "eval_seed": args.eval_seed,
        "nominal_wbc_guide": evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed,
            policy_kind="nominal_guide",
            checkpoint=None,
            stress_mode=False,
        ),
    }
    if ppo_ckpt.is_file():
        summary["rsl_rl_ppo_wide"] = evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed,
            policy_kind="ppo",
            checkpoint=ppo_ckpt,
            stress_mode=False,
        )
    if sac_ckpt.is_file():
        summary["flash_sac_wide"] = evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed,
            policy_kind="flashsac",
            checkpoint=sac_ckpt,
            stress_mode=False,
        )
        summary["flash_sac_extreme_dr"] = evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed + 1000,
            policy_kind="flashsac",
            checkpoint=sac_ckpt,
            stress_mode=True,
        )

    eval_path = out_dir / "evaluation.json"
    eval_path.write_text(json.dumps(summary, indent=2))
    print(f"[Done] Wrote {eval_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
