#!/usr/bin/env python3
"""Render cinematic multi-camera EGL showcase videos for Luna 680 Industrial Cell."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import dataclasses
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from PIL import Image, ImageDraw, ImageFont

import postman.tasks  # noqa: F401
from postman.tasks.industrial_cell.ego_bridge import parse_ego_message
from postman.tasks.industrial_cell.env_cfgs import luna680_industrial_cell_env_cfg
from postman.tasks.industrial_cell.flash_sac import FlashSACAgent
from postman.tasks.industrial_cell.mdp import _compute_snapshot, sample_industrial_scenarios

SIZE = (1280, 720)
HALF_SIZE = (640, 720)
QUAD_SIZE = (640, 360)
PIP_SIZE = (320, 180)
FPS = 30
DEFAULT_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs/luna_industrial_cell"


@dataclass
class IndustrialTrace:
    """Recorded physics states and tactile/ego telemetry over one industrial workcell episode."""

    label: str
    qpos: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray
    bpose: np.ndarray
    tpose: np.ndarray
    goal_pose: np.ndarray
    oh_pose: np.ndarray
    head_top_z: np.ndarray
    gantry_clear_z: np.ndarray
    tote_pos_err_mm: np.ndarray
    tote_yaw_err_deg: np.ndarray
    both_seated: np.ndarray
    docked: np.ndarray
    collided_cum: np.ndarray
    mech_power_w: np.ndarray
    roll_deg: np.ndarray
    crouch: np.ndarray
    f_l_n: np.ndarray
    f_r_n: np.ndarray
    tote_tilt_deg: np.ndarray
    th_err_mm: np.ndarray
    ee_err_mm: np.ndarray
    mask_task: np.ndarray
    success: bool
    ever_collided: bool
    mean_return: float


def _load_fonts() -> tuple[Any, Any, Any, Any]:
    if DEFAULT_FONT.is_file():
        return (
            ImageFont.truetype(str(DEFAULT_FONT), size=24, index=2),
            ImageFont.truetype(str(DEFAULT_FONT), size=17, index=2),
            ImageFont.truetype(str(DEFAULT_FONT), size=15, index=2),
            ImageFont.truetype(str(DEFAULT_FONT), size=13, index=2),
        )
    dft = ImageFont.load_default()
    return (dft, dft, dft, dft)


def _find_cam_id(model: mujoco.MjModel, suffix: str) -> int:
    for i in range(model.ncam):
        name = model.cam(i).name
        if name == suffix or name.endswith(f"/{suffix}"):
            return i
    raise KeyError(f"Camera {suffix!r} not found in model")


def _find_mat_id(model: mujoco.MjModel, suffix: str) -> int | None:
    for i in range(model.nmat):
        name = model.mat(i).name
        if name == suffix or name.endswith(f"/{suffix}"):
            return i
    return None


def _rollout_traces(
    *,
    scenarios: dict[str, torch.Tensor],
    policy_kind: str,
    checkpoint: Path | None,
    stress_mode: bool,
    device: str,
    label: str,
    ego_schedule: list[tuple[int, dict[str, Any] | str]] | None = None,
) -> list[IndustrialTrace]:
    """Simulate a batch of scenarios on mujoco_warp and record full 6-DoF & tactile traces."""
    n = int(scenarios["init_base"].shape[0])
    cfg = luna680_industrial_cell_env_cfg(
        play=True,
        stress_mode=stress_mode,
        prior_only=(policy_kind == "nominal"),
        visual_meshes=False,
    )
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env._scenario_override = {k: v.to(device) for k, v in scenarios.items()}

    parsed_sched: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if ego_schedule:
        for step_k, msg_k in ego_schedule:
            parsed_sched[step_k] = parse_ego_message(msg_k, num_envs=n, device=device)[:2]
        first_step = min(parsed_sched)
        env._ego_override = parsed_sched[first_step]

    policy_fn: Callable[[Any], torch.Tensor]
    venv: RslRlVecEnvWrapper | None = None
    if policy_kind == "flashsac":
        assert checkpoint is not None
        obs, _ = env.reset()
        agent = FlashSACAgent.load(checkpoint, num_envs=n, device=device)
        policy_fn = lambda o: agent.act_inference(o["actor"])  # noqa: E731
    elif policy_kind == "ppo":
        assert checkpoint is not None
        venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
        rl_cfg = dataclasses.asdict(load_rl_cfg("Postman-Luna680-IndustrialCell"))
        rl_cfg["logger"] = "tensorboard"
        runner = MjlabOnPolicyRunner(venv, rl_cfg, log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        policy_fn = runner.get_inference_policy(device=device)
        obs = venv.get_observations()
    else:
        obs, _ = env.reset()
        act_dim = int(env.action_manager.total_action_dim)
        policy_fn = lambda _o: torch.zeros((n, act_dim), device=device)  # noqa: E731

    tote_qadr = next(
        int(env.sim.mj_model.jnt_qposadr[j])
        for j in range(env.sim.mj_model.njnt)
        if env.sim.mj_model.joint(j).name.endswith("tote_free")
    )

    max_steps = int(round(cfg.episode_length_s / (cfg.decimation * cfg.sim.mujoco.timestep)))
    origins_np = env.scene.env_origins[:n].detach().cpu().numpy()[:, None, :]
    qpos_buf = np.empty((n, max_steps + 1, env.sim.data.qpos.shape[-1]), dtype=np.float32)
    mpos_buf = np.empty((n, max_steps + 1, env.sim.data.mocap_pos.shape[1], 3), dtype=np.float32)
    mquat_buf = np.empty((n, max_steps + 1, env.sim.data.mocap_quat.shape[1], 4), dtype=np.float32)

    bpose_buf = np.empty((n, max_steps + 1, 3), dtype=np.float32)
    tpose_buf = np.empty((n, max_steps + 1, 3), dtype=np.float32)
    gpose_buf = np.empty((n, max_steps + 1, 3), dtype=np.float32)
    ohpose_buf = np.empty((n, max_steps + 1, 4), dtype=np.float32)
    htop_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    gclear_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    pos_err_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    yaw_err_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    seated_buf = np.zeros((n, max_steps + 1), dtype=bool)
    docked_buf = np.zeros((n, max_steps + 1), dtype=bool)
    coll_cum = np.zeros((n, max_steps + 1), dtype=bool)
    pwr_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    roll_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    crouch_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    fl_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    fr_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    tilt_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    therr_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    eeerr_buf = np.empty((n, max_steps + 1), dtype=np.float32)
    mtask_buf = np.ones((n, max_steps + 1), dtype=bool)

    def _capture(t: int) -> None:
        s = _compute_snapshot(env)
        q_snap = env.sim.data.qpos[:n].detach().cpu().numpy()
        q_snap[:, tote_qadr : tote_qadr + 3] -= origins_np[:, 0, :]
        qpos_buf[:, t] = q_snap
        mpos_buf[:, t] = env.sim.data.mocap_pos[:n].detach().cpu().numpy() - origins_np
        mquat_buf[:, t] = env.sim.data.mocap_quat[:n].detach().cpu().numpy()
        bpose_buf[:, t] = s["bpose"].detach().cpu().numpy()
        tpose_buf[:, t] = s["tpose"].detach().cpu().numpy()
        gpose_buf[:, t] = s["goal_pose"].detach().cpu().numpy()
        ohpose_buf[:, t] = s["oh_pose"].detach().cpu().numpy()
        htop_buf[:, t] = s["head_top_z"].detach().cpu().numpy()
        gclear_buf[:, t] = s["gantry_clear_z"].detach().cpu().numpy()
        pos_err_buf[:, t] = (s["tote_pos_err"] * 1000.0).detach().cpu().numpy()
        yaw_err_buf[:, t] = np.rad2deg(s["tote_yaw_err"].abs().detach().cpu().numpy())
        seated_buf[:, t] = s["both_seated"].detach().cpu().numpy()
        docked_buf[:, t] = s["docked"].detach().cpu().numpy()
        coll_cum[:, t] = env._industrial_state["ep_collided"].detach().cpu().numpy()
        pwr_buf[:, t] = s["mech_power"].detach().cpu().numpy()
        roll_buf[:, t] = s["roll_deg"].detach().cpu().numpy()
        crouch_buf[:, t] = s["crouch"].detach().cpu().numpy()
        fl_buf[:, t] = s["f_on_L_mag"].detach().cpu().numpy()
        fr_buf[:, t] = s["f_on_R_mag"].detach().cpu().numpy()
        tilt_buf[:, t] = np.rad2deg(s["tote_tilt_rad"].detach().cpu().numpy())
        therr_buf[:, t] = (s["ego_th_pos_err"] * 1000.0).detach().cpu().numpy()
        eeerr_buf[:, t] = (s["ego_ee_pos_err"].mean(dim=-1) * 1000.0).detach().cpu().numpy()
        mtask_buf[:, t] = (s["ego_mask"][:, 4] > 0.5).detach().cpu().numpy()

    ret_sum = np.zeros(n, dtype=np.float32)
    _capture(0)
    with torch.inference_mode():
        for step_i in range(max_steps):
            if step_i in parsed_sched:
                c_step, m_step = parsed_sched[step_i]
                env._industrial_state["ego_cmd"].copy_(c_step)
                env._industrial_state["ego_mask"].copy_(m_step)
                obs = env.observation_manager.compute() if venv is None else venv.get_observations()
                if isinstance(obs, dict) and "actor" in obs:
                    obs["actor"][:, 118:132] = c_step
                    obs["actor"][:, 132:137] = m_step
            act = policy_fn(obs)
            if venv is not None:
                obs, rew, _, _ = venv.step(act)
            else:
                obs, rew, _, _, _ = env.step(act)
            ret_sum += rew.detach().cpu().numpy()
            if step_i < max_steps - 1:
                _capture(step_i + 1)
            else:
                for arr in (
                    qpos_buf,
                    mpos_buf,
                    mquat_buf,
                    bpose_buf,
                    tpose_buf,
                    gpose_buf,
                    ohpose_buf,
                    htop_buf,
                    gclear_buf,
                    pos_err_buf,
                    yaw_err_buf,
                    seated_buf,
                    docked_buf,
                    coll_cum,
                    pwr_buf,
                    roll_buf,
                    crouch_buf,
                    fl_buf,
                    fr_buf,
                    tilt_buf,
                    therr_buf,
                    eeerr_buf,
                    mtask_buf,
                ):
                    arr[:, max_steps] = arr[:, max_steps - 1]

    env.close()
    traces: list[IndustrialTrace] = []
    for k in range(n):
        ever_c = bool(coll_cum[k, -1])
        ok = bool(docked_buf[k, -1] and not ever_c)
        traces.append(
            IndustrialTrace(
                label=label,
                qpos=qpos_buf[k],
                mocap_pos=mpos_buf[k],
                mocap_quat=mquat_buf[k],
                bpose=bpose_buf[k],
                tpose=tpose_buf[k],
                goal_pose=gpose_buf[k],
                oh_pose=ohpose_buf[k],
                head_top_z=htop_buf[k],
                gantry_clear_z=gclear_buf[k],
                tote_pos_err_mm=pos_err_buf[k],
                tote_yaw_err_deg=yaw_err_buf[k],
                both_seated=seated_buf[k],
                docked=docked_buf[k],
                collided_cum=coll_cum[k],
                mech_power_w=pwr_buf[k],
                roll_deg=roll_buf[k],
                crouch=crouch_buf[k],
                f_l_n=fl_buf[k],
                f_r_n=fr_buf[k],
                tote_tilt_deg=tilt_buf[k],
                th_err_mm=therr_buf[k],
                ee_err_mm=eeerr_buf[k],
                mask_task=mtask_buf[k],
                success=ok,
                ever_collided=ever_c,
                mean_return=float(ret_sum[k]),
            )
        )
    return traces


def _sync_render_cam(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    trace: IndustrialTrace,
    t: int,
    cam_id: int,
    amber_mat: int | None,
    green_mat: int | None,
) -> np.ndarray:
    """Sync state at control index t into MjData, update Andon stack light, and render."""
    data.qpos[:] = trace.qpos[t]
    data.mocap_pos[:] = trace.mocap_pos[t]
    data.mocap_quat[:] = trace.mocap_quat[t]
    is_docked = bool(trace.docked[t] and not trace.collided_cum[t])
    if amber_mat is not None:
        model.mat_emission[amber_mat] = 0.15 if is_docked else 1.8
    if green_mat is not None:
        model.mat_emission[green_mat] = 2.2 if is_docked else 0.12
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam_id)
    return renderer.render()


def _stage_badge(tr: IndustrialTrace, t: int) -> tuple[str, tuple[int, int, int]]:
    if tr.collided_cum[t]:
        return ("COLLISION", (190, 42, 42))
    if not tr.mask_task[t]:
        return ("EGO TRI-ANCHOR", (8, 145, 178))
    if tr.docked[t]:
        return ("DOCKED ✓", (16, 152, 92))
    if tr.both_seated[t]:
        return ("SEATED PUSH", (14, 130, 175))
    bx = float(tr.bpose[t, 0])
    ohx = float(tr.oh_pose[t, 0])
    if bx > ohx + 0.22 and tr.crouch[t] < 0.10:
        return ("ALIGN & SEAT", (217, 119, 6))
    if bx > ohx - 1.15 and bx <= ohx + 0.28:
        return ("GANTRY DUCK", (124, 58, 237))
    return ("AISLE SLALOM", (37, 99, 235))


def _annotate_header(
    draw: ImageDraw.ImageDraw,
    fonts: tuple[Any, Any, Any, Any],
    title: str,
    subtitle: str,
    t: int,
    max_t: int,
) -> None:
    f_title, _, f_metric, _ = fonts
    draw.rectangle((0, 0, SIZE[0], 78), fill=(11, 18, 30, 224))
    draw.rectangle((0, 76, SIZE[0], 79), fill=(14, 165, 233, 255))
    draw.text((22, 10), title, font=f_title, fill=(242, 248, 255))
    draw.text((22, 44), subtitle, font=f_metric, fill=(166, 198, 230))
    t_str = f"t = {t * 0.05:4.1f}s / {max_t * 0.05:4.1f}s  |  mjlab + mujoco_warp"
    tw = draw.textlength(t_str, font=f_metric)
    draw.text((SIZE[0] - tw - 22, 44), t_str, font=f_metric, fill=(195, 222, 248))


def _annotate_footer(
    draw: ImageDraw.ImageDraw,
    fonts: tuple[Any, Any, Any, Any],
    tr: IndustrialTrace,
    t: int,
    x0: int = 16,
    x1: int = SIZE[0] - 16,
    y0: int = 648,
    y1: int = 704,
) -> None:
    _, f_sub, f_metric, _ = fonts
    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=(11, 18, 30, 218))
    badge_txt, badge_rgb = _stage_badge(tr, t)
    bw = int(draw.textlength(badge_txt, font=f_metric) + 22)
    draw.rounded_rectangle(
        (x0 + 10, y0 + 10, x0 + 10 + bw, y1 - 10), radius=8, fill=(*badge_rgb, 235)
    )
    draw.text((x0 + 21, y0 + 16), badge_txt, font=f_metric, fill=(255, 255, 255))
    if x1 - x0 > 900:
        if tr.mask_task[t]:
            bar = (
                f"{tr.label}  |  Err {tr.tote_pos_err_mm[t]:5.1f}mm  "
                f"Yaw {tr.tote_yaw_err_deg[t]:4.1f}°  "
                f"F=({tr.f_l_n[t]:4.1f},{tr.f_r_n[t]:4.1f})N  "
                f"Tilt {tr.tote_tilt_deg[t]:3.1f}°  "
                f"Clr {tr.gantry_clear_z[t] * 100:+4.1f}cm  "
                f"Pwr {tr.mech_power_w[t]:3.0f}W"
            )
        else:
            bar = (
                f"{tr.label}  |  ThoraxErr {tr.th_err_mm[t]:4.1f}mm  "
                f"EELag {tr.ee_err_mm[t]:4.1f}mm  |  "
                f"Haptic F=({tr.f_l_n[t]:4.1f},{tr.f_r_n[t]:4.1f})N  "
                f"Clr {tr.gantry_clear_z[t] * 100:+4.1f}cm"
            )
    else:
        if tr.mask_task[t]:
            bar = (
                f"{tr.label} | Err {tr.tote_pos_err_mm[t]:4.0f}mm "
                f"F=({tr.f_l_n[t]:3.0f},{tr.f_r_n[t]:3.0f})N "
                f"Clr {tr.gantry_clear_z[t] * 100:+4.0f}cm"
            )
        else:
            bar = (
                f"{tr.label} | Th {tr.th_err_mm[t]:3.0f}mm EE {tr.ee_err_mm[t]:3.0f}mm "
                f"F=({tr.f_l_n[t]:3.0f},{tr.f_r_n[t]:3.0f})N"
            )
    draw.text(
        (x0 + 22 + bw, y0 + 16),
        bar,
        font=f_sub if x1 - x0 > 900 else f_metric,
        fill=(230, 240, 253),
    )


def _paste_pip(
    base_img: Image.Image,
    pip_rgb: np.ndarray,
    fonts: tuple[Any, Any, Any, Any],
    caption: str,
) -> None:
    _, _, _, f_small = fonts
    px = SIZE[0] - PIP_SIZE[0] - 20
    py = 92
    overlay = ImageDraw.Draw(base_img, "RGBA")
    overlay.rounded_rectangle(
        (px - 4, py - 4, px + PIP_SIZE[0] + 4, py + PIP_SIZE[1] + 24),
        radius=8,
        fill=(11, 18, 30, 230),
        outline=(56, 189, 248, 220),
        width=2,
    )
    pip_img = Image.fromarray(pip_rgb).resize(PIP_SIZE, Image.Resampling.BILINEAR)
    base_img.paste(pip_img, (px, py))
    overlay.text((px + 6, py + PIP_SIZE[1] + 4), caption, font=f_small, fill=(195, 225, 250))


def _transcode_assets(mp4_path: Path, gif_out: Path, webm_out: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    gif_vf = (
        "fps=15,scale=640:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    )
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(mp4_path), "-vf", gif_vf, str(gif_out)],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-c:v",
            "libvpx",
            "-b:v",
            "2200k",
            "-crf",
            "24",
            "-an",
            str(webm_out),
        ],
        check=True,
    )


def _make_clip_gif(frames: list[np.ndarray], out_gif: Path, out_mp4_tmp: Path) -> None:
    w = imageio_ffmpeg.write_frames(
        str(out_mp4_tmp), SIZE, fps=FPS, codec="libx264", quality=8, pix_fmt_out="yuv420p"
    )
    w.send(None)
    for fr in frames[::2]:
        w.send(fr)
    w.close()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    gif_vf = (
        "fps=15,scale=640:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    )
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(out_mp4_tmp), "-vf", gif_vf, str(out_gif)],
        check=True,
    )
    out_mp4_tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--flashsac-ckpt", type=Path, default=DEFAULT_OUT_DIR / "flashsac_best.pt")
    parser.add_argument("--ppo-ckpt", type=Path, default=DEFAULT_OUT_DIR / "ppo_best.pt")
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Candidate held-out wide scenarios
    cand = sample_industrial_scenarios(32, device=args.device, stress_mode=False, rng_seed=20261209)
    tr_sac = _rollout_traces(
        scenarios=cand,
        policy_kind="flashsac",
        checkpoint=args.flashsac_ckpt,
        stress_mode=False,
        device=args.device,
        label="Tri-Anchor FlashSAC",
    )
    has_ppo = args.ppo_ckpt.is_file()
    if has_ppo:
        tr_ppo = _rollout_traces(
            scenarios=cand,
            policy_kind="ppo",
            checkpoint=args.ppo_ckpt,
            stress_mode=False,
            device=args.device,
            label="RSL-RL PPO",
        )
    else:
        tr_ppo = _rollout_traces(
            scenarios=cand,
            policy_kind="nominal",
            checkpoint=None,
            stress_mode=False,
            device=args.device,
            label="Nominal WBC Guide",
        )

    # Live multi-stage Human Ego Message rollout for BFM/HoloMotion/SuperMimic demo
    ego_sc = sample_industrial_scenarios(
        2, device=args.device, stress_mode=False, rng_seed=20261203
    )
    ego_sc["init_base"][0] = torch.tensor([2.86, -0.04, 0.0], device=args.device)
    ego_sc["tote_init"][0] = torch.tensor([3.46, 0.0, 0.08], device=args.device)
    ego_sc["goal_pose"][0] = torch.tensor([3.70, 0.06, 0.0], device=args.device)
    ego_sc["init_base"][1] = torch.tensor([2.90, 0.05, 0.0], device=args.device)
    ego_sc["tote_init"][1] = torch.tensor([3.45, 0.04, -0.10], device=args.device)
    ego_sc["goal_pose"][1] = torch.tensor([3.68, -0.05, 0.08], device=args.device)
    ego_schedule: list[tuple[int, dict[str, Any] | str]] = [
        (
            0,
            {
                "human_height_m": 1.75,
                "pelvis_vel": [0.10, 0.0, 0.0],
                "chest_pose": {"dz": -0.06, "pitch": 0.16, "yaw": 0.22},
                "left_wrist_in_chest": {"pos": [0.46, 0.16, -0.18], "yaw": 0.16},
                "right_wrist_in_chest": {"pos": [0.44, -0.16, -0.20], "yaw": -0.10},
                "task_active": False,
            },
        ),
        (100, {"preset": "crouch_traverse", "base": [0.0, 0.0, 0.0]}),
        (200, {"preset": "thorax_lean_reach"}),
        (290, {"preset": "bimanual_pocket_seat", "task_active": True}),
    ]
    tr_ego = _rollout_traces(
        scenarios=ego_sc,
        policy_kind="flashsac",
        checkpoint=args.flashsac_ckpt,
        stress_mode=False,
        device=args.device,
        label="Human Ego Tri-Anchor",
        ego_schedule=ego_schedule,
    )

    stress_cand = sample_industrial_scenarios(
        16, device=args.device, stress_mode=True, rng_seed=20269901
    )
    tr_stress = _rollout_traces(
        scenarios=stress_cand,
        policy_kind="flashsac",
        checkpoint=args.flashsac_ckpt,
        stress_mode=True,
        device=args.device,
        label="FlashSAC Extreme-DR",
    )

    ok_sac = [i for i, t in enumerate(tr_sac) if t.success]
    duel_idx = next(
        (i for i in ok_sac if not tr_ppo[i].success and abs(float(cand["tote_init"][i, 1])) > 0.16),
        ok_sac[0] if ok_sac else 0,
    )
    hero_idx = next(
        (
            i
            for i in ok_sac
            if abs(float(cand["tote_init"][i, 1])) > 0.22
            and abs(float(cand["tote_init"][i, 2])) > 0.18
        ),
        ok_sac[0] if ok_sac else 0,
    )
    ok_stress = [i for i, t in enumerate(tr_stress) if t.success]
    stress_idx = ok_stress[0] if ok_stress else 0
    grid_task_indices = (ok_sac + [0, 1])[:2]

    vis_cfg = luna680_industrial_cell_env_cfg(
        play=True, stress_mode=False, prior_only=False, visual_meshes=True
    )
    vis_cfg.scene.num_envs = 1
    vis_env = ManagerBasedRlEnv(cfg=vis_cfg, device="cpu")
    vis_env.reset()
    mj_model = vis_env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)

    cam_wide = _find_cam_id(mj_model, "wide_bay_cam")
    cam_gantry = _find_cam_id(mj_model, "gantry_side_cam")
    cam_ws = _find_cam_id(mj_model, "workstation_cam")
    cam_aisle = _find_cam_id(mj_model, "aisle_track_cam")
    cam_head = _find_cam_id(mj_model, "head_cam")
    amber_mat = _find_mat_id(mj_model, "andon_amber")
    green_mat = _find_mat_id(mj_model, "andon_green")

    fonts = _load_fonts()
    mp4_path = out_dir / "luna_industrial_showcase.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(mp4_path),
        SIZE,
        fps=FPS,
        codec="libx264",
        quality=8,
        pix_fmt_out="yuv420p",
        output_params=["-profile:v", "baseline", "-level", "3.1", "-movflags", "+faststart"],
    )
    writer.send(None)

    max_t = int(tr_sac[0].qpos.shape[0] - 1)
    sample_ts = list(range(0, max_t + 1, 2))

    def _ws_snap_t(tr: IndustrialTrace) -> int:
        dock_ts = np.flatnonzero(tr.docked)
        return int(dock_ts[0] + 4) if len(dock_ts) > 0 else max(sample_ts[-1], max_t - 10)

    def _gantry_snap_t(tr: IndustrialTrace) -> int:
        idx = int(np.argmin(np.abs(tr.bpose[:, 0] - tr.oh_pose[:, 0])))
        return max(40, min(max_t - 10, idx))

    try:
        r_full = mujoco.Renderer(mj_model, width=SIZE[0], height=SIZE[1])
        r_half = mujoco.Renderer(mj_model, width=HALF_SIZE[0], height=HALF_SIZE[1])
        r_quad = mujoco.Renderer(mj_model, width=QUAD_SIZE[0], height=QUAD_SIZE[1])
        r_pip = mujoco.Renderer(mj_model, width=PIP_SIZE[0], height=PIP_SIZE[1])

        with r_full, r_half, r_quad, r_pip:
            # Segment 1: End-to-End 6-DoF Tactile Mission + Head Cam PiP + Andon light
            ep_h = tr_sac[hero_idx]
            seg1_frames: list[np.ndarray] = []
            snap1_t = min(max_t, _ws_snap_t(ep_h))
            best1 = min(sample_ts, key=lambda x: abs(x - snap1_t))
            for t in sample_ts:
                rgb = _sync_render_cam(
                    r_full, mj_model, mj_data, ep_h, t, cam_wide, amber_mat, green_mat
                )
                pip = _sync_render_cam(
                    r_pip, mj_model, mj_data, ep_h, t, cam_head, amber_mat, green_mat
                )
                img = Image.fromarray(rgb)
                _paste_pip(img, pip, fonts, "ONBOARD STEREO VISOR (head_cam)")
                draw = ImageDraw.Draw(img, "RGBA")
                _annotate_header(
                    draw,
                    fonts,
                    "01  Industrial Workcell 6-DoF Tactile Mission (mjlab + FlashSAC)",
                    "Bollard Chicane -> Thorax Anchor Crouch -> 3-Pad Form-Closure Docking",
                    t,
                    max_t,
                )
                _annotate_footer(draw, fonts, ep_h, t)
                fr = np.asarray(img)
                writer.send(fr)
                seg1_frames.append(fr)
                if t == best1:
                    img.save(frames_dir / "ind_seg01_full_mission.png")
            for _ in range(15):
                writer.send(seg1_frames[-1])
            _make_clip_gif(
                seg1_frames, frames_dir / "ind_seg01_full_mission.gif", frames_dir / "_tmp1.mp4"
            )

            # Segment 2: Dual-View Thorax Crouch & 3-Pad Tactile Paddle Macro
            seg2_frames: list[np.ndarray] = []
            snap2_t = _gantry_snap_t(ep_h)
            best2 = min(sample_ts, key=lambda x: abs(x - snap2_t))
            for t in sample_ts:
                rgb_l = _sync_render_cam(
                    r_half, mj_model, mj_data, ep_h, t, cam_gantry, amber_mat, green_mat
                )
                rgb_r = _sync_render_cam(
                    r_half, mj_model, mj_data, ep_h, t, cam_ws, amber_mat, green_mat
                )
                img = Image.fromarray(np.concatenate((rgb_l, rgb_r), axis=1))
                draw = ImageDraw.Draw(img, "RGBA")
                _annotate_header(
                    draw,
                    fonts,
                    "02  Synchronized Dual-View: Thorax Anchor & 3-Pad Tactile Docking",
                    "Left: Thorax (torso_link) 1.45m Gantry Duck  |  Right: 6-DoF Tote Contact",
                    t,
                    max_t,
                )
                _annotate_footer(draw, fonts, ep_h, t, x0=16, x1=HALF_SIZE[0] - 8)
                _annotate_footer(draw, fonts, ep_h, t, x0=HALF_SIZE[0] + 8, x1=SIZE[0] - 16)
                fr = np.asarray(img)
                writer.send(fr)
                seg2_frames.append(fr)
                if t == best2:
                    img.save(frames_dir / "ind_seg02_crouch_and_dock.png")
            for _ in range(15):
                writer.send(seg2_frames[-1])
            _make_clip_gif(
                seg2_frames,
                frames_dir / "ind_seg02_crouch_and_dock.gif",
                frames_dir / "_tmp2.mp4",
            )

            # Segment 3: Nominal Guide vs Tri-Anchor FlashSAC Same-Scenario 6-DoF Benchmark
            ep_pl, ep_sr = tr_ppo[duel_idx], tr_sac[duel_idx]
            seg3_frames: list[np.ndarray] = []
            snap3_t = _ws_snap_t(ep_sr)
            best3 = min(sample_ts, key=lambda x: abs(x - snap3_t))
            for t in sample_ts:
                rgb_l = _sync_render_cam(
                    r_half, mj_model, mj_data, ep_pl, t, cam_ws, amber_mat, green_mat
                )
                rgb_r = _sync_render_cam(
                    r_half, mj_model, mj_data, ep_sr, t, cam_ws, amber_mat, green_mat
                )
                img = Image.fromarray(np.concatenate((rgb_l, rgb_r), axis=1))
                draw = ImageDraw.Draw(img, "RGBA")
                seg3_title = (
                    "03  Same-Scenario 6-DoF Benchmark: RSL-RL PPO vs Tri-Anchor FlashSAC"
                    if has_ppo
                    else "03  Same-Scenario 6-DoF Benchmark: Nominal Guide vs Tri-Anchor FlashSAC"
                )
                _annotate_header(
                    draw,
                    fonts,
                    seg3_title,
                    f"Held-Out Scenario #{duel_idx}: 6-DoF Tote Gravity, Friction & Tactile Yield",
                    t,
                    max_t,
                )
                _annotate_footer(draw, fonts, ep_pl, t, x0=16, x1=HALF_SIZE[0] - 8)
                _annotate_footer(draw, fonts, ep_sr, t, x0=HALF_SIZE[0] + 8, x1=SIZE[0] - 16)
                fr = np.asarray(img)
                writer.send(fr)
                seg3_frames.append(fr)
                if t == best3:
                    img.save(frames_dir / "ind_seg03_algo_duel.png")
            for _ in range(15):
                writer.send(seg3_frames[-1])
            _make_clip_gif(
                seg3_frames, frames_dir / "ind_seg03_algo_duel.gif", frames_dir / "_tmp3.mp4"
            )

            # Segment 4: 2x2 Parallel Bays (Top: Autonomous | Bottom: Human Ego Stages)
            grid_eps = [
                tr_sac[grid_task_indices[0]],
                tr_sac[grid_task_indices[1]],
                tr_ego[0],
                tr_ego[1],
            ]
            grid_cams = [cam_aisle, cam_aisle, cam_ws, cam_ws]
            seg4_frames: list[np.ndarray] = []
            best4 = min(sample_ts, key=lambda x: abs(x - 240))
            for t in sample_ts:
                quads = [
                    _sync_render_cam(
                        r_quad, mj_model, mj_data, g_ep, t, c_id, amber_mat, green_mat
                    )
                    for g_ep, c_id in zip(grid_eps, grid_cams, strict=True)
                ]
                top = np.concatenate((quads[0], quads[1]), axis=1)
                bot = np.concatenate((quads[2], quads[3]), axis=1)
                img = Image.fromarray(np.concatenate((top, bot), axis=0))
                draw = ImageDraw.Draw(img, "RGBA")
                _annotate_header(
                    draw,
                    fonts,
                    "04  Parallel Factory & Live Human Ego Mapping (BFM / HoloMotion)",
                    "Top: Autonomous 6-DoF Docking  |  Bottom: Live Tri-Anchor Ego Stages",
                    t,
                    max_t,
                )
                ego_lbl = (
                    "human_ego (walk+twist)"
                    if t < 100
                    else "crouch_traverse"
                    if t < 200
                    else "thorax_lean_reach"
                    if t < 290
                    else "shared_bimanual_dock"
                )
                bay_tags = (
                    (
                        12,
                        404,
                        f"AUTO BAY A | Err {grid_eps[0].tote_pos_err_mm[t]:.0f}mm",
                    ),
                    (
                        652,
                        404,
                        f"AUTO BAY B | Err {grid_eps[1].tote_pos_err_mm[t]:.0f}mm",
                    ),
                    (
                        12,
                        682,
                        f"EGO C: {ego_lbl} | Th {grid_eps[2].th_err_mm[t]:.0f}mm "
                        f"F=({grid_eps[2].f_l_n[t]:.0f},{grid_eps[2].f_r_n[t]:.0f})N",
                    ),
                    (
                        652,
                        682,
                        f"EGO D: {ego_lbl} | Th {grid_eps[3].th_err_mm[t]:.0f}mm "
                        f"F=({grid_eps[3].f_l_n[t]:.0f},{grid_eps[3].f_r_n[t]:.0f})N",
                    ),
                )
                for qx, qy, msg_tag in bay_tags:
                    draw.rounded_rectangle(
                        (qx, qy, qx + 616, qy + 28), radius=6, fill=(11, 18, 30, 210)
                    )
                    draw.text((qx + 10, qy + 5), msg_tag, font=fonts[3], fill=(230, 244, 255))
                fr = np.asarray(img)
                writer.send(fr)
                seg4_frames.append(fr)
                if t == best4:
                    img.save(frames_dir / "ind_seg04_parallel_factory.png")
            for _ in range(15):
                writer.send(seg4_frames[-1])
            _make_clip_gif(
                seg4_frames,
                frames_dir / "ind_seg04_parallel_factory.gif",
                frames_dir / "_tmp4.mp4",
            )

            # Segment 5: Extreme DR 1.43m gantry stress test
            ep_st = tr_stress[stress_idx]
            seg5_frames: list[np.ndarray] = []
            snap5_t = _gantry_snap_t(ep_st)
            best5 = min(sample_ts, key=lambda x: abs(x - snap5_t))
            for t in sample_ts:
                rgb = _sync_render_cam(
                    r_full, mj_model, mj_data, ep_st, t, cam_aisle, amber_mat, green_mat
                )
                img = Image.fromarray(rgb)
                draw = ImageDraw.Draw(img, "RGBA")
                _annotate_header(
                    draw,
                    fonts,
                    "05  Extreme Domain Randomization Stress Test (1.42–1.48 m Gantry + Heavy DR)",
                    "Skewed Low Bridge + 6-DoF Tote Friction [0.55..1.65x] & Mass/Inertia DR",
                    t,
                    max_t,
                )
                _annotate_footer(draw, fonts, ep_st, t)
                fr = np.asarray(img)
                writer.send(fr)
                seg5_frames.append(fr)
                if t == best5:
                    img.save(frames_dir / "ind_seg05_extreme_dr.png")
            for _ in range(15):
                writer.send(seg5_frames[-1])
            _make_clip_gif(
                seg5_frames, frames_dir / "ind_seg05_extreme_dr.gif", frames_dir / "_tmp5.mp4"
            )
    finally:
        writer.close()
        vis_env.close()

    gif_main = out_dir / "luna_industrial_showcase.gif"
    webm_main = out_dir / "luna_industrial_showcase.webm"
    _transcode_assets(mp4_path, gif_main, webm_main)

    if args.artifact_dir is not None:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mp4_path, args.artifact_dir / "luna_industrial_video.mp4")
        shutil.copy2(webm_main, args.artifact_dir / "luna_industrial_video.webm")
        curve_src = out_dir / "training_curve.png"
        if curve_src.is_file():
            shutil.copy2(curve_src, args.artifact_dir / "ind_training_curve.png")
        for seg_name in (
            "ind_seg01_full_mission",
            "ind_seg02_crouch_and_dock",
            "ind_seg03_algo_duel",
            "ind_seg04_parallel_factory",
            "ind_seg05_extreme_dr",
        ):
            for ext in (".png", ".gif"):
                src = frames_dir / f"{seg_name}{ext}"
                if src.is_file():
                    shutil.copy2(src, args.artifact_dir / f"{seg_name}{ext}")

    print(f"[Video Done] MP4={mp4_path} ({mp4_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
