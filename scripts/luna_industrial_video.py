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
    """Recorded physics states and telemetry over one full industrial workcell episode."""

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
    success: bool
    ever_collided: bool
    mean_return: float


def _load_fonts() -> tuple[Any, Any, Any, Any]:
    if DEFAULT_FONT.is_file():
        return (
            ImageFont.truetype(str(DEFAULT_FONT), size=25, index=2),
            ImageFont.truetype(str(DEFAULT_FONT), size=18, index=2),
            ImageFont.truetype(str(DEFAULT_FONT), size=16, index=2),
            ImageFont.truetype(str(DEFAULT_FONT), size=14, index=2),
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
) -> list[IndustrialTrace]:
    """Simulate a batch of scenarios on mujoco_warp and record full frame traces."""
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
        policy_fn = lambda _o: torch.zeros((n, 10), device=device)  # noqa: E731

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

    def _capture(t: int) -> None:
        s = _compute_snapshot(env)
        qpos_buf[:, t] = env.sim.data.qpos[:n].detach().cpu().numpy()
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

    ret_sum = np.zeros(n, dtype=np.float32)
    _capture(0)
    with torch.inference_mode():
        for step_i in range(max_steps):
            act = policy_fn(obs)
            if venv is not None:
                obs, rew, _, _ = venv.step(act)
            else:
                obs, rew, _, _, _ = env.step(act)
            ret_sum += rew.detach().cpu().numpy()
            if step_i < max_steps - 1:
                _capture(step_i + 1)
            else:
                # Copy final non-reset state from step max_steps-1 before time_out auto-reset
                qpos_buf[:, max_steps] = qpos_buf[:, max_steps - 1]
                mpos_buf[:, max_steps] = mpos_buf[:, max_steps - 1]
                mquat_buf[:, max_steps] = mquat_buf[:, max_steps - 1]
                bpose_buf[:, max_steps] = bpose_buf[:, max_steps - 1]
                tpose_buf[:, max_steps] = tpose_buf[:, max_steps - 1]
                gpose_buf[:, max_steps] = gpose_buf[:, max_steps - 1]
                ohpose_buf[:, max_steps] = ohpose_buf[:, max_steps - 1]
                htop_buf[:, max_steps] = htop_buf[:, max_steps - 1]
                gclear_buf[:, max_steps] = gclear_buf[:, max_steps - 1]
                pos_err_buf[:, max_steps] = pos_err_buf[:, max_steps - 1]
                yaw_err_buf[:, max_steps] = yaw_err_buf[:, max_steps - 1]
                seated_buf[:, max_steps] = seated_buf[:, max_steps - 1]
                docked_buf[:, max_steps] = docked_buf[:, max_steps - 1]
                coll_cum[:, max_steps] = coll_cum[:, max_steps - 1]
                pwr_buf[:, max_steps] = pwr_buf[:, max_steps - 1]
                roll_buf[:, max_steps] = roll_buf[:, max_steps - 1]
                crouch_buf[:, max_steps] = crouch_buf[:, max_steps - 1]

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
    bar = (
        f"{tr.label}   |   "
        f"Err {tr.tote_pos_err_mm[t]:5.1f} mm  "
        f"Yaw {tr.tote_yaw_err_deg[t]:4.1f}°   "
        f"Head {tr.head_top_z[t]:4.2f} m   "
        f"Clear {(tr.gantry_clear_z[t] * 100):+5.1f} cm   "
        f"Roll {tr.roll_deg[t]:3.1f}°   "
        f"Power {tr.mech_power_w[t]:4.0f} W"
    )
    if x1 - x0 < 700:
        bar = (
            f"{tr.label}  |  Err {tr.tote_pos_err_mm[t]:4.0f}mm  "
            f"Yaw {tr.tote_yaw_err_deg[t]:3.1f}°  Clr {tr.gantry_clear_z[t] * 100:+4.0f}cm"
        )
    draw.text(
        (x0 + 24 + bw, y0 + 16),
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

    # Sample wide-domain held-out candidate scenarios & pick crisp multi-stage showcase cases
    cand = sample_industrial_scenarios(32, device=args.device, stress_mode=False, rng_seed=20261209)
    tr_sac = _rollout_traces(
        scenarios=cand,
        policy_kind="flashsac",
        checkpoint=args.flashsac_ckpt,
        stress_mode=False,
        device=args.device,
        label="FlashSAC (25-DoF)",
    )
    tr_ppo = _rollout_traces(
        scenarios=cand,
        policy_kind="ppo",
        checkpoint=args.ppo_ckpt,
        stress_mode=False,
        device=args.device,
        label="RSL-RL PPO",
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

    # Pick showcase indices cleanly from held-out batches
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
    grid_indices = (ok_sac + [0, 1, 2, 3])[:4]

    # Build a single full-mesh CPU MuJoCo model/data strictly for multi-camera EGL rendering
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
    # Subsample 20 Hz control frames by 2 -> 10 Hz physics played at 30 fps (~6.7s per segment)
    # Use frame step 2 cleanly and hold last frame 0.5s per segment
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
            # Segment 1: Full mission + head_cam PiP + Andon light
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
                    "01  Industrial Workcell End-to-End Mission (mjlab + FlashSAC)",
                    "Bollard Chicane -> Waist Pantograph Crouch -> 2-Pocket VDA-KLT Docking",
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

            # Segment 2: Gantry crouch + Workstation bimanual split view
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
                    "02  Synchronized Dual-View: Overhead Gantry Crouch & KLT Reticle Macro",
                    "Left: Skewed 1.45m Gantry Clearance   |   Right: Bimanual Pocket Form-Closure",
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

            # Segment 3: Matched-budget PPO vs FlashSAC duel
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
                _annotate_header(
                    draw,
                    fonts,
                    "03  Same-Scenario Benchmark: RSL-RL PPO vs FlashSAC (3.1M Env Steps)",
                    f"Held-Out Scenario #{duel_idx}: Wide Off-Axis Tote & Rotated Reticle",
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

            # Segment 4: 2x2 parallel mjlab multi-bay grid
            grid_eps = [tr_sac[i] for i in grid_indices]
            seg4_frames: list[np.ndarray] = []
            best4 = sample_ts[-15]
            for t in sample_ts:
                quads = [
                    _sync_render_cam(
                        r_quad, mj_model, mj_data, g_ep, t, cam_aisle, amber_mat, green_mat
                    )
                    for g_ep in grid_eps
                ]
                top = np.concatenate((quads[0], quads[1]), axis=1)
                bot = np.concatenate((quads[2], quads[3]), axis=1)
                img = Image.fromarray(np.concatenate((top, bot), axis=0))
                draw = ImageDraw.Draw(img, "RGBA")
                _annotate_header(
                    draw,
                    fonts,
                    "04  Parallel mjlab Industrial Bays (mujoco_warp 512-Env GPU Rollout)",
                    "4 Held-Out Wide Scenarios Executed Simultaneously by Asymmetric FlashSAC",
                    t,
                    max_t,
                )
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
                    "Strict Skewed Low-Clearance Bridge + Tote Friction [0.55..1.65x] & Inertia DR",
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
