"""Run bidirectional Human Ego message mapping & haptic feedback trace on Luna 680."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from mjlab.envs import ManagerBasedRlEnv

import postman.tasks  # noqa: F401
from postman.tasks.industrial_cell.ego_bridge import build_ego_feedback, parse_ego_message
from postman.tasks.industrial_cell.env_cfgs import luna680_industrial_cell_env_cfg
from postman.tasks.industrial_cell.flash_sac import FlashSACAgent
from postman.tasks.industrial_cell.mdp import sample_industrial_scenarios

DEFAULT_CKPT = Path(__file__).resolve().parents[1] / "outputs/luna_industrial_cell/flashsac_best.pt"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1] / "outputs/luna_industrial_cell/ego_feedback_trace.json"
)

DEFAULT_DEMO_MESSAGES: list[dict[str, Any]] = [
    {
        "label": "human_ego_walk_and_reach",
        "human_height_m": 1.75,
        "pelvis_vel": [0.12, 0.0, 0.12],
        "chest_pose": {"dz": -0.05, "pitch": 0.16, "yaw": 0.20},
        "left_wrist_in_chest": {"pos": [0.46, 0.16, -0.18], "yaw": 0.15},
        "right_wrist_in_chest": {"pos": [0.44, -0.16, -0.20], "yaw": -0.10},
        "task_active": False,
    },
    {
        "label": "gantry_crouch_guard",
        "preset": "crouch_traverse",
        "base": [0.06, 0.0, 0.0],
    },
    {
        "label": "sparse_thorax_lean_reach",
        "thorax": {"dz": -0.06, "pitch": 0.24, "yaw": 0.26},
        "left_ee": {"delta_thorax": [0.16, -0.04, 0.05], "yaw": 0.20},
        "right_ee": {"delta_thorax": [0.14, 0.04, 0.05], "yaw": 0.18},
        "task_active": False,
    },
    {
        "label": "shared_bimanual_compliant_dock",
        "preset": "bimanual_pocket_seat",
        "task_active": True,
    },
]


def run_ego_session(
    *,
    checkpoint: Path,
    messages: list[dict[str, Any] | str],
    steps_per_message: int = 50,
    device: str = "cuda:0",
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Execute a sequence of human ego messages and capture Tri-Anchor + force feedback."""
    cfg = luna680_industrial_cell_env_cfg(
        play=True, stress_mode=False, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device=device)

    sc = sample_industrial_scenarios(1, device=device, stress_mode=False, rng_seed=20261203)
    sc["oh_pose"][0, 0] = 2.38
    sc["init_base"][0] = torch.tensor([2.68, 0.0, 0.0], device=device)
    sc["tote_init"][0] = torch.tensor([3.46, 0.0, 0.05], device=device)
    sc["goal_pose"][0] = torch.tensor([3.70, 0.04, 0.0], device=device)
    env._scenario_override = sc

    init_cmd, init_mask, _ = parse_ego_message(messages[0], num_envs=1, device=device)
    env._ego_override = (init_cmd, init_mask)
    obs, _ = env.reset()
    agent = FlashSACAgent.load(checkpoint, num_envs=1, device=device)

    stages: list[dict[str, Any]] = []
    with torch.inference_mode():
        for msg_idx, msg in enumerate(messages):
            cmd, mask, parsed_summary = parse_ego_message(msg, num_envs=1, device=device)
            env._industrial_state["ego_cmd"].copy_(cmd)
            env._industrial_state["ego_mask"].copy_(mask)
            obs["actor"][:, 118:132] = cmd
            obs["actor"][:, 132:137] = mask

            stage_samples: list[dict[str, Any]] = []
            for s_i in range(steps_per_message):
                act = agent.act_inference(obs["actor"])
                next_obs, _, _, _, _ = env.step(act)
                if s_i in (steps_per_message // 2, steps_per_message - 1):
                    fb = build_ego_feedback(
                        env,
                        agent=agent,
                        actor_obs=obs["actor"],
                        next_actor_obs=next_obs["actor"],
                        action=act,
                    )
                    stage_samples.append(fb)
                obs = next_obs

            stages.append(
                {
                    "stage_index": msg_idx,
                    "input_message": msg,
                    "parsed_tri_anchor": parsed_summary,
                    "mid_feedback": stage_samples[0],
                    "end_feedback": stage_samples[-1],
                }
            )

    env.close()
    report = {
        "checkpoint": str(checkpoint),
        "steps_per_message": int(steps_per_message),
        "stages": stages,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--messages", type=str, default=None, help="JSON string or path to .json")
    parser.add_argument("--steps-per-msg", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.messages is None:
        msgs: list[dict[str, Any] | str] = DEFAULT_DEMO_MESSAGES
    else:
        cand = Path(args.messages)
        if cand.is_file():
            loaded = json.loads(cand.read_text())
        else:
            loaded = json.loads(args.messages)
        msgs = loaded if isinstance(loaded, list) else [loaded]

    report = run_ego_session(
        checkpoint=args.checkpoint,
        messages=msgs,
        steps_per_message=args.steps_per_msg,
        device=args.device,
        output_json=args.output,
    )
    print(f"[EgoSession] Executed {len(report['stages'])} stages -> {args.output}")
    for st in report["stages"]:
        p = st["parsed_tri_anchor"]
        fb = st["end_feedback"]
        err = fb["anchor_tracking_error"]
        tac = fb["tactile_contact_ego"]
        print(
            f"  [{st['stage_index']}] {p['label']} masks={p['active_anchors']} | "
            f"base_err={err['base_vel_err_mps']:.3f}m/s th_err={err['thorax_pos_err_mm']:.1f}mm "
            f"ee_err=({err['left_ee_err_mm']:.1f},{err['right_ee_err_mm']:.1f})mm | "
            f"F=({tac['left_force_norm_N']:.1f},{tac['right_force_norm_N']:.1f})N "
            f"haptic={tac['haptic_intensity']}"
        )


if __name__ == "__main__":
    main()
