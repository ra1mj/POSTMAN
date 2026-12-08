"""Evaluate Luna endpoint precision on disjoint spatial target pairs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from .control import ORIGINAL_WBC, PRECISION_WBC, default_policy
from .model import LunaModel, default_urdf
from .precision_env import EPISODE, PrecisionEnv
from .precision_ppo import actor_from_file
from .precision_workspace import load_workspace, voxel_ids
from .supermimic import atomic_json

SETTLED_FRAMES = 20


@torch.inference_mode()
def track(env: PrecisionEnv, indices: torch.Tensor, actor, *, servo_shift=False) -> np.ndarray:
    x = env.reset(indices, train=False)
    if servo_shift:
        serial = torch.arange(env.count, device=env.device)[:, None]
        env.gain = .85 + .30 * (serial % 17) / 16.
        env.delay = serial % 2 == 0
    distances = []
    for age in range(EPISODE):
        action = actor(x) if actor is not None else env.zero_action
        x, _ = env.step(action)
        if age >= EPISODE - SETTLED_FRAMES:
            distances.append(env.current.position_error.norm(dim=-1))
    return 1000. * torch.stack(distances).cpu().numpy()


def summarize(distances: np.ndarray, xyz: np.ndarray) -> dict:
    per_wrist = distances.mean(axis=0)
    worst = distances.max(axis=0)
    pair = worst.max(axis=1)
    median, p90, p95 = np.quantile(per_wrist, [.5, .9, .95])
    achieved = per_wrist <= 10
    coverage = [len(np.unique(voxel_ids(xyz[achieved[:, k], k]), axis=0)) for k in range(2)]
    return {"pairs": len(per_wrist), "mean_mm": float(per_wrist.mean()), "median_mm": float(median),
            "p90_mm": float(p90), "p95_mm": float(p95), "pair_p90_mm": float(np.quantile(pair, .9)),
            "both_5mm_pct": float(100 * np.mean(pair <= 5.)),
            "both_10mm_pct": float(100 * np.mean(pair <= 10.)),
            "both_20mm_pct": float(100 * np.mean(pair <= 20.)),
            "tested_voxels": [len(np.unique(voxel_ids(xyz[:, i]), axis=0)) for i in range(2)],
            "achieved_10mm_voxels": coverage}


def stratified(distances, bank, indices):
    target_xyz = bank["hands"][indices]
    travel = bank["distance"][indices]
    result = summarize(distances, target_xyz)
    bins = {"near": travel < .18, "medium": (travel >= .18) & (travel < .32), "wide": travel >= .32}
    result["range"] = {label: summarize(distances[:, selected], target_xyz[selected])
                       for label, selected in bins.items() if np.any(selected)}
    result["new_wrist_voxels"] = []
    for side in range(2):
        train_points = bank["hands"][bank["split"] == 0, side]
        train_cells = set(map(tuple, voxel_ids(train_points)))
        target_cells = voxel_ids(target_xyz[:, side])
        new = np.array([tuple(cell) not in train_cells for cell in target_cells])
        mm = distances[:, new, side].mean(axis=0)
        new_metrics = {"novel_targets": int(new.sum()),
                       "novel_voxels": len(np.unique(target_cells[new], axis=0))}
        if len(mm):
            new_metrics.update(p90_mm=float(np.quantile(mm, .9)),
                               within_10mm_pct=float(100 * (mm <= 10.).mean()))
        result["new_wrist_voxels"].append(new_metrics)
    return result


def rollout_set(robot, bank, split, device, policies, *, servo_shift=False):
    indices = np.flatnonzero(bank["split"] == split)
    indices_gpu = torch.as_tensor(indices, device=device)
    envs = {}
    stats, errors = {}, {}
    for label, actor, profile in policies:
        if profile.name not in envs:
            envs[profile.name] = PrecisionEnv(robot, bank, len(indices), device, profile=profile)
        error = track(envs[profile.name], indices_gpu, actor, servo_shift=servo_shift)
        stats[label] = stratified(error, bank, indices)
        errors[label] = error
        print(json.dumps({"set": split, "policy": label, **stats[label]}), flush=True)
    return stats, errors, indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--original", type=Path, default=default_policy())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--partial", action="store_true", help="validate existing checkpoints only")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--stride", type=int, default=1000, help="validation checkpoint spacing")
    args = parser.parse_args()
    if args.stride <= 0:
        parser.error("validation checkpoint spacing must be positive")
    run = args.run
    bank_path = args.workspace or run / "workspace.npz"
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    robot = LunaModel(args.urdf)
    bank = load_workspace(bank_path, robot)
    original, old_profile = actor_from_file(args.original, robot, device)
    baseline = [("original_wbc", None, ORIGINAL_WBC), ("original_ppo", original, old_profile),
                ("precision_wbc", None, PRECISION_WBC)]
    if args.baseline_only:
        stats, _, _ = rollout_set(robot, bank, 1, device, baseline)
        atomic_json(run / "baseline_validation.json", stats)
        return
    status = json.loads((run / "status.json").read_text())
    if status["state"] != "complete" and not args.partial:
        parser.error("final selection needs a complete run")
    candidates = sorted(path for path in run.glob("actor_[0-9]*.npz")
                        if int(path.stem.rsplit("_", 1)[1]) % args.stride == 0)
    final = run / "actor.npz"
    if final.is_file() and not args.partial:
        candidates = [path for path in candidates if int(path.stem[-5:]) != status["iteration"]]
        candidates.append(final)
    if not candidates:
        raise ValueError("no eligible checkpoint yet")

    # Construct the contact-free physics once per WBC profile and reuse it for all actors.
    indices = np.flatnonzero(bank["split"] == 1)
    indices_gpu = torch.as_tensor(indices, device=device)
    env = PrecisionEnv(robot, bank, len(indices), device, profile=PRECISION_WBC)
    rows = []
    for path in candidates:
        actor, _ = actor_from_file(path, robot, device)
        with np.load(path, allow_pickle=False) as header:
            iteration = int(header["ppo_iterations"])
        errors = track(env, indices_gpu, actor)
        row = {"file": path.name, "iteration": iteration, **stratified(errors, bank, indices)}
        # Prioritize the same 1s sustained dual goal used on the independent test.
        miss_rate = 100 - row["both_10mm_pct"]
        row["score"] = row["pair_p90_mm"] + .5 * row["median_mm"] + .1 * miss_rate
        rows.append(row)
        print(json.dumps({"validation": path.name, **row}), flush=True)
    best = min(rows, key=lambda row: row["score"])
    result = {"selection_split": 1, "test_split": 2, "selected": best, "validation": rows}
    if args.partial:
        atomic_json(run / "validation_partial.json", result)
        return
    if all(row["iteration"] != status["target"] for row in rows):
        raise ValueError("final actor misses the completed PPO iteration budget")
    temporary = run / "best_actor.tmp"
    shutil.copyfile(run / best["file"], temporary)
    os.replace(temporary, run / "best_actor.npz")
    selected_actor, selected_profile = actor_from_file(run / "best_actor.npz", robot, device)
    final_actor, final_profile = actor_from_file(final, robot, device)
    specs = [*baseline, ("selected_ppo", selected_actor, selected_profile),
             ("final_ppo", final_actor, final_profile)]
    result["test"], raw, indices = rollout_set(robot, bank, 2, device, specs)
    comparison = [("original_ppo", original, old_profile),
                  ("selected_ppo", selected_actor, selected_profile)]
    stress, _, _ = rollout_set(robot, bank, 2, device, comparison, servo_shift=True)
    result["test_servo_shift"] = stress
    atomic_json(run / "evaluation.json", result)
    np.savez_compressed(run / "test_endpoints.npz", indices=indices, hands=bank["hands"][indices],
                        **{f"error_{name}_mm": array for name, array in raw.items()})
    print(json.dumps({"selected_iteration": best["iteration"], "test": result["test"]}), flush=True)


if __name__ == "__main__":
    main()
