"""Select a Luna SuperMimic export using physics rollouts on separate motion seeds."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from .mimic_policy import SuperMimicPolicy
from .model import LunaModel, default_urdf
from .supermimic import Actor, atomic_json, evaluate, evaluate_rollout, summarize_errors
from .supermimic_motion import make_motions
from .supermimic_sim import WarpLuna


def load_actor(path: Path, robot: LunaModel, device):
    deployment = SuperMimicPolicy(path, robot)
    model = Actor()
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({key: torch.from_numpy(data[key]) for key in model.state_dict()})
    state = np.random.default_rng(680).normal(size=(12, 47)).astype(np.float32)
    goal = np.random.default_rng(681).normal(size=(12, 4, 25)).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(state), torch.from_numpy(goal)).numpy()
    np.testing.assert_allclose(deployment.action(state, goal), expected, atol=3e-6, rtol=1e-5)
    return model.to(device), deployment.iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--validation-seed", type=int, default=10681)
    parser.add_argument("--test-seed", type=int, default=11681)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--partial", action="store_true", help="measure existing milestones only")
    args = parser.parse_args()
    run = args.run
    status = json.loads((run / "status.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if not args.partial and status["state"] != "complete":
        parser.error("the final selection requires a completed training run")
    if len({config["seed"], args.validation_seed, args.test_seed}) != 3:
        parser.error("training, selection, and test seeds must differ")
    paths = sorted(run.glob("actor_[0-9]*.npz"))
    if not paths or paths[-1].stem != f"actor_{status['iteration']:05d}":
        paths.append(run / "actor.npz")
    device = torch.device(args.device)
    robot = LunaModel(args.urdf)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    library = make_motions(robot.bounds, 32, args.validation_seed)
    frames = torch.as_tensor(library.normalized(), device=device)
    physics = WarpLuna(robot, len(frames), device)
    q0, b0 = evaluate_rollout(physics, frames, None)
    baseline = summarize_errors(q0, b0)
    weights = {"joint_rmse_deg": .7, "base_linear_rmse_mps": .2, "base_yaw_rmse_radps": .1}
    rows = []
    for path in paths:
        actor, iteration = load_actor(path, robot, device)
        joints, base = evaluate_rollout(physics, frames, actor)
        metrics = summarize_errors(joints, base)
        score = sum(w * metrics[key] / baseline[key] for key, w in weights.items())
        row = {"iteration": iteration, "file": path.name, "score": score, **metrics,
               "improved_joint_families": sum(joints[library.family == k].mean()
                                              < q0[library.family == k].mean()
                                              for k in range(len(library.names)))}
        row["improved_joint_families"] = int(row["improved_joint_families"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    best = min(rows, key=lambda row: row["score"])
    out = {"validation_seed": args.validation_seed, "validation_motions": len(frames),
           "weights": weights, "reference_only": baseline, "candidates": rows, "selected": best}
    if args.partial:
        atomic_json(run / "checkpoint_validation_partial.json", out)
        return

    temporary = run / "best_actor.tmp"
    shutil.copyfile(run / best["file"], temporary)
    os.replace(temporary, run / "best_actor.npz")
    test_actor, _ = load_actor(run / "best_actor.npz", robot, device)
    final_actor, final_iteration = load_actor(run / "actor.npz", robot, device)
    if final_iteration != status["target"]:
        raise ValueError("the final actor does not match the completed training budget")
    out["test"] = {
        "selected": evaluate(robot, test_actor, device, args.test_seed),
        "final": evaluate(robot, final_actor, device, args.test_seed),
    }
    atomic_json(run / "checkpoint_selection.json", out)
    print(json.dumps({"selected": best, "final_iteration": final_iteration}), flush=True)


if __name__ == "__main__":
    main()
