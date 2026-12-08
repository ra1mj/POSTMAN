"""Construct spatially split, geometry-checked Luna endpoint goals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .model import GROUP_SLICES, HOME, CollisionCheck, LunaModel, default_urdf

VOXEL_M = .035
WORKSPACE_FORMAT = "luna-680-endpoint-workspace-v1"


def voxel_ids(positions: np.ndarray) -> np.ndarray:
    return np.floor(positions / VOXEL_M).astype(np.int16)


def sample_poses(count: int, bounds: np.ndarray, rng: np.random.Generator):
    span = np.array([.14, .53, .41, .34, .31, .65,
                     .88, .39, .91, .62, .78, .57, .68,
                     .88, .39, .91, .62, .78, .57, .68,
                     .23, .16])
    size = rng.choice([.35, .62, 1.], (count, 1), p=[.19, .31, .50])
    delta = rng.uniform(-1., 1., (count, 22)) * span * size
    # Correlate the three flexion axes to increase attainable height without hip singularities.
    delta[:, 2] -= .8 * delta[:, 1]
    delta[:, 3] += .25 * delta[:, 1]
    task = rng.choice(3, count, p=[.56, .22, .22])
    delta[task != 0, :6] = 0.
    delta[task == 1, GROUP_SLICES["right_arm"]] = 0.
    delta[task == 2, GROUP_SLICES["left_arm"]] = 0.
    return np.clip(HOME + delta, bounds[:, 0] + .045, bounds[:, 1] - .045), task


def make_workspace(robot: LunaModel, count: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    q, kind = sample_poses(count, robot.bounds, rng)
    hands, rotations, _ = robot.kinematics(q)
    home_hands, _, _ = robot.kinematics(HOME[None])
    distance = np.linalg.norm(hands - home_hands, axis=-1).max(axis=-1)
    # Keep useful frontal/side reaches and leave room for the learned controller at the limits.
    in_region = ((hands[..., 0] > .07).all(axis=1) & (hands[..., 2] > .44).all(axis=1)
                 & (hands[..., 2] < 1.52).all(axis=1) & (distance < .48) & (distance > .02)
                 & (hands[:, 0, 1] > -.07) & (hands[:, 1, 1] < .07))
    positions = voxel_ids(hands).reshape(count, 6)
    guard = CollisionCheck(LunaModel(robot.urdf, meshes=True))
    rest = guard.penetrations(HOME)

    def clear(pose):
        return all(depth <= rest.get(pair, 0.) + .00015
                   for pair, depth in guard.penetrations(pose).items())

    occupied = set()
    selected = []
    for idx in np.flatnonzero(in_region):
        cell = tuple(positions[idx])
        if cell in occupied:
            continue
        if clear(q[idx]) and clear((HOME + q[idx]) * .5):
            occupied.add(cell)
            selected.append(idx)
    if len(selected) < 2_400:
        raise ValueError(f"workspace contains only {len(selected)} distinct feasible target pairs")
    selected = rng.permutation(selected)
    n = len(selected)
    holdout = min(1536, n // 7)
    split = np.zeros(n, dtype=np.int8)
    split[:holdout] = 1
    split[holdout:2 * holdout] = 2
    return {"format": WORKSPACE_FORMAT, "urdf_sha256": robot.fingerprint,
            "seed": np.int64(seed), "q": q[selected].astype(np.float32),
            "hands": hands[selected].astype(np.float32),
            "rotations": rotations[selected].astype(np.float32),
            "distance": distance[selected].astype(np.float32), "kind": kind[selected],
            "split": split, "home_hands": home_hands[0].astype(np.float32)}


def describe(data: dict) -> dict:
    hands = data["hands"]
    return {
        "target_pairs": len(hands), "voxel_mm": VOXEL_M * 1000,
        "splits": dict(zip(("train", "validation", "test"),
                           [int(np.count_nonzero(data["split"] == i)) for i in range(3)])),
        "left_voxels": len(np.unique(voxel_ids(hands[:, 0]), axis=0)),
        "right_voxels": len(np.unique(voxel_ids(hands[:, 1]), axis=0)),
        "bounds_m": {"min": hands.min(axis=0).round(3).tolist(),
                     "max": hands.max(axis=0).round(3).tolist()},
        "target_distance_p50_p95_m": np.quantile(data["distance"], [.5, .95]).tolist(),
    }


def load_workspace(path: Path, robot: LunaModel) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if (str(data["format"]) != WORKSPACE_FORMAT
            or str(data["urdf_sha256"]) != robot.fingerprint):
        raise ValueError("workspace does not match the Luna URDF")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--samples", type=int, default=64_000)
    parser.add_argument("--seed", type=int, default=68042)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = make_workspace(LunaModel(args.urdf), args.samples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **data)
    report = json.dumps(describe(data), indent=2)
    args.output.with_suffix(".json").write_text(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
