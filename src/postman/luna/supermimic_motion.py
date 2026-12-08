"""Robot-native reference motions for the Luna SuperMimic controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import BASE_RATE, DT, HOME, JOINT_RATE, JOINTS

FRAME_COUNT = 160
PREDICTION_OFFSETS = (1, 2, 4, 8)
JOINT_SCALE = 0.5
FORMAT = "postman-luna-supermimic-v1"
MOTION_NAMES = (
    "hold", "bimanual_reach", "bimanual_lift", "bimanual_open", "bimanual_sweep",
    "left_reach", "right_reach", "left_wave", "right_wave", "alternating_reach",
    "cross_arm_coordination", "wrist_turns", "head_nod", "head_scan", "waist_bend",
    "waist_twist", "waist_shift", "base_forward", "base_lateral", "base_yaw",
    "base_arc", "base_slalom", "reach_while_moving", "lift_while_turning",
)


@dataclass(frozen=True)
class Motions:
    frames: np.ndarray
    family: np.ndarray
    names: tuple[str, ...]

    def normalized(self) -> np.ndarray:
        result = self.frames.copy()
        result[..., :22] = (result[..., :22] - HOME) / JOINT_SCALE
        result[..., 22:] /= BASE_RATE
        return result


def _patterns() -> np.ndarray:
    """Per-motion gain on the three smooth temporal components, in rad and m/s."""
    result = np.zeros((len(MOTION_NAMES), 3, 25), dtype=np.float32)
    arm = np.array([0.27, -0.17, 0.15, -0.33, 0.18, -0.12, 0.19])
    reflect = np.array([-1., 1., -1., 1., -1., 1., -1.])
    groups = {"l": slice(6, 13), "r": slice(13, 20)}

    def assign(name, slot, indices, values):
        result[MOTION_NAMES.index(name), slot, indices] = values

    for name, amplitude, waist in (
        ("bimanual_reach", [1, 1, 1, 1, .1, 1, .1], [.0, .22, -.26, .05, 0, 0]),
        ("bimanual_lift", [1, -1, 1, -1.5, .1, 1, .2], [0, -.22, .28, -.07, 0, 0]),
        ("bimanual_open", [-1.5, -1, 1.3, .8, 1, .1, 1], [0, .05, -.09, .02, 0, 0]),
        ("bimanual_sweep", [1.2, .6, 1.4, .2, .5, .1, 1], [.06, 0, 0, 0, .12, .21]),
    ):
        assign(name, 0, groups["l"], arm * amplitude)
        assign(name, 0, groups["r"], arm * amplitude * reflect)
        assign(name, 0, slice(0, 6), waist)
    for side, sign, mirror in (("l", 1, 1.), ("r", -1, reflect)):
        name = "left" if side == "l" else "right"
        assign(f"{name}_reach", 0, groups[side], arm * mirror * 1.25)
        assign(f"{name}_reach", 0, [4, 5], [.08 * sign, .16 * sign])
        assign(f"{name}_wave", 0, groups[side], arm * mirror * [.6, -.5, 1., -1.25, .4, 1, 0])
        assign(f"{name}_wave", 1, groups[side], arm * mirror * [.2, .1, .4, 0, 1.2, 1.2, 1.2])
        assign(f"{name}_wave", 0, 20, .29 * sign)
    assign("alternating_reach", 2, groups["l"], arm * .85)
    assign("alternating_reach", 2, groups["r"], -arm * reflect * .85)
    assign("alternating_reach", 2, 5, .21)
    assign("cross_arm_coordination", 0, groups["l"], arm * [1, 1, -.6, -.5, .5, 1, 1])
    assign("cross_arm_coordination", 1, groups["r"], arm * reflect * [.8, -.3, .7, .6, .5, 1, 1])
    assign("wrist_turns", 1, [10, 11, 12, 17, 18, 19], [.23, .21, .29, -.23, .21, -.29])
    assign("head_nod", 1, 21, .22)
    assign("head_scan", 2, 20, .50)
    assign("waist_bend", 0, [1, 2, 3], [.37, -.51, .12])
    assign("waist_twist", 2, [0, 4, 5], [.065, -.105, .30])
    assign("waist_shift", 2, [0, 1, 2, 4], [.08, .16, -.18, -.22])
    assign("base_forward", 1, 22, .20)
    assign("base_lateral", 1, 23, .16)
    assign("base_yaw", 1, 24, .32)
    assign("base_arc", 0, [22, 23, 24], [.105, .13, -.265])
    assign("base_slalom", 0, 22, .15)
    assign("base_slalom", 1, [23, 24], [.14, -.265])
    for name, base, lift in (
        ("reach_while_moving", [.14, -.09, .08], 1.),
        ("lift_while_turning", [.07, .11, -.25], -1.),
    ):
        assign(name, 0, groups["l"], arm * [1, -lift, 1, lift, .5, 1, .5])
        assign(name, 0, groups["r"], arm * reflect * [1, -lift, 1, lift, .5, 1, .5])
        assign(name, 0, [1, 2, 5, 20], [.18 * lift, -.24 * lift, .13, .27])
        assign(name, 0, slice(22, 25), base)
    return result


def make_motions(bounds: np.ndarray, variants: int, seed: int) -> Motions:
    if variants < 1:
        raise ValueError("motions need at least one variation per family")
    rng = np.random.default_rng(seed)
    modes = _patterns()
    t = np.linspace(0., 1., FRAME_COUNT)[None, :]
    family = np.repeat(np.arange(len(MOTION_NAMES), dtype=np.int32), variants)
    clips = np.empty((len(family), FRAME_COUNT, 25), dtype=np.float32)
    for i, basis in enumerate(modes):
        phase = rng.uniform(-.45, .45, (variants, 1))
        envelope = np.sin(np.pi * t) ** 2
        signals = np.stack((np.broadcast_to(envelope, (variants, FRAME_COUNT)),
                            envelope * np.sin(4 * np.pi * t + phase),
                            envelope * np.sin(2 * np.pi * t + phase)), axis=-1)
        coeff = basis * rng.uniform(.6, 1.20, (variants, 3, 25))
        coeff[:, :, 22:] *= rng.choice([-1., 1.], (variants, 1, 1))
        result = signals @ coeff
        # Equilibria vary independently of motion amplitude and phase.
        q0 = np.clip(HOME + rng.normal(0., .035, (variants, 22)), *bounds.T)
        speeds = np.max(np.abs(np.diff(result[..., :22], axis=1)), axis=1) / DT
        result[..., :22] /= np.maximum(1., speeds / (.82 * JOINT_RATE))[:, None, :]
        result[..., :22] = np.clip(result[..., :22] + q0[:, None, :], *bounds.T)
        result[..., 22:] = np.clip(result[..., 22:], -BASE_RATE, BASE_RATE)
        clips[i * variants:(i + 1) * variants] = result
    return Motions(clips, family, MOTION_NAMES)


def load_motions(path: Path, bounds: np.ndarray) -> np.ndarray:
    """Load retargeted 20 Hz clips with canonical joints and body-frame base twist."""
    with np.load(path, allow_pickle=False) as data:
        frames = np.asarray(data["frames"], dtype=np.float32)
        if tuple(data["joints"].tolist()) != JOINTS or abs(float(data["dt"]) - DT) > 1e-7:
            raise ValueError("motion asset joint order or timestep does not match Luna")
    if (frames.ndim != 3 or frames.shape[1:] != (FRAME_COUNT, 25) or len(frames) == 0
            or not np.isfinite(frames).all()):
        raise ValueError(f"expected nonempty motion frames [N,{FRAME_COUNT},25]")
    if (np.any(frames[..., :22] < bounds[:, 0]) or np.any(frames[..., :22] > bounds[:, 1])
            or np.any(np.abs(frames[..., 22:]) > BASE_RATE + 1e-7)
            or np.any(np.abs(np.diff(frames[..., :22], axis=1)) > DT * JOINT_RATE + 1e-6)):
        raise ValueError("motion asset exceeds Luna position or speed limits")
    return frames


def append_motions(generated: Motions, path: Path, bounds: np.ndarray) -> Motions:
    frames = load_motions(path, bounds)
    family_id = len(generated.names)
    return Motions(np.concatenate((generated.frames, frames)),
                   np.r_[generated.family, np.full(len(frames), family_id)],
                   (*generated.names, f"imported_{family_id}:{path.stem}"))
