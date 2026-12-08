"""NumPy deployment for a Luna SuperMimic actor, independent of the trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import BASE_RATE, DT, HOME, JOINT_RATE, JOINTS, CollisionCheck, LunaModel
from .supermimic_motion import FORMAT, JOINT_SCALE, PREDICTION_OFFSETS


class SuperMimicPolicy:
    def __init__(self, checkpoint: Path, model: LunaModel):
        with np.load(checkpoint, allow_pickle=False) as data:
            if (data["format"].item() != FORMAT or data["urdf_sha256"].item() != model.fingerprint
                    or tuple(data["joints"].tolist()) != JOINTS
                    or tuple(data["offsets"].tolist()) != PREDICTION_OFFSETS
                    or abs(float(data["dt"]) - DT) > 1e-7
                    or not np.allclose(data["home"], HOME)):
                raise ValueError("SuperMimic actor does not match the Luna motion contract")
            self.encoder = self._load(data, "encoder", (100, 96, 32))
            self.decoder = self._load(data, "decoder", (79, 128, 96, 25))
            self.iterations = int(data["iterations"])

    @staticmethod
    def _load(data, prefix, widths):
        layers = []
        for i, (inputs, outputs) in enumerate(zip(widths[:-1], widths[1:])):
            stem = f"{prefix}.{2 * i}"
            weight, bias = data[f"{stem}.weight"], data[f"{stem}.bias"]
            if (weight.shape != (outputs, inputs) or bias.shape != (outputs,)
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                raise ValueError(f"invalid SuperMimic layer {stem}")
            layers.append((weight.astype(np.float32), bias.astype(np.float32)))
        return layers

    @staticmethod
    def _predict(value, layers):
        for i, (weight, bias) in enumerate(layers):
            value = value @ weight.T + bias
            if i < len(layers) - 1:
                np.expm1(np.minimum(value, 0.), out=value, where=value < 0.)
        return np.tanh(value)

    def action(self, state, reference):
        state = np.asarray(state, dtype=np.float32)
        reference = np.asarray(reference, dtype=np.float32)
        lookahead = reference.reshape(*reference.shape[:-2], -1)
        latent = self._predict(lookahead, self.encoder)
        action = self._predict(np.concatenate((state, latent), axis=-1), self.decoder)
        if not np.isfinite(action).all():
            raise ValueError("invalid SuperMimic actor output")
        return action

    def targets(self, q, qd, velocity, physical_reference, bounds, base_cap, joint_rate):
        reference = np.asarray(physical_reference, dtype=np.float32).copy()
        reference[:, :22] = (reference[:, :22] - HOME) / JOINT_SCALE
        reference[:, 22:] /= BASE_RATE
        state = np.r_[(q - HOME) / JOINT_SCALE, qd / JOINT_RATE, velocity / BASE_RATE]
        action = self.action(state, reference)
        joint = physical_reference[0, :22] + (.13 * JOINT_SCALE) * action[:22]
        lead = .16 * joint_rate
        joint = np.clip(np.clip(joint, q - lead, q + lead), bounds[:, 0], bounds[:, 1])
        base = np.clip(physical_reference[0, 22:] * (1. + .22 * action[22:]), -base_cap, base_cap)
        return base, joint


@dataclass
class MotionPlayback:
    frames: np.ndarray
    name: str
    cursor: int = 0
    joint_amplitude: float = 1.0
    limited_frames: int = 0

    def fit_to_geometry(self, guard: CollisionCheck) -> None:
        """Reduce a prerecorded joint excursion if the Luna meshes predict overlap."""
        rest = guard.penetrations(HOME)

        def clear(angles):
            return all(depth <= rest.get(pair, 0.) + .00025
                       for pair, depth in guard.penetrations(angles).items())

        offsets = self.frames[:, :22] - HOME
        for fraction in (1.0, .8, .65, .5, .35, .25):
            joint = HOME + fraction * offsets
            if all(clear(q) for q in joint):
                self.frames = self.frames.copy()
                self.frames[:, :22] = joint
                self.joint_amplitude *= fraction
                return
        raise ValueError(f"could not fit reference {self.name} within the Luna geometry")

    @property
    def finished(self) -> bool:
        return self.cursor >= len(self.frames) - 1

    def reference(self) -> np.ndarray:
        indices = np.minimum(self.cursor + np.array(PREDICTION_OFFSETS), len(self.frames) - 1)
        return self.frames[indices]
