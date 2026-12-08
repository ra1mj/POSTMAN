"""Contracts shared by GPU training and the NumPy DDS deployment."""

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.8.1")

from postman.luna.mimic_policy import MotionPlayback, SuperMimicPolicy
from postman.luna.model import (
    BASE_RATE,
    DT,
    HOME,
    JOINT_RATE,
    JOINTS,
    CollisionCheck,
    LunaModel,
    default_urdf,
)
from postman.luna.supermimic_motion import (
    FORMAT,
    FRAME_COUNT,
    MOTION_NAMES,
    PREDICTION_OFFSETS,
    append_motions,
    make_motions,
)


@pytest.fixture(scope="module")
def luna():
    path = default_urdf()
    if not path.is_file():
        pytest.skip("set POSTMAN_LUNA_URDF to the delivered model")
    return LunaModel(path)


def test_generated_and_imported_motion_contract(luna, tmp_path):
    motions = make_motions(luna.bounds, 8, 680)
    assert len(set(MOTION_NAMES)) == 24
    assert motions.frames.shape == (24 * 8, FRAME_COUNT, 25)
    q = motions.frames[..., :22]
    assert np.max(q - luna.bounds[:, 1]) <= 1e-6
    assert np.max(luna.bounds[:, 0] - q) <= 1e-6
    assert np.max(np.abs(np.diff(q, axis=1)) - JOINT_RATE * DT) <= 1e-6
    assert np.max(np.abs(motions.frames[..., 22:]) - BASE_RATE) <= 1e-6
    assert np.max(np.abs(motions.frames[motions.family == 21, :, 23])) > .09
    pose = MotionPlayback(motions.frames[0], motions.names[0], cursor=FRAME_COUNT - 2)
    np.testing.assert_array_equal(pose.reference(), np.repeat(pose.frames[-1:], 4, axis=0))

    extra = tmp_path / "reference.npz"
    np.savez(extra, frames=motions.frames[:1], joints=JOINTS, dt=DT)
    combined = append_motions(motions, extra, luna.bounds)
    assert combined.names[-1] == "imported_24:reference"
    assert len(combined.frames) == len(motions.frames) + 1
    invalid = motions.frames[:1].copy()
    invalid[0, 1, 10] += .8
    np.savez(extra, frames=invalid, joints=JOINTS, dt=DT)
    with pytest.raises(ValueError, match="position or speed"):
        append_motions(motions, extra, luna.bounds)


def test_reference_geometry_preserves_twist_and_checks_every_frame(luna):
    motions = make_motions(luna.bounds, 1, 10681)
    source = motions.frames[motions.names.index("left_reach")]
    playback = MotionPlayback(source, "left_reach")
    guard = CollisionCheck(LunaModel(luna.urdf, meshes=True))
    playback.fit_to_geometry(guard)
    assert 0.25 <= playback.joint_amplitude <= 1.
    rest = guard.penetrations(HOME)
    for q in playback.frames[:, :22]:
        assert all(depth <= rest.get(pair, 0.) + .000251
                   for pair, depth in guard.penetrations(q).items())
    np.testing.assert_array_equal(playback.frames[:, 22:], source[:, 22:])


def test_numpy_actor_carves_model_output_into_calibrated_dds_bounds(luna, tmp_path):
    weights = {}
    for stem, widths in (("encoder", (100, 96, 32)), ("decoder", (79, 128, 96, 25))):
        for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            weights[f"{stem}.{2*i}.weight"] = np.zeros((b, a), dtype=np.float32)
            weights[f"{stem}.{2*i}.bias"] = np.zeros(b, dtype=np.float32)
    weights["decoder.4.bias"].fill(4.)
    path = tmp_path / "actor.npz"
    np.savez(path, **weights, format=FORMAT, urdf_sha256=luna.fingerprint, iterations=30000,
             joints=JOINTS, dt=DT, home=HOME, offsets=PREDICTION_OFFSETS)
    actor = SuperMimicPolicy(path, luna)
    target = np.tile(np.r_[HOME, .21, 0., 0.], (4, 1))
    base, position = actor.targets(HOME, np.zeros(22), np.zeros(3), target,
                                   luna.bounds, np.array([.07, .07, .07]), JOINT_RATE)
    np.testing.assert_allclose(base, [.07, 0., 0.])
    assert np.isfinite(position).all()
    assert np.max(np.abs(position - HOME) - .16 * JOINT_RATE) < 1e-7
