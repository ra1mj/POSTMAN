"""Regression tests for Luna 680 zero self-collision, CAPS smoothness, and language control."""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", minversion="3.8.1")
torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from postman.luna.model import HOME, CollisionCheck, LunaModel, default_urdf  # noqa: E402
from postman.tasks.industrial_cell.flash_sac import (  # noqa: E402
    FlashSACAgent,
    FlashSACConfig,
)
from postman.tasks.industrial_cell.kinematics_torch import (  # noqa: E402
    BatchedLunaKinematics,
)
from postman.tasks.industrial_cell.language_control import (  # noqa: E402
    LanguageMotionPlanner,
    LunaController,
    MinimumJerkInterpolator,
    min_jerk_poly,
)
from postman.tasks.industrial_cell.self_collision import (  # noqa: E402
    BatchedLunaSelfCollision,
    check_exact_mujoco_self_collision,
)


def test_self_collision_capsule_envelope_and_jacobian() -> None:
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("Luna 680 URDF missing")

    kin = BatchedLunaKinematics(device="cpu", dtype=torch.float32)
    sc = BatchedLunaSelfCollision(kin)

    # HOME and deep crouch (alpha=0.64) must stay strictly collision-free
    q_home = torch.tensor(HOME[None], dtype=torch.float32)
    min_h_home = sc.min_clearance(q_home)[0].item()
    assert min_h_home > 0.008

    q_crouch = HOME.copy()
    q_crouch[1] += 0.64
    q_crouch[2] -= 1.28
    q_crouch[3] += 0.64
    q_crouch[-1] = -0.34
    q_crouch = np.clip(q_crouch, sc.safe_low.numpy(), sc.safe_high.numpy())
    assert sc.min_clearance(torch.tensor(q_crouch[None], dtype=torch.float32))[0].item() > 0.0

    # Analytical Jacobian must match finite differences tightly
    fk = kin.forward(q_home, include_bodies=True)
    cl, c1, c2, n = sc.evaluate_from_fk(fk)
    _, jac_k, idx_k = sc._top_k_jacobians(fk, cl, c1, c2, n, k=6)
    eps = 1e-4
    num_jac = torch.zeros_like(jac_k)
    for j in range(22):
        qp = q_home.clone()
        qp[0, j] += eps
        qm = q_home.clone()
        qm[0, j] -= eps
        num_jac[0, :, j] = (sc.clearances(qp)[0, idx_k[0]] - sc.clearances(qm)[0, idx_k[0]]) / (
            2.0 * eps
        )
    assert float((jac_k - num_jac).abs().max().item()) < 2e-3

    # Verify outer-envelope guarantee against exact MuJoCo STL convex hulls across 400 poses
    rng = np.random.default_rng(2026)
    lo, hi = sc.safe_low.numpy(), sc.safe_high.numpy()
    qs = np.vstack(
        [
            rng.uniform(lo, hi, size=(200, 22)),
            np.clip(HOME + rng.normal(0.0, 0.45, size=(200, 22)), lo, hi),
        ]
    ).astype(np.float32)
    min_h = sc.min_clearance(torch.tensor(qs))[0].numpy()
    safe_qs = qs[min_h >= 0.0]
    assert len(safe_qs) > 50
    exact = check_exact_mujoco_self_collision(safe_qs)
    assert exact["colliding_poses"] == 0, f"Unexpected exact hull penetration: {exact}"


def test_self_collision_hard_shield_and_cpu_projection() -> None:
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("Luna 680 URDF missing")

    kin = BatchedLunaKinematics(device="cpu", dtype=torch.float32)
    sc = BatchedLunaSelfCollision(kin)

    # Start at HOME and command extreme self-colliding joint targets
    rng = np.random.default_rng(99)
    q_cur = torch.tensor(np.repeat(HOME[None], 16, axis=0), dtype=torch.float32)
    q_bad = torch.tensor(
        rng.uniform(kin.bounds[:, 0].numpy(), kin.bounds[:, 1].numpy(), size=(16, 22)),
        dtype=torch.float32,
    )
    q_safe, info = sc.enforce_safe_target(q_cur, q_bad)
    assert bool((info["min_path_clearance"] >= sc.hard_dist - 1e-4).all().item())
    exact = check_exact_mujoco_self_collision(q_safe.numpy())
    assert exact["colliding_poses"] == 0

    # Verify CPU/DDS CollisionCheck.project_safe_target never raises and yields 0 penetration
    lm = LunaModel(urdf, meshes=True)
    cc = CollisionCheck(lm)
    q_proj, _ = cc.project_safe_target(HOME, q_bad[0].numpy())
    cc.check(HOME, q_proj)  # must not raise


def test_flash_sac_caps_l2c2_smoothness_regularization() -> None:
    cfg = FlashSACConfig(
        actor_obs_dim=32,
        critic_obs_dim=40,
        action_dim=14,
        actor_hidden_dim=64,
        critic_hidden_dim=64,
        buffer_max_length=256,
        buffer_min_length=32,
        sample_batch_size=16,
        n_step=3,
        amp_dtype="float32",
        caps_temporal_weight=0.35,
        caps_spatial_weight=0.20,
        caps_spatial_std=0.025,
        caps_continuous_obs_dim=24,
    )
    agent = FlashSACAgent(cfg, num_envs=4, device="cpu")
    done = torch.zeros(4, dtype=torch.bool)
    for _ in range(12):
        obs_a = torch.randn(4, 32)
        obs_c = torch.randn(4, 40)
        act = agent.act_training(obs_a, done)
        agent.store_transition(
            actor_obs=obs_a,
            critic_obs=obs_c,
            action=act,
            reward=torch.rand(4),
            terminated=torch.zeros(4),
            truncated=torch.zeros(4),
            next_actor_obs=obs_a + 0.02 * torch.randn(4, 32),
            next_critic_obs=obs_c + 0.02 * torch.randn(4, 40),
        )
    assert agent.can_update()
    info = agent.update()
    assert "caps_temp_loss" in info and np.isfinite(info["caps_temp_loss"])
    assert "caps_spat_loss" in info and np.isfinite(info["caps_spat_loss"])


def test_minimum_jerk_and_bilingual_language_planner() -> None:
    assert abs(min_jerk_poly(0.0) - 0.0) < 1e-9
    assert abs(min_jerk_poly(0.5) - 0.5) < 1e-9
    assert abs(min_jerk_poly(1.0) - 1.0) < 1e-9
    # C2 boundary slopes vanish at tau=0 and tau=1
    assert abs(min_jerk_poly(1e-3) - min_jerk_poly(0.0)) < 1e-7
    assert abs(min_jerk_poly(1.0) - min_jerk_poly(1.0 - 1e-3)) < 1e-7

    planner = LanguageMotionPlanner(use_slm=False)

    p_zh = planner.compile("先缓慢蹲下20厘米并向前走0.4米，然后站直并挥挥右手，最后回到初始姿态")
    assert len(p_zh.segments) == 3
    assert p_zh.segments[0].payload["thorax"]["dz"] == pytest.approx(-0.20, abs=1e-3)
    assert p_zh.segments[0].payload["base"][0] > 0.05
    assert p_zh.segments[1].label == "wave_greeting"
    assert p_zh.segments[1].oscillation is not None
    assert p_zh.segments[2].label == "return_home"

    p_en = planner.compile(
        "crouch 18cm and move forward 0.5m, then raise both hands 15cm, then stop"
    )
    assert len(p_en.segments) == 3
    assert p_en.segments[0].payload["thorax"]["dz"] == pytest.approx(-0.18, abs=1e-3)
    assert p_en.segments[1].payload["left_ee"]["delta_thorax"][2] == pytest.approx(0.15, abs=1e-3)
    assert p_en.segments[2].label == "smooth_stop"

    p_json = planner.compile('{"preset": "thorax_lean_reach", "duration_s": 2.0}')
    assert p_json.planner_backend == "json_api"
    assert len(p_json.segments) == 1

    # Verify MinimumJerkInterpolator produces bounded smooth frames
    interp = MinimumJerkInterpolator(dt=0.05, device="cpu")
    frames = interp.sample_segment(p_zh.segments[0])
    assert len(frames) >= 20
    diffs = [float((frames[i + 1][0] - frames[i][0]).abs().max()) for i in range(len(frames) - 1)]
    assert max(diffs) < 0.12


def test_luna_controller_end_to_end_language_and_zero_self_collision() -> None:
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("Luna 680 URDF missing")

    # Run on CPU with zero-residual or checkpoint if available, including adversarial cross-arms!
    ctrl = LunaController(checkpoint="/nonexistent.pt", device="cpu", visual_meshes=False)
    try:
        res = ctrl.execute_language("先蹲下15厘米，然后双手交叉抱胸，最后回零位")
        assert res["total_steps"] > 60
        ex = res["self_collision"]["exact_mujoco"]
        assert ex["colliding_poses"] == 0, f"Self-collision occurred: {ex}"
        assert res["smoothness"]["joint_jerk_rms_rad_s3"] < 25.0

        res_api = ctrl.set_anchors(
            thorax={"dz": -0.08, "yaw": 0.20},
            left_ee={"delta_thorax": [0.10, 0.04, 0.08], "yaw": 0.10},
            duration_s=1.0,
        )
        assert res_api["self_collision"]["exact_mujoco"]["colliding_poses"] == 0
        state = ctrl.get_state()
        assert "safety_clearance" in state and "trajectory_smoothness" in state
        assert state["safety_clearance"]["min_self_clearance_mm"] > 0.0
    finally:
        ctrl.close()


def test_luna_lang_slm_tokenizer_model_and_checkpoint() -> None:
    from postman.tasks.industrial_cell.lang_slm import (
        DEFAULT_SLM_CHECKPOINT,
        BilingualMotionTokenizer,
        LunaLangMotionTransformer,
        LunaLangSLMConfig,
        compute_slm_loss,
    )
    from postman.tasks.industrial_cell.lang_slm_dataset import generate_slm_samples

    samples = generate_slm_samples(24, seed=42)
    tok = BilingualMotionTokenizer.build_from_texts([s.text for s in samples])
    # Zero-OOV check on unseen emoji / rare characters
    ids = tok.encode("假装擦桌子 18cm 🚀")
    assert ids[0] == tok.BOS_ID and ids[-1] == tok.EOS_ID and len(ids) > 5

    cfg = LunaLangSLMConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=128,
        max_keyframes=8,
    )
    model = LunaLangMotionTransformer(cfg)
    tokens, pad_mask = tok.encode_batch([samples[0].text, samples[1].text])
    cmd = torch.zeros(2, 8, 14)
    dur = torch.ones(2, 8)
    blend = torch.full((2, 8), 0.6)
    length = torch.tensor([2, 3], dtype=torch.long)
    tags = torch.zeros(2, cfg.num_skill_tags)
    pred = model(tokens, pad_mask, cmd, dur, blend, input_noise_std=0.02)
    loss, metrics = compute_slm_loss(pred, cmd, dur, blend, length, tags)
    assert torch.isfinite(loss) and metrics["loss"] > 0.0

    # Verify trained checkpoint if present
    if DEFAULT_SLM_CHECKPOINT.is_file():
        planner = LanguageMotionPlanner(slm_checkpoint=DEFAULT_SLM_CHECKPOINT, slm_device="cpu")
        assert planner.has_slm
        prog = planner.compile("假装面前有张脏桌子，用两只手擦干净", backend="slm")
        assert prog.planner_backend == "luna_slm"
        assert len(prog.segments) >= 2
        interp = MinimumJerkInterpolator(dt=0.05, device="cpu")
        frames = interp.sample_segment(prog.segments[0])
        assert len(frames) >= 4
        assert frames[0][0].shape == (1, 14)
