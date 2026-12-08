"""Unit tests for Luna 680 TD-MPC + MPPI whole-body navigation and pushing."""

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.8.1")
torch = pytest.importorskip("torch")

from postman.luna.mbrl_env import (  # noqa: E402
    ACTION_DIM,
    EPISODE,
    MBRL_JOINT_RATE,
    OBS_DIM,
    CpuLunaMbrlEnv,
    compute_reward_and_metrics,
    make_scenarios,
    reactive_wbc_action,
)
from postman.luna.model import BASE_RATE, LunaModel, default_urdf  # noqa: E402
from postman.luna.tdmpc import (  # noqa: E402
    MppiPlanner,
    PhysicsResidualWorldModel,
    PolicyPrior,
    TwinQCritic,
    export_tdmpc,
    interpolate_knots_torch,
)
from postman.luna.tdmpc_policy import TdMpcPolicy  # noqa: E402


@pytest.fixture(scope="module")
def luna():
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("set POSTMAN_LUNA_URDF to the delivered Luna V3 680 model")
    return LunaModel(urdf)


def test_scenarios_start_collision_free_and_cpu_push_moves_box(luna):
    scenarios = make_scenarios(seed=680, train_count=32, val_count=16, test_count=16)
    nav_idx = int(np.flatnonzero((scenarios["split"] == 2) & (scenarios["is_push"] == 0))[0])
    push_idx = int(np.flatnonzero((scenarios["split"] == 2) & (scenarios["is_push"] == 1))[0])
    env = CpuLunaMbrlEnv(luna, scenarios, count=2)
    obs = env.reset(torch.tensor([nav_idx, push_idx], dtype=torch.long))
    assert obs.shape == (2, OBS_DIM)
    m0 = compute_reward_and_metrics(env.prev_dist, obs, env.prev_action, env.prev_action,
                                    env.home_hands)
    assert not bool(m0["collided"].any())

    init_box_world = env.datas[1].qpos[env.box_q_idx].copy()
    for _ in range(35):
        act = reactive_wbc_action(obs, env.home_hands)
        assert act.shape == (2, ACTION_DIM)
        obs, reward, done, info = env.step(act)
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        assert not bool(done.any())
        q = env.datas[1].qpos[env.joint_q_idx]
        assert np.all(q >= luna.bounds[:, 0] - 1e-6)
        assert np.all(q <= luna.bounds[:, 1] + 1e-6)
    moved_box_world = env.datas[1].qpos[env.box_q_idx]
    assert np.linalg.norm(moved_box_world[:2] - init_box_world[:2]) > 0.08


def test_world_model_invariances_and_se2_advection(luna):
    world = PhysicsResidualWorldModel(luna)
    obs = torch.zeros((6, OBS_DIM), dtype=torch.float32)
    obs[:, 44] = 1.0  # forward base twist
    obs[:, 53] = 1.0  # goal ahead
    obs[:, 56] = 0.8  # obstacle 1 ahead
    obs[0:2, 66] = 0.0  # navigation
    obs[2:4, 66] = 1.0  # push
    obs[2:4, 58] = 0.6
    obs[2:4, 60] = 0.3
    obs[2:4, 61] = np.cos(np.arcsin(0.3)) - 1.0
    obs[4:6, 68] = 1.5  # gauntlet obs2_rel
    obs[4:6, 70] = 1.1  # gauntlet oh_rel_xy
    obs[4:6, 72] = 0.1  # gauntlet sin_oh
    obs[4:6, 73] = np.cos(np.arcsin(0.1)) - 1.0
    obs[4:6, 74] = 0.7  # gauntlet oh_z_ref
    obs[4:6, 76] = 1.0  # is_gauntlet
    obs[:, 67] = 0.5
    act = torch.zeros((6, ACTION_DIM), dtype=torch.float32)
    act[:, 0] = 1.0
    act[4:6, 9] = 1.0

    s1, s2, s_mean, rew, disagree = world.step_ensemble(obs, act)
    assert s1.shape == (6, OBS_DIM) and rew.shape == (6,) and disagree.shape == (6,)
    # Non-push envs must strictly zero out box_rel
    assert torch.allclose(s_mean[0:2, 58:64], torch.zeros((2, 6)))
    assert torch.allclose(s_mean[4:6, 58:64], torch.zeros((2, 6)))
    # Non-gauntlet envs must strictly zero out gauntlet obs2/oh fields
    assert torch.allclose(s_mean[0:4, 68:75], torch.zeros((4, 7)))
    assert torch.allclose(s_mean[0:4, 76], torch.zeros(4))
    # Push envs must preserve exact sin^2 + cos^2 == 1
    sin_b = s_mean[2:4, 60]
    cos_b = s_mean[2:4, 61] + 1.0
    torch.testing.assert_close(sin_b.square() + cos_b.square(), torch.ones(2), atol=1e-5, rtol=0)
    # Gauntlet envs must preserve exact sin^2 + cos^2 == 1 for overhead beam orientation
    sin_oh = s_mean[4:6, 72]
    cos_oh = s_mean[4:6, 73] + 1.0
    torch.testing.assert_close(sin_oh.square() + cos_oh.square(), torch.ones(2), atol=1e-5, rtol=0)
    # Forward motion reduces goal_rel_x and obs_rel_x, increases crouch drop, and counts down phase
    assert bool((s_mean[:, 53] < obs[:, 53]).all())
    assert bool((s_mean[:, 56] < obs[:, 56]).all())
    assert bool((s_mean[4:6, 75] > obs[4:6, 75]).all())
    torch.testing.assert_close(s_mean[:, 67], obs[:, 67] - 1.0 / EPISODE, atol=1e-5, rtol=0)
    # Joint bounds strictly respected
    assert bool((s_mean[:, :22] >= world.q_norm_low - 1e-6).all())
    assert bool((s_mean[:, :22] <= world.q_norm_high + 1e-6).all())


def test_mppi_planner_interpolation_shift_and_obstacle_detour(luna):
    world = PhysicsResidualWorldModel(luna)
    critic = TwinQCritic()
    policy = PolicyPrior()
    planner = MppiPlanner(world, critic, policy, 1, torch.device("cpu"),
                          horizon=24, knots=5, candidates=64, iterations=3, temperature=0.15)
    knots = torch.tensor([[[0.0] * ACTION_DIM, [1.0] * ACTION_DIM]], dtype=torch.float32)
    interp = interpolate_knots_torch(knots, 5)
    torch.testing.assert_close(interp[0, 2], torch.full((ACTION_DIM,), 0.5))

    curved = torch.tensor([[[0.0], [0.8], [0.2], [0.9], [0.5]]], dtype=torch.float32)
    c_interp = interpolate_knots_torch(curved, 17)
    pos = torch.linspace(0.0, 4.0, 17)
    i0 = pos.floor().long().clamp(max=3)
    alpha = (pos - i0.to(torch.float32)).view(1, 17, 1)
    lin_interp = curved[:, i0] * (1.0 - alpha) + curved[:, i0 + 1] * alpha
    d2_cubic = (c_interp[:, 2:] - 2.0 * c_interp[:, 1:-1] + c_interp[:, :-2]).abs().max()
    d2_linear = (lin_interp[:, 2:] - 2.0 * lin_interp[:, 1:-1] + lin_interp[:, :-2]).abs().max()
    assert float(d2_cubic) < float(d2_linear)

    # Construct observation right in front of an obstacle with mean plan driving straight into it
    obs = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    obs[0, 53] = 1.0
    obs[0, 56] = 0.44
    obs[0, 57] = 0.01
    obs[0, 67] = 0.9
    planner.mean_knots[:, :, 0] = 1.0
    action, stats = planner.plan(obs, use_prior=False, shift_after=True)
    assert action.shape == (1, ACTION_DIM)
    assert float(stats["new_return"][0]) >= float(stats["old_return"][0])
    # Warm-start buffer was shifted cleanly
    assert planner.mean_knots.shape == (1, 5, ACTION_DIM)


def test_continuous_slalom_overhead_ducking_and_low_roll_sway(luna):
    scenarios = make_scenarios(seed=680, train_count=16, val_count=8, test_count=16)
    g_idx = int(np.flatnonzero((scenarios["split"] == 2) & (scenarios["is_gauntlet"] > 0.5))[0])

    # Standing upright under an overhead beam must register collision; crouching clears cleanly
    env_stand = CpuLunaMbrlEnv(luna, scenarios, count=1)
    obs_u = env_stand.reset(torch.tensor([g_idx], dtype=torch.long))
    obs_u[0, 70] = 0.05
    obs_u[0, 71] = 0.0
    obs_u[0, 72:74] = 0.0
    m_stand = compute_reward_and_metrics(
        env_stand.prev_dist, obs_u, env_stand.prev_action, env_stand.prev_action,
        env_stand.home_hands,
    )
    assert bool(m_stand["collided"][0])

    env_duck = CpuLunaMbrlEnv(luna, scenarios, count=1)
    env_duck.reset(torch.tensor([g_idx], dtype=torch.long))
    max_roll_deg = 0.0
    for t in range(45):
        lat = 0.85 if t < 22 else -0.85
        act = torch.tensor([[0.65, lat, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
                           dtype=torch.float32)
        obs_d, _, _, info_d = env_duck.step(act)
        max_roll_deg = max(max_roll_deg, float(info_d["roll_sway_deg"][0]))

    assert float(info_d["head_top_z"][0]) < 1.46
    assert float(info_d["crouch_drop_m"][0]) > 0.22
    assert float(info_d["com_shift_m"][0]) < 0.020
    assert max_roll_deg < 2.5

    obs_under = obs_d.clone()
    obs_under[0, 56:58] = torch.tensor([5.0, 0.0])
    obs_under[0, 68:70] = torch.tensor([5.0, 0.0])
    obs_under[0, 70] = 0.05
    obs_under[0, 71] = 0.0
    obs_under[0, 72:74] = 0.0
    m_duck = compute_reward_and_metrics(
        env_duck.prev_dist, obs_under, env_duck.prev_action, env_duck.prev_action,
        env_duck.home_hands,
    )
    assert not bool(m_duck["collided"][0])


def test_coupled_wbc_engages_base_for_bimanual_reach_and_stabilizes_com(luna):
    scenarios = make_scenarios(seed=680, train_count=16, val_count=8, test_count=16)
    nav_idx = int(
        np.flatnonzero(
            (scenarios["split"] == 2)
            & (scenarios["is_push"] == 0)
            & (scenarios["is_gauntlet"] == 0)
        )[0]
    )

    env_reach = CpuLunaMbrlEnv(luna, scenarios, count=1)
    env_reach.reset(torch.tensor([nav_idx], dtype=torch.long))
    reach_arm = torch.tensor(
        [[0.0, 0.0, 0.0, 0.9, 0.4, 0.0, 0.9, 0.4, 0.0, 0.0]], dtype=torch.float32
    )
    for _ in range(10):
        _, _, _, info_r = env_reach.step(reach_arm)
    base_v = env_reach.datas[0].qvel[env_reach.base_v_idx]
    assert base_v[0] > 0.05 and base_v[1] > 0.03
    assert float(info_r["com_shift_m"][0]) < 0.025

    env_smooth = CpuLunaMbrlEnv(luna, scenarios, count=1)
    env_jitter = CpuLunaMbrlEnv(luna, scenarios, count=1)
    env_smooth.reset(torch.tensor([nav_idx], dtype=torch.long))
    env_jitter.reset(torch.tensor([nav_idx], dtype=torch.long))
    ret_s, ret_j = 0.0, 0.0
    zmp_s, zmp_j = 0.0, 0.0
    acc_s, acc_j = 0.0, 0.0
    pwr_s, pwr_j = 0.0, 0.0
    for t in range(16):
        a_s = torch.tensor(
            [[0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32
        )
        sgn = 1.0 if (t // 4) % 2 == 0 else -1.0
        a_j = torch.tensor(
            [[0.3, 0.9 * sgn, 0.9 * sgn, 0.0, 0.7 * sgn, 0.0, 0.0, 0.7 * sgn, 0.0, 0.0]],
            dtype=torch.float32,
        )
        _, rs, _, is_ = env_smooth.step(a_s)
        _, rj, _, ij_ = env_jitter.step(a_j)
        ret_s += float(rs[0])
        ret_j += float(rj[0])
        zmp_s = max(zmp_s, float(is_["zmp_shift_m"][0]))
        zmp_j = max(zmp_j, float(ij_["zmp_shift_m"][0]))
        acc_s += float(is_["base_accel_mps2"][0])
        acc_j += float(ij_["base_accel_mps2"][0])
        pwr_s += float(is_["power_watts"][0])
        pwr_j += float(ij_["power_watts"][0])
    assert zmp_j > zmp_s and acc_j > acc_s and pwr_j > pwr_s and ret_s > ret_j


def test_numpy_export_parity_and_calibrated_dds_targets(luna, tmp_path):
    torch.manual_seed(680)
    world = PhysicsResidualWorldModel(luna)
    critic = TwinQCritic()
    policy = PolicyPrior()
    # Non-zero small weights on output heads for non-trivial parity check
    with torch.no_grad():
        for head in (world.dyn_1[-1], world.dyn_2[-1], world.reward_head[-1]):
            head.weight.normal_(0.0, 0.02)
            head.bias.normal_(0.0, 0.01)

    ckpt = tmp_path / "tdmpc_test.npz"
    export_tdmpc(ckpt, world, critic, policy, luna, sim_steps=1024)
    np_pol = TdMpcPolicy(ckpt, luna)

    obs_np = np.random.default_rng(680).normal(0.0, 0.3, size=(3, OBS_DIM)).astype(np.float32)
    obs_np[:, 66] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    obs_np[:, 76] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs_np[:, 67] = 0.5
    act_np = np.random.default_rng(681).uniform(-0.8, 0.8, size=(3, ACTION_DIM)).astype(np.float32)
    prev_np = np.random.default_rng(683).uniform(-0.6, 0.6, size=(3, ACTION_DIM)).astype(np.float32)
    prev2_np = np.random.default_rng(684).uniform(-0.6, 0.6, size=(3, ACTION_DIM)).astype(
        np.float32
    )
    obs_t = torch.from_numpy(obs_np)
    act_t = torch.from_numpy(act_np)
    prev_t = torch.from_numpy(prev_np)
    prev2_t = torch.from_numpy(prev2_np)

    with torch.no_grad():
        np.testing.assert_allclose(np_pol.act_prior(obs_np), policy.act(obs_t).numpy(), atol=1e-5)
        _, _, s_t, r_t, d_t = world.step_ensemble(
            obs_t, act_t, prev_action=prev_t, prev2_action=prev2_t
        )
        s_n, r_n, d_n = np_pol.world_step(
            obs_np, act_np, prev_action=prev_np, prev2_action=prev2_np
        )
        np.testing.assert_allclose(s_n, s_t.numpy(), atol=1e-5)
        np.testing.assert_allclose(r_n, r_t.numpy(), atol=1e-5)
        np.testing.assert_allclose(d_n, d_t.numpy(), atol=1e-5)

        noise_np = np.random.default_rng(682).standard_normal((3, 31, 5, ACTION_DIM)).astype(
            np.float32
        )
        planner = MppiPlanner(world, critic, policy, 3, torch.device("cpu"),
                              horizon=24, knots=5, candidates=32, iterations=1, temperature=0.15)
        mppi_t, _ = planner.plan(obs_t, prev_action=prev_t, prev2_action=prev2_t,
                                 noise=torch.from_numpy(noise_np), use_prior=False)
        mppi_n = np_pol.act_mppi(obs_np, candidates=32, horizon=24, knots=5, iterations=1,
                                 temperature=0.15, prev_action=prev_np, prev2_action=prev2_np,
                                 noise=noise_np)
        np.testing.assert_allclose(mppi_n, mppi_t.numpy(), atol=1e-5)

    base_cap = np.array([0.08, 0.08, 0.15], dtype=np.float64)
    twist, q_cmd = np_pol.targets(
        luna,
        np_pol.home.astype(np.float64),
        np.zeros(22),
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.65, 0.0]),
        np.zeros(6),
        0.0,
        0.9,
        luna.bounds,
        base_cap,
        MBRL_JOINT_RATE,
        use_mppi=True,
        obs2_rel=np.array([1.5, 0.2]),
        oh_rel_xy=np.array([1.1, 0.0]),
        oh_yaw_rel=0.05,
        oh_z_bottom=1.52,
        is_gauntlet=1.0,
    )
    assert np.all(np.abs(twist) <= np.minimum(base_cap, BASE_RATE) + 1e-7)
    assert np.all(q_cmd >= luna.bounds[:, 0] - 1e-7)
    assert np.all(q_cmd <= luna.bounds[:, 1] + 1e-7)
