"""CPU regression tests for Luna 680 Tri-Anchor 6-DoF Industrial Cell & Ego Bridge."""

from __future__ import annotations

import mujoco as _mujoco
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", minversion="3.8.1")
torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg  # noqa: E402
from PIL import Image  # noqa: E402

import postman.tasks  # noqa: E402, F401
from postman.asset_zoo.robots.luna_680 import LUNA_ALL_JOINTS, get_luna_680_spec  # noqa: E402
from postman.luna.model import HOME, JOINTS, LunaModel, default_urdf  # noqa: E402
from postman.tasks.industrial_cell.ego_bridge import (  # noqa: E402
    EGO_OBS_SLICE_INDICES,
    build_ego_feedback,
    parse_ego_message,
)
from postman.tasks.industrial_cell.env_cfgs import (  # noqa: E402
    luna680_industrial_cell_env_cfg,
)
from postman.tasks.industrial_cell.flash_sac import (  # noqa: E402
    FlashSACAgent,
    FlashSACConfig,
)
from postman.tasks.industrial_cell.industrial_scene import (  # noqa: E402
    get_klt_tote_spec,
    get_workcell_spec,
)
from postman.tasks.industrial_cell.kinematics_torch import (  # noqa: E402
    BatchedLunaKinematics,
)
from postman.tasks.industrial_cell.textures import (  # noqa: E402
    ensure_industrial_textures,
)


def test_task_registration_and_tactile_contact_specs() -> None:
    tasks = list_tasks()
    assert "Postman-Luna680-IndustrialCell" in tasks
    play_cfg = load_env_cfg("Postman-Luna680-IndustrialCell", play=True)
    rl_cfg = load_rl_cfg("Postman-Luna680-IndustrialCell")
    assert len(play_cfg.scene.entities) >= 6
    assert len(play_cfg.scene.sensors) >= 4
    assert abs(rl_cfg.algorithm.gamma - 0.985) < 1e-6

    tex_paths = ensure_industrial_textures()
    for name in (
        "epoxy_concrete",
        "hazard_chevron",
        "corrugated_wall",
        "conveyor_rollers",
        "klt_tote_blue",
    ):
        path = tex_paths[name]
        assert path.is_file() and path.stat().st_size > 1024
        with Image.open(path) as im:
            im.verify()

    ws = get_workcell_spec()
    cam_names = {c.name for c in ws.cameras}
    assert {
        "wide_bay_cam",
        "aisle_track_cam",
        "workstation_cam",
        "gantry_side_cam",
    }.issubset(cam_names)
    ws_geoms = {g.name for g in ws.geoms}
    assert {"ws_tabletop_col", "ws_rim_back", "ws_rim_left", "ws_rim_right"}.issubset(ws_geoms)

    tote = get_klt_tote_spec()
    geom_names = {g.name for g in tote.geoms}
    assert {
        "tote_col",
        "tote_col_nx",
        "tote_col_px",
        "tote_col_ny",
        "tote_col_py",
        "tote_col_mid",
    }.issubset(geom_names)
    assert any(j.name == "tote_free" for j in tote.joints)

    robot_spec = get_luna_680_spec(visual_meshes=False)
    r_geoms = {g.name for g in robot_spec.geoms}
    assert {
        "left_tool_pad_core",
        "left_tool_tip_front",
        "left_tool_tip_rear",
        "right_tool_pad_core",
        "right_tool_tip_front",
        "right_tool_tip_rear",
    }.issubset(r_geoms)


def test_batched_luna_tri_anchor_kinematics_parity() -> None:
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("Luna 680 URDF missing")
    luna = LunaModel(urdf, meshes=False)
    kin = BatchedLunaKinematics(device="cpu", dtype=torch.float32)

    rng = np.random.default_rng(680)
    lo, hi = luna.bounds[:, 0], luna.bounds[:, 1]
    qs = np.vstack([HOME, rng.uniform(lo * 0.4, hi * 0.4, size=(4, len(JOINTS)))])
    fk = kin.forward(torch.tensor(qs, dtype=torch.float32))

    hands_ref, _, _ = luna.kinematics(qs)
    np.testing.assert_allclose(fk["hands_body"].numpy(), hands_ref, atol=1e-4)

    mm, md = luna.model, luna.data
    th_id = mm.body("torso_link").id
    ee_ids = [mm.body("left_tool").id, mm.body("right_tool").id]
    for i, q in enumerate(qs):
        com_ref, _ = luna.center_of_mass(q)
        np.testing.assert_allclose(fk["com_body_xy"][i].numpy(), com_ref[:2], atol=1e-4)

        md.qpos[luna.qpos] = q
        _mujoco.mj_kinematics(mm, md)
        th_pos_ref = md.xpos[th_id]
        th_rot_ref = md.xmat[th_id].reshape(3, 3)
        ee_pos_ref = md.xpos[ee_ids]
        ee_rot_ref = md.xmat[ee_ids].reshape(2, 3, 3)
        np.testing.assert_allclose(fk["thorax_pos_b"][i].numpy(), th_pos_ref, atol=1e-4)
        np.testing.assert_allclose(fk["thorax_rot_b"][i].numpy(), th_rot_ref, atol=1e-4)
        np.testing.assert_allclose(fk["ee_pos_b"][i].numpy(), ee_pos_ref, atol=1e-4)
        np.testing.assert_allclose(fk["ee_rot_b"][i].numpy(), ee_rot_ref, atol=1e-4)
        ee_th_ref = (ee_pos_ref - th_pos_ref[None, :]) @ th_rot_ref
        np.testing.assert_allclose(fk["ee_pos_th"][i].numpy(), ee_th_ref, atol=1e-4)


def test_cpu_industrial_env_6dof_contact_and_ego_bridge() -> None:
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("Luna 680 URDF missing")
    cfg = luna680_industrial_cell_env_cfg(
        play=False,
        stress_mode=False,
        prior_only=False,
        visual_meshes=False,
    )
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (2, 138)
        assert obs["critic"].shape == (2, 158)
        assert env.action_manager.total_action_dim == 14
        assert len(LUNA_ALL_JOINTS) == 25

        # Parse human_ego, sparse tri_anchor, and preset messages
        c1, m1, s1 = parse_ego_message(
            {
                "human_height_m": 1.80,
                "pelvis_vel": [0.2, -0.1, 0.0],
                "chest_pose": {"dz": -0.08, "pitch": 0.15, "yaw": 0.2},
                "left_wrist_in_chest": {"pos": [0.44, 0.17, -0.19], "yaw": 0.1},
                "right_wrist_in_chest": {"pos": [0.44, -0.17, -0.19], "yaw": -0.1},
            },
            num_envs=2,
            device="cpu",
        )
        assert c1.shape == (2, 14) and m1.shape == (2, 5)
        assert all(s1["active_anchors"][k] for k in ("base", "thorax", "left_ee", "right_ee"))
        assert not s1["active_anchors"]["task_active"]

        c2, m2, s2 = parse_ego_message("crouch_traverse", num_envs=2, device="cpu")
        assert c2[0, 3].item() < -0.5 and m2[0, 1].item() == 1.0
        assert s2["label"] == "crouch_traverse"

        _, m3, s3 = parse_ego_message(
            {"left_ee": {"delta_thorax": [0.1, 0.0, 0.0], "yaw": 0.1}},
            num_envs=2,
            device="cpu",
        )
        assert s3["active_anchors"]["left_ee"] and not s3["active_anchors"]["thorax"]
        assert m3[0, 0].item() == 0.0 and m3[0, 2].item() == 1.0

        env._industrial_state["ego_cmd"].copy_(c1)
        env._industrial_state["ego_mask"].copy_(m1)

        act = torch.zeros((2, 14), dtype=torch.float32)
        for _ in range(5):
            next_obs, rew, term, trunc, _ = env.step(act)
            assert next_obs["actor"].shape == (2, 138)
            assert next_obs["critic"].shape == (2, 158)
            assert torch.isfinite(rew).all()
            assert term.shape == (2,) and trunc.shape == (2,)

        # Pure EGO_TELEOP (task_active=False) must zero all 20 tote/goal/pocket channels
        assert bool((next_obs["actor"][:, 84:96] == 0.0).all())
        assert bool((next_obs["actor"][:, 110:118] == 0.0).all())

        # Switching to autonomous task mode activates tote/goal/pocket goal channels
        c_auto, m_auto, _ = parse_ego_message("auto_dock", num_envs=2, device="cpu")
        env._industrial_state["ego_cmd"].copy_(c_auto)
        env._industrial_state["ego_mask"].copy_(m_auto)
        auto_obs, _, _, _, _ = env.step(act)
        assert bool((auto_obs["actor"][:, 84:96].abs().sum(dim=-1) > 1e-3).all())
        assert bool((auto_obs["actor"][:, 110:118].abs().sum(dim=-1) > 1e-3).all())

        # Real gravity + tabletop normal support force (~2.42 kg * 9.81 = ~23.7 N, DR [17.5..34.0])
        tote_fz = -env.scene["tote_table"].data.force[:, 0, 2]
        assert bool((tote_fz > 15.0).all() and (tote_fz < 38.0).all())

        fb = build_ego_feedback(env, actor_obs=obs["actor"], next_actor_obs=next_obs["actor"])
        assert "anchors_actual" in fb and "tactile_contact_ego" in fb and "tote_state" in fb
        assert fb["tote_state"]["table_normal_N"] > 15.0
    finally:
        env.close()


def test_flash_sac_agent_invariants_and_ego_head_roundtrip(tmp_path) -> None:
    ego_idx = tuple(range(18))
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
        ego_slice_indices=ego_idx,
        ego_dyn_hidden_dim=64,
    )
    assert len(EGO_OBS_SLICE_INDICES) == 18
    agent = FlashSACAgent(cfg, num_envs=4, device="cpu")
    assert agent.ego_head is not None

    for lin_w in (
        agent.actor.embedder.w.w.weight,
        agent.actor.predictor.mean_w.w.weight,
    ):
        norms = lin_w.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0)

    done = torch.zeros(4, dtype=torch.bool)
    for _ in range(12):
        obs_a = torch.randn(4, 32)
        obs_c = torch.randn(4, 40)
        act = agent.act_training(obs_a, done)
        assert act.shape == (4, 14) and bool((act.abs() <= 1.0 + 1e-6).all())
        agent.store_transition(
            actor_obs=obs_a,
            critic_obs=obs_c,
            action=act,
            reward=torch.rand(4),
            terminated=torch.zeros(4),
            truncated=torch.zeros(4),
            next_actor_obs=torch.randn(4, 32),
            next_critic_obs=torch.randn(4, 40),
        )

    assert agent.can_update()
    info = agent.update()
    assert "critic_loss" in info and np.isfinite(info["critic_loss"])
    assert "ego_dyn_loss" in info and np.isfinite(info["ego_dyn_loss"])

    ckpt = tmp_path / "flashsac_test.pt"
    agent.save(ckpt)
    reloaded = FlashSACAgent.load(ckpt, num_envs=2, device="cpu")
    probe = torch.randn(2, 32)
    probe_act = torch.randn(2, 14)
    torch.testing.assert_close(
        agent.act_inference(probe), reloaded.act_inference(probe), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        agent.predict_ego_dynamics(probe, probe_act),
        reloaded.predict_ego_dynamics(probe, probe_act),
        atol=1e-6,
        rtol=0,
    )
