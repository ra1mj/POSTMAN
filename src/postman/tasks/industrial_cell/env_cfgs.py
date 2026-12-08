"""Environment configurations for Luna 680 Industrial Cell in mjlab (mujoco_warp)."""

from __future__ import annotations

from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mj_mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from postman.asset_zoo.robots.luna_680 import get_luna_680_robot_cfg

from .industrial_scene import (
    apply_industrial_scene_spec,
    get_bollard_entity_cfg,
    get_goal_pad_entity_cfg,
    get_klt_tote_entity_cfg,
    get_overhead_gantry_entity_cfg,
    get_workcell_entity_cfg,
)
from .mdp import (
    industrial_actor_obs,
    industrial_critic_obs,
    reset_industrial_workcell,
    reward_aisle_transit,
    reward_bimanual_engagement,
    reward_gantry_duck_and_stand,
    reward_safety_and_stability,
    reward_tote_docking,
    reward_tri_anchor_ego_tracking,
    terminated_by_collision,
)
from .wbc_action import LunaIndustrialWbcActionCfg


def luna680_industrial_cell_env_cfg(
    *,
    play: bool = False,
    stress_mode: bool = False,
    prior_only: bool = False,
    visual_meshes: bool | None = None,
) -> ManagerBasedRlEnvCfg:
    """Create ManagerBasedRlEnvCfg for the expanded wide-domain Luna 680 Industrial Cell task."""
    observations = {
        "actor": ObservationGroupCfg(
            terms={"obs": ObservationTermCfg(func=industrial_actor_obs)},
            enable_corruption=False,
        ),
        "critic": ObservationGroupCfg(
            terms={"obs": ObservationTermCfg(func=industrial_critic_obs)},
            enable_corruption=False,
        ),
    }

    actions = {
        "whole_body": LunaIndustrialWbcActionCfg(
            entity_name="robot",
            prior_scale=1.0,
            residual_scale=0.0 if prior_only else 1.0,
        )
    }

    friction_range = (0.55, 1.65) if stress_mode else (0.70, 1.40)
    alpha_range = (-0.22, 0.24) if stress_mode else (-0.15, 0.18)

    events = {
        "reset_workcell": EventTermCfg(
            mode="reset",
            func=partial(
                reset_industrial_workcell,
                stress_mode=stress_mode,
                perturb_joints=not play,
                train_ws_mix=(not play and not prior_only),
            ),
        ),
        "tote_friction_dr": EventTermCfg(
            mode="startup",
            func=mj_mdp.dr.geom_friction,
            params={
                "asset_cfg": mj_mdp.SceneEntityCfg("tote", geom_names=("tote_col.*",)),
                "operation": "scale",
                "ranges": friction_range,
                "axes": [0],
            },
        ),
        "tote_mass_dr": EventTermCfg(
            mode="startup",
            func=mj_mdp.dr.pseudo_inertia,
            params={
                "asset_cfg": mj_mdp.SceneEntityCfg("tote", body_names=("tote_body",)),
                "alpha_range": alpha_range,
            },
        ),
    }

    rewards = {
        "aisle_transit": RewardTermCfg(func=reward_aisle_transit, weight=1.0),
        "gantry_duck": RewardTermCfg(func=reward_gantry_duck_and_stand, weight=1.0),
        "bimanual_engage": RewardTermCfg(func=reward_bimanual_engagement, weight=1.0),
        "tote_docking": RewardTermCfg(func=reward_tote_docking, weight=1.0),
        "ego_tracking": RewardTermCfg(func=reward_tri_anchor_ego_tracking, weight=1.0),
        "safety_stability": RewardTermCfg(func=reward_safety_and_stability, weight=1.0),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mj_mdp.time_out, time_out=True),
        "collision": TerminationTermCfg(
            func=partial(terminated_by_collision, enable_term=(not play and not prior_only)),
            time_out=False,
        ),
    }

    sensors = (
        ContactSensorCfg(
            name="left_ee_tote",
            primary=ContactMatch(mode="subtree", pattern="flange_L", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="tote_body", entity="tote"),
            fields=("found", "force", "torque"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="right_ee_tote",
            primary=ContactMatch(mode="subtree", pattern="flange_R", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="tote_body", entity="tote"),
            fields=("found", "force", "torque"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="ee_table",
            primary=ContactMatch(mode="subtree", pattern=("flange_L", "flange_R"), entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="ws_tabletop_col", entity="workcell"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="tote_table",
            primary=ContactMatch(mode="body", pattern="tote_body", entity="tote"),
            secondary=ContactMatch(mode="geom", pattern="ws_tabletop_col", entity="workcell"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
    )

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane", env_spacing=11.0),
            entities={
                "robot": get_luna_680_robot_cfg(visual_meshes=visual_meshes),
                "workcell": get_workcell_entity_cfg(),
                "bollard_1": get_bollard_entity_cfg(),
                "bollard_2": get_bollard_entity_cfg(),
                "overhead_bridge": get_overhead_gantry_entity_cfg(),
                "tote": get_klt_tote_entity_cfg(),
                "goal_pad": get_goal_pad_entity_cfg(),
            },
            sensors=sensors,
            num_envs=1,
            env_spacing=11.0,
            spec_fn=apply_industrial_scene_spec,
        ),
        observations=observations,
        actions=actions,
        events=events,
        rewards=rewards,
        terminations=terminations,
        sim=SimulationCfg(
            nconmax=144,
            njmax=512,
            mujoco=MujocoCfg(
                timestep=0.01,
                integrator="implicitfast",
                iterations=10,
                ls_iterations=12,
            ),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base_link",
            distance=3.8,
            elevation=-18.0,
            azimuth=135.0,
        ),
        decimation=5,
        episode_length_s=20.0 if not play else 21.0,
    )
