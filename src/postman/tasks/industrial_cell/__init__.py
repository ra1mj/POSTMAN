"""Register Gento Luna V3 680 Industrial Cell task with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import luna680_industrial_cell_env_cfg
from .lang_slm import (
    BilingualMotionTokenizer,
    LunaLangMotionTransformer,
    LunaLangSLMConfig,
    LunaSLMRuntime,
)
from .language_control import (
    LanguageMotionPlanner,
    LunaController,
    MinimumJerkInterpolator,
    MotionProgram,
    MotionSegment,
)
from .rl_cfg import luna680_industrial_ppo_runner_cfg
from .self_collision import BatchedLunaSelfCollision, check_exact_mujoco_self_collision

register_mjlab_task(
    task_id="Postman-Luna680-IndustrialCell",
    env_cfg=luna680_industrial_cell_env_cfg(),
    play_env_cfg=luna680_industrial_cell_env_cfg(play=True),
    rl_cfg=luna680_industrial_ppo_runner_cfg(),
)

__all__ = [
    "BatchedLunaSelfCollision",
    "BilingualMotionTokenizer",
    "LanguageMotionPlanner",
    "LunaController",
    "LunaLangMotionTransformer",
    "LunaLangSLMConfig",
    "LunaSLMRuntime",
    "MinimumJerkInterpolator",
    "MotionProgram",
    "MotionSegment",
    "check_exact_mujoco_self_collision",
    "luna680_industrial_cell_env_cfg",
    "luna680_industrial_ppo_runner_cfg",
]
