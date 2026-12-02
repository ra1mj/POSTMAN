"""Register Gento Luna V3 680 Industrial Cell task with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import luna680_industrial_cell_env_cfg
from .rl_cfg import luna680_industrial_ppo_runner_cfg

register_mjlab_task(
    task_id="Postman-Luna680-IndustrialCell",
    env_cfg=luna680_industrial_cell_env_cfg(),
    play_env_cfg=luna680_industrial_cell_env_cfg(play=True),
    rl_cfg=luna680_industrial_ppo_runner_cfg(),
)

__all__ = [
    "luna680_industrial_cell_env_cfg",
    "luna680_industrial_ppo_runner_cfg",
]
