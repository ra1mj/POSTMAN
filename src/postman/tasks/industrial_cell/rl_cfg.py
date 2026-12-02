"""RSL-RL PPO runner configuration for Luna 680 Industrial Cell in mjlab."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def luna680_industrial_ppo_runner_cfg(max_iterations: int = 550) -> RslRlOnPolicyRunnerCfg:
    """Build RSL-RL PPO runner config tuned for Luna 680 multi-stage industrial manipulation."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.65,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.004,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=5.0e-4,
            schedule="adaptive",
            gamma=0.985,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="postman_luna680_industrial",
        logger="tensorboard",
        save_interval=50,
        num_steps_per_env=32,
        max_iterations=max_iterations,
    )
