"""PPO for the box vault: the walking tasks' settings and network sizes, so the walking policy's weights fit
(tools/box_vault/warm_start.py). No observation normalization, as the walking policy was trained without it."""
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupTrackPPORunnerCfg

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BoxVaultPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 100
    experiment_name = "pioneer_box_vault"
    clip_actions = 10.0
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 128],
        critic_hidden_dims=[256, 128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class BoxTrackPPORunnerCfg(GetupTrackPPORunnerCfg):
    """Tracking the climb clip: the get-up tracker's settings."""
    max_iterations = 8000
    save_interval = 250
    experiment_name = "pioneer_box_track"


@configclass
class BoxFreePPORunnerCfg(BoxTrackPPORunnerCfg):
    """The same climb, loosened from the reference."""
    experiment_name = "pioneer_box_free"


@configclass
class BoxRandomPPORunnerCfg(BoxTrackPPORunnerCfg):
    """Random start positions and box depths."""
    experiment_name = "pioneer_box_random"
