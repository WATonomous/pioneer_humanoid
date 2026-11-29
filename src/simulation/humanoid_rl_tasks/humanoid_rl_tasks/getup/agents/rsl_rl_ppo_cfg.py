"""PPO for get-up tracking: the paper's stage-1 settings (Table S6) where they fit rsl_rl: 24 steps per env, 5 epochs,
8 minibatches, clip 0.2, value coef 1, grad norm 1, gamma 0.99, lambda 0.95, lr 1e-4 KL-adaptive (target 0.02),
entropy 0.006. Actor / critic 512-256-128 ELU (Table S3)."""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class GetupTrackPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 500
    experiment_name = "pioneer_getup_track"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        noise_std_type="log",        # (as the walking tasks: a std parameter can't go negative)
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=10,       # paper: 5. The update is ~7% of an iteration (sim collection is the rest): reuse each batch twice as much
        num_mini_batches=8,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=1.0,
    )


@configclass
class GetupRecoverPPORunnerCfg(GetupTrackPPORunnerCfg):
    """Stage 3 (the paper's Table S6): 5 epochs, target KL 0.01, entropy 0.002."""
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
