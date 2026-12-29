"""PPO for the box vault: the walking tasks' settings and network sizes, so the walking policy's weights fit
(tools/box_vault/warm_start.py). No observation normalization, as the walking policy was trained without it."""
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupTrackPPORunnerCfg

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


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


@configclass
class BoxStudentRunnerCfg(RslRlDistillationRunnerCfg):
    """The student learns the teacher's actions (student_env_cfg). One gradient step per collected time step (a batch of
    all the envs), 5 passes over them: the library's defaults would take only a step or two per iteration."""
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "pioneer_box_student"
    obs_groups = {"policy": ["policy"], "teacher": ["teacher"]}
    policy = RslRlDistillationStudentTeacherCfg(
        init_noise_std=0.1,                 # exploration while collecting; not trained
        noise_std_type="scalar",
        student_obs_normalization=True,
        teacher_obs_normalization=True,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],    # the teacher's actor
        activation="elu",
    )
    algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=5, gradient_length=1, learning_rate=5.0e-4)


@configclass
class BoxStudentRLPPORunnerCfg(BoxTrackPPORunnerCfg):
    """PPO on the distilled student (student_rl_env_cfg): the critic keeps seeing the reference. Gentler updates than the
    tracker's, so the warm start is not thrown away."""
    max_iterations = 3000
    save_interval = 100
    experiment_name = "pioneer_box_student_rl"

    def __post_init__(self):
        self.algorithm = self.algorithm.replace(num_learning_epochs=5, desired_kl=0.01)


@configclass
class BoxStudentStandPPORunnerCfg(BoxStudentRLPPORunnerCfg):
    """The fine-tuned student, taught to start from standing."""
    max_iterations = 4000
    experiment_name = "pioneer_box_student_stand"


@configclass
class BoxStudentRestPPORunnerCfg(BoxStudentStandPPORunnerCfg):
    """More of the climb from standing, with a small reward for letting the arms down once over. Resume a
    BoxStudentStand run (RESUME=, tools/box_vault/track_job.sh) so the optimizer carries over."""
    max_iterations = 4000
    experiment_name = "pioneer_box_student_rest"


@configclass
class BoxStudentSafePPORunnerCfg(BoxStudentRestPPORunnerCfg):
    """continues a BoxStudentRest run, in its folder"""
    save_interval = 1000
