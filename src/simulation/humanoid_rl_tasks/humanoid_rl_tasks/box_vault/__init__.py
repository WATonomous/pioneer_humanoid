"""Box vaulting: get the whole-body Pioneer over a box of adjustable height (pure RL with reward shaping).

Scene, rewards, terminations and PPO config. Not run yet.
"""
import gymnasium as gym

gym.register(
    id="Isaac-BoxVault-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.box_vault_env_cfg:BoxVaultEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxVaultPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxVault-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.box_vault_env_cfg:BoxVaultEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxVaultPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxTrack-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:BoxTrackEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxTrackPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxTrack-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:BoxTrackEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxTrackPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxFree-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.free_env_cfg:BoxFreeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxFreePPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxFree-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.free_env_cfg:BoxFreeEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxFreePPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxRandom-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.random_env_cfg:BoxRandomEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxRandomPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxRandom-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.random_env_cfg:BoxRandomEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxRandomPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudent-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_env_cfg:BoxStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentRunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudent-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_env_cfg:BoxStudentEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentRunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudentRL-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:BoxStudentRLEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentRLPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudentRL-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:BoxStudentRLEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentRLPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudentStand-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:BoxStudentStandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentStandPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudentStand-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:BoxStudentStandEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentStandPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudentRest-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:BoxStudentRestEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentRestPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-BoxStudentRest-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:BoxStudentStandEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentRestPPORunnerCfg",
    },
)
for suffix, env_cfg in (("", "BoxStudentSafeEnvCfg"), ("-Play", "BoxStudentStandEnvCfg_PLAY")):
    gym.register(
        id=f"Isaac-BoxStudentSafe-PioneerHumanoid{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.student_rl_env_cfg:{env_cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BoxStudentSafePPORunnerCfg",
        },
    )
