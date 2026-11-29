"""Fall recovery: get-up tracking of retarget LAFAN1 clips, conditioned on contacts (ACP stage 1)."""
import gymnasium as gym

gym.register(
    id="Isaac-Getup-Track-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_env_cfg:GetupTrackEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:GetupTrackPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-Getup-Track-PioneerHumanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_env_cfg:GetupTrackEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:GetupTrackPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-Getup-Degrade-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_env_cfg:GetupDegradeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:GetupTrackPPORunnerCfg",
    },
)
gym.register(
    id="Isaac-Getup-Recover-PioneerHumanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_env_cfg:GetupRecoverEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:GetupRecoverPPORunnerCfg",
    },
)
