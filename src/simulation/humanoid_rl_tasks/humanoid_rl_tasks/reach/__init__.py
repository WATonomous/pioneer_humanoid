import gymnasium as gym

for _suffix, _cfg in (("", "PioneerReachEnvCfg"), ("-Play", "PioneerReachEnvCfg_PLAY")):
    gym.register(
        id=f"Isaac-Reach-PioneerWholeBody{_suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.reach_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PioneerReachPPORunnerCfg",
        },
    )
