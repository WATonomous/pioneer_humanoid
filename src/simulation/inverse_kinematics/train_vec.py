"""Multi-env PPO for PolicyIK on the PC: the paper-style setup (many parallel envs, 256x256 ELU nets, entropy bonus, exponential
averaging of the weights), in Stable-Baselines3.  python train_vec.py --name A --envs 7 --steps 80000000"""
import argparse, json, math, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def lower_priority():
    if os.name == "nt":                      # below normal, so the PC stays usable; worker processes inherit it
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def make_env(cfg_kwargs, seed):
    def f():
        from env import EnvConfig
        from gym_env import PolicyIKGymEnv
        from stable_baselines3.common.monitor import Monitor
        return Monitor(PolicyIKGymEnv(EnvConfig(**cfg_kwargs), seed=seed))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--envs", type=int, default=7)
    ap.add_argument("--steps", type=int, default=80_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paper-beta", action="store_true", help="the paper's gain ramp: 9.31 mm / 2.328 deg, eta 0.0625")
    ap.add_argument("--clip-action", action="store_true", help="keep the +-1 action clip (default: unclipped like the paper)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=1024, help="per env, so the batch is n_steps * envs")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--resume", default=None, help="continue from <path>.zip + <path>_vecnorm.pkl (no .zip), keeping the step count")
    ap.add_argument("--max-ref-speed", type=float, default=0.0, help="joint reference speed cap in rad/s (0 = off); applied by scaling the whole action")
    ap.add_argument("--std-init", type=float, default=1.0, help="initial action std")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--ema-half-life-steps", type=float, default=3e6)
    ap.add_argument("--eval-every", type=int, default=5_000_000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    a = ap.parse_args()
    lower_priority()

    import numpy as np
    import torch
    torch.set_num_threads(2)
    from torch import nn
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from eval_model import evaluate

    cfg = dict(obs_noise=0.01, resample_goals=True, max_steps=360, near_goal_prob=0.5, edge_goal_prob=0.25,
               hard_start_prob=0.25, clip_action=a.clip_action)
    if a.paper_beta:
        cfg.update(eta=0.0625, u_pos=9.31e-3, u_rot=math.radians(2.328))
    if a.max_ref_speed > 0:
        cfg["max_ref_speed"] = a.max_ref_speed
    eval_kw = {k: cfg[k] for k in ("eta", "u_pos", "u_rot", "max_ref_speed") if k in cfg}     # score under the run's own env settings
    out = Path("pc_runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(args=vars(a), env=cfg), indent=1))

    venv = SubprocVecEnv([make_env(cfg, a.seed * 1000 + i) for i in range(a.envs)])
    if a.resume:
        venv = VecNormalize.load(a.resume + "_vecnorm.pkl", venv)
        venv.training = True
        venv.norm_reward = True
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.ELU, log_std_init=math.log(a.std_init))
    model = PPO("MlpPolicy", venv, learning_rate=a.lr, n_steps=a.n_steps, batch_size=a.batch_size, n_epochs=a.epochs, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=a.ent_coef, vf_coef=1.0, max_grad_norm=1.0, target_kl=a.target_kl,
                policy_kwargs=policy_kwargs, seed=a.seed, device="cpu", verbose=1)

    start_ts = 0
    if a.resume:
        model = PPO.load(a.resume, env=venv, device="cpu")
        start_ts = model.num_timesteps
        print(f"RESUMED from {a.resume} at {start_ts} steps", flush=True)
    batch = a.n_steps * a.envs
    decay = 0.5 ** (batch / a.ema_half_life_steps)

    class Averager(BaseCallback):
        """Keeps an exponential moving average of the policy weights; saves raw + averaged models and scores them."""
        def __init__(self):
            super().__init__()
            self.ema = None
            self.next_eval = (start_ts // a.eval_every + 1) * a.eval_every
            self.t0 = time.time()

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            sd = self.model.policy.state_dict()
            if self.ema is None:
                self.ema = {k: v.detach().clone() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        self.ema[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
            if self.num_timesteps >= self.next_eval:
                self.next_eval += a.eval_every
                self.checkpoint()

        def _score(self, tag):
            r = evaluate(lambda obs: self.model.predict(venv.normalize_obs(obs), deterministic=True)[0], a.eval_episodes, 7000, a.clip_action, **eval_kw)
            line = f"{self.num_timesteps}\t{tag}\tstrict {r['strict']:.2f}\twithin5mm {r['within5']:.2f}\tover20mm {r['over20']:.2f}\tmedian_mm {r['median_mm']:.2f}\t{(time.time()-self.t0)/3600:.2f}h"
            print("EVAL", line, flush=True)
            with open(out / "results.tsv", "a") as f:
                f.write(line + "\n")

        def checkpoint(self):
            venv.save(str(out / "model_vecnorm.pkl"))
            raw = {k: v.detach().clone() for k, v in self.model.policy.state_dict().items()}
            self.model.save(str(out / "model_raw"))
            self._score("raw")
            self.model.policy.load_state_dict(self.ema)
            self.model.save(str(out / "model_ema"))
            self._score("ema")
            self.model.policy.load_state_dict(raw)
            # a normalization file next to each zip so eval_model.py can load either
            for tag in ("raw", "ema"):
                venv.save(str(out / f"model_{tag}_vecnorm.pkl"))

    cb = Averager()
    try:
        model.learn(total_timesteps=a.steps - start_ts, callback=cb, reset_num_timesteps=not a.resume)
    finally:
        cb.checkpoint()
        venv.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
