"""Score a saved model like the earlier checks: N clean episodes, 160 steps, one goal each.  python eval_model.py <model.zip> [n] [seed] [--noclip]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env import EnvConfig
from gym_env import PolicyIKGymEnv


def evaluate(act_fn, n=100, seed=7000, clip_action=True, **env_kwargs):
    g = PolicyIKGymEnv(EnvConfig(clip_action=clip_action, **env_kwargs), seed=seed)
    ok, err, rot = [], [], []
    for _ in range(n):
        obs, _ = g.reset(); done = False
        while not done:
            obs, _, t, tr, info = g.step(act_fn(obs)); done = t or tr
        ok.append(info["is_success"]); err.append(info["final_pos_err"] * 1000); rot.append(np.degrees(info["final_rot_err"]))
    err = np.array(err)
    return dict(strict=float(np.mean(ok)), median_mm=float(np.median(err)), over20=float(np.mean(err > 20)), within5=float(np.mean(err <= 5)), n=n)


def load(path, clip_action=True):
    p = str(path)[:-4] if str(path).endswith(".zip") else str(path)
    model = PPO.load(p, device="cpu")
    st = VecNormalize.load(p + "_vecnorm.pkl", DummyVecEnv([lambda: PolicyIKGymEnv(EnvConfig(clip_action=clip_action), seed=0)]))
    st.training = False
    return lambda obs: model.predict(st.normalize_obs(obs), deterministic=True)[0]


if __name__ == "__main__":
    path = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 100
    seed = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 7000
    clip = "--noclip" not in sys.argv
    r = evaluate(load(path, clip), n, seed, clip)
    print(f"{path}: strict {r['strict']:.0%}, within 5 mm {r['within5']:.0%}, over 20 mm {r['over20']:.0%}, median {r['median_mm']:.2f} mm ({r['n']} episodes, seed {seed})")
