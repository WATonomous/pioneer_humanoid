"""One line per sampled iteration of an rsl_rl console log: the numbers that matter for get-up tracking.

    python3 tools/fall_recovery/train_summary.py outputs/fall_recovery/train_probe1.log [--every 100]
"""
import argparse
import re

KEYS = {
    "rew": "Mean reward",
    "len": "Mean episode length",
    "phase0": "Metrics/motion/init_phase",
    "root_err": "Metrics/motion/root_pos_error",
    "jnt_err": "Metrics/motion/joint_pos_error",
    "lost": "Episode_Termination/tracking_lost",
    "seg_end": "Episode_Termination/segment_end",
    "base_pos": "Episode_Reward/track_base_pos",
    "contact": "Episode_Reward/track_contact_label",
    "noise": "Mean action noise std",
    "v_loss": "Mean value_function loss",
    "kl": "Mean kl",
    "lr": "Learning rate",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--every", type=int, default=100)
    a = ap.parse_args()
    text = open(a.log, errors="replace").read()
    blocks = re.split(r"Learning iteration (\d+)/(\d+)", text)
    rows = []
    for i in range(1, len(blocks) - 2, 3):
        it, body = int(blocks[i]), blocks[i + 2]
        row = {"it": it}
        for k, label in KEYS.items():
            m = re.search(re.escape(label) + r":\s*([-+0-9.eE]+)", body)
            if m:
                row[k] = float(m.group(1))
        rows.append(row)
    if not rows:
        print("no iterations yet")
        return
    keep = [r for r in rows if r["it"] % a.every == 0] + [rows[-1]]
    cols = ["it"] + list(KEYS)
    print(" ".join(f"{c:>8s}" for c in cols))
    seen = set()
    for r in keep:
        if r["it"] in seen:
            continue
        seen.add(r["it"])
        print(" ".join(f"{r.get(c, float('nan')):8.3g}" if c != "it" else f"{r['it']:8d}" for c in cols))


if __name__ == "__main__":
    main()
