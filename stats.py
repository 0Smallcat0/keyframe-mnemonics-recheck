"""Success per training seed for each memory rule, and the test of PLAN.md.   python stats.py"""
import glob, itertools, json
from collections import defaultdict

R = [json.loads(l) for f in sorted(glob.glob("results/*.jsonl")) for l in open(f, encoding="utf8")]
OWN = [r for r in R if "check" in r]
R = [r for r in R if "check" not in r]
TASKS = [t for t in ("tmaze", "add", "scattered_copy") if any(r["task"] == t for r in R)]
RULES = [("fifo", "released"), ("norepeat", "released"), ("norepeat", "norepeat"), ("lifo", "released"), ("gap", "released"), ("change", "released")]


def per_seed(task, hold, rule, policy="released", field="success"):
    d = defaultdict(list)
    for r in R:
        if (r["task"], r["hold"], r["rule"], r["policy"]) == (task, hold, rule, policy):
            d[r["seed"]].append(r[field])
    return {s: sum(v) / len(v) for s, v in sorted(d.items())}


def flip(d):
    """Exact two-sided sign-flip test of the mean of the paired differences d."""
    t = abs(sum(d)) - 1e-12
    n = [abs(sum(s * x for s, x in zip(c, d))) >= t for c in itertools.product((1, -1), repeat=len(d))]
    return sum(n) / len(n)


if __name__ == "__main__":
    print("largest difference to the lab's own eval script:", max(abs(r["theirs"] - r["mine"]) for r in OWN), "in", len(OWN), "models")
    for t in TASKS:
        for h in (1, 5):
            print(f"\n{t}, frames {'once' if h == 1 else 'held 5 steps'}")
            c = per_seed(t, h, "change")
            for rule, pol in RULES:
                s = per_seed(t, h, rule, pol)
                d = [c[k] - s[k] for k in c]
                k, w = per_seed(t, h, rule, pol, "kept"), per_seed(t, h, rule, pol, "shown")
                mean = lambda x: sum(x.values()) / len(x)
                print(f"  {rule:9s} policy {pol:9s} seeds {len(s)} success {100 * mean(s):5.1f}  keeps {mean(k):.2f} of {mean(w):.2f}"
                      f"  change minus this {100 * sum(d) / len(d):+6.1f} p {flip(d):.4f}"
                      + (f"  MSE {mean(per_seed(t, h, rule, pol, 'sq_err')):.2e}" if t == "add" else "")
                      + "  " + " ".join(f"{100 * x:.0f}" for x in s.values()))
