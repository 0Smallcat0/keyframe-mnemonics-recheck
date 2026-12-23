"""Success per training seed for each memory rule, and the tests of the plans.   python stats.py"""
import glob, itertools, json
from collections import defaultdict

# results/view-*: PLAN-view.md, seeds 20-29; results/copies-*: PLAN-copies.md, seeds 10-19; results/first-*: PLAN.md, seeds 0-9
RUNS = {"view": [], "copies": [], "first": []}
for f in sorted(glob.glob("results/*.jsonl")):
    RUNS[f.replace("\\", "/").split("/")[1].split("-")[0]] += [json.loads(l) for l in open(f, encoding="utf8")]
OWN = {k: [r for r in v if "check" in r] for k, v in RUNS.items()}
RUNS = {k: [r for r in v if "check" not in r] for k, v in RUNS.items()}
TASKS = [t for t in ("tmaze", "add", "scattered_copy") if any(r["task"] == t for r in RUNS["view"])]
CASES = {(1, 0): "each frame once", (5, 0): "each frame held 5 steps", (5, .01): "held 5 steps, with sensor noise"}
RULES = [("fifo", "released"), ("norepeat", "norepeat"), ("norepeat", "released"), ("lifo", "released"), ("gap", "released"), ("change", "released"), ("copies", "released"), ("view", "released")]


def per_seed(task, case, rule, policy="released", field="success", run="view"):
    d = defaultdict(list)
    for r in RUNS[run]:
        if (r["task"], r["hold"], r.get("noise", 0), r["rule"], r["policy"]) == (task, *case, rule, policy):
            d[r["seed"]].append(r[field])
    return {s: sum(v) / len(v) for s, v in sorted(d.items())}


def flip(d):
    """Exact two-sided sign-flip test of the mean of the paired differences d."""
    t = abs(sum(d)) - 1e-12
    n = [abs(sum(s * x for s, x in zip(c, d))) >= t for c in itertools.product((1, -1), repeat=len(d))]
    return sum(n) / len(n)


mean = lambda x: sum(x.values()) / len(x)

if __name__ == "__main__":
    for run, test in (("view", "view"), ("copies", "copies"), ("first", "change")):
        print(f"\n===== {run}: largest difference to the lab's own eval script", max(abs(r["theirs"] - r["mine"]) for r in OWN[run]), "in", len(OWN[run]), "models")
        for t in sorted({r["task"] for r in RUNS[run]}):
            for case, name in CASES.items():
                c = per_seed(t, case, test, run=run)
                if not c: continue
                print(f"\n{t}, {name}")
                for rule, pol in RULES:
                    s = per_seed(t, case, rule, pol, run=run)
                    if not s: continue
                    d = [c[k] - s[k] for k in c]
                    print(f"  {rule:9s} policy {pol:9s} seeds {len(s)} success {100 * mean(s):5.1f}  keeps {mean(per_seed(t, case, rule, pol, 'kept', run)):.2f} of {mean(per_seed(t, case, rule, pol, 'shown', run)):.2f}"
                          f"  {test} minus this {100 * sum(d) / len(d):+6.1f} p {flip(d):.4f}  " + " ".join(f"{100 * x:.0f}" for x in s.values()))
