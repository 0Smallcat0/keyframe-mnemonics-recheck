"""Train the released pipeline once and evaluate the same weights under each memory rule.

    python run_seed.py --lab /tmp/km --task add --seed 0 --out add-0.jsonl
"""
import argparse, copy, glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--lab", required=True)
ap.add_argument("--task", required=True, choices=["tmaze", "add", "scattered_copy"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--holds", type=int, nargs="*", default=[1, 5])
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out).resolve()
os.environ["WANDB_MODE"] = "disabled"
os.chdir(a.lab)
sys.path[:0] = [os.getcwd(), str(HERE)]
env = dict(os.environ, PYTHONPATH=os.getcwd())


def sh(*cmd):
    t = time.time()
    r = subprocess.run([sys.executable, *cmd], env=env, capture_output=True, text=True)
    print(" ".join(cmd), f"-> {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(1)
    return r.stdout


sh("-m", "keyframe_mnemonics.train", "--experiment_name", a.task, "--seed", str(a.seed))
run = max(glob.glob(f"checkpoints/{a.task}_2*"), key=os.path.getmtime)
twin = f"checkpoints/{a.task}_19990101_000000"
shutil.rmtree(twin, ignore_errors=True)
shutil.copytree(run, twin, ignore=shutil.ignore_patterns("policy"))
sh(str(HERE / "policy_on_norepeat.py"), a.task, os.path.basename(twin), str(a.seed))
theirs = sh(f"rollout/{a.task}/eval_policy.py", "--policy_checkpoint", os.path.basename(run))
theirs = float(re.search(r"(?:Mean final MSE|Episode success rate|Copy success rate): ([\d.e-]+)", theirs).group(1))

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from common.helpers import set_seeds
from models import model_dict
from problems import problem_dict
from rules import RULES

cfg = yaml.safe_load(open(f"conf/{a.task}.yaml"))
selector = PPO.load(f"{run}/selector/{a.task}_selector.zip", device="cpu")
selector.policy.set_training_mode(False)


def load_policy(folder, action_dim):
    f = max(glob.glob(f"{folder}/policy/{a.task}_policy_*.pth"), key=lambda x: int(x.split("_")[-1][:-4]))
    kw = yaml.safe_load(open(f"{folder}/policy/config.yaml"))["policy"]["model_kwargs"]
    m = model_dict[a.task]["policy"](output_dim=action_dim, **kw)
    m.load_state_dict(torch.load(f, map_location="cpu", weights_only=False)["model_state_dict"])
    return m.eval()


def make_problem(seed, n):
    set_seeds(seed)
    pc = copy.deepcopy(cfg["problem"])
    pc.update(cfg.get("policy_problem_override", {}))
    pc.update(cfg.get("test_problem_override", {}))
    pc.update(use_current_obs=True, num_variations=n)
    p = problem_dict[a.task]["problem"](**pc)
    p.randomize_reset = False
    return p


def episodes(problem, spaced):
    """Observations, targets and priorities of each test episode. spaced: leave out episodes in which
    the same symbol comes twice in a row, because held frames make those two look like one."""
    n = 0
    for i in range(problem.num_variations):
        problem.reset_sidx(i)
        obs, target = [], []
        for t in range(problem.seq_len):
            obs.append(torch.as_tensor(problem.get_sample(t)).clone())
            target.append(torch.as_tensor(problem.get_target(t / problem.seq_len)).clone())
        pr = selector.predict(torch.stack(obs).numpy(), deterministic=True)[0][:, 0]
        if spaced and any(pr[t] >= .5 and pr[t - 1] >= .5 and torch.equal(obs[t], obs[t - 1]) for t in range(1, len(obs))):
            continue
        yield i, obs, target, pr
        n += 1
        if n == a.episodes:
            return


def roll(problem, policy, rule, obs, target, pr, hold):
    q = RULES[rule](maxsize=problem.buffer_size, use_current_obs=True)
    bufs, tg, owner, event, prev = [], [], {}, -1, None
    for o, g, p in zip(obs, target, pr):
        for _ in range(hold):
            v = o.clone()
            if p >= .5 and not (prev is not None and prev[0] >= .5 and torch.equal(prev[1], v) and hold > 1):
                event += 1
            prev = (p, v)
            owner[id(v)] = (event, v)
            q.push(v, float(p))
            bufs.append(q.get())
            tg.append(g)
    pred = torch.cat([policy.get_action(b) for b in torch.stack(bufs).split(4096)]).reshape(len(bufs), -1).float()
    tg = torch.stack(tg).reshape(len(bufs), -1).float()
    kept = len({owner[id(v)][0] for v, _ in q.queue.values()})
    if a.task == "add":
        err = float(((pred[-1] - tg[-1]) ** 2).mean())
        ok = abs(float(pred[-1, 0] - tg[-1, 0])) < .05
    else:
        err, ok = None, bool((pred.int() == tg.int()).all())
    return dict(success=bool(ok), sq_err=err, shown=event + 1, kept=kept, frames=len(bufs))


rows = []
problem = make_problem(42, a.episodes)
policies = {"released": load_policy(run, problem.action_dim), "norepeat": load_policy(twin, problem.action_dim)}
r = [roll(problem, policies["released"], "fifo", *e[1:], 1) for e in episodes(problem, False)]
mine = float(np.mean([x["sq_err"] if a.task == "add" else x["success"] for x in r]))
print(f"lab's own eval script {theirs}, this script {mine}")
rows.append(dict(task=a.task, seed=a.seed, check="own_eval", theirs=theirs, mine=mine))
for hold in a.holds:
    problem = make_problem(10_000 + a.seed, a.episodes * (20 if hold > 1 else 1))
    for i, obs, target, pr in episodes(problem, hold > 1):
        for rule, trained in [(x, "released") for x in RULES] + [("norepeat", "norepeat")]:
            rows.append(dict(task=a.task, seed=a.seed, hold=hold, episode=i, rule=rule, policy=trained,
                             pmin=float(min([p for p in pr if p >= .5], default=0)), pmax=float(pr.max()),
                             **roll(problem, policies[trained], rule, obs, target, pr, hold)))
out.write_text("".join(json.dumps(x) + "\n" for x in rows))
for hold in a.holds:
    for rule, trained in [(x, "released") for x in RULES] + [("norepeat", "norepeat")]:
        s = [x for x in rows if x.get("hold") == hold and x["rule"] == rule and x["policy"] == trained]
        print(f"hold {hold} {rule:9s} policy {trained:9s} n {len(s)} success {np.mean([x['success'] for x in s]):.3f} "
              f"shown {np.mean([x['shown'] for x in s]):.2f} kept {np.mean([x['kept'] for x in s]):.2f} "
              + (f"mse {np.mean([x['sq_err'] for x in s]):.2e}" if a.task == "add" else ""))
