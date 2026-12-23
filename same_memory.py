"""Is the memory the policy gets under `view` the same, step by step, as under a rule whose result is known?
Run it in the folder of the lab's code: python path/to/same_memory.py"""
import os, sys
import yaml, torch
R=os.path.dirname(os.path.abspath(__file__))
sys.path[:0]=[os.getcwd(),R]
from rules import RULES
from common.helpers import set_seeds
from problems import problem_dict
for task in ("tmaze","add","scattered_copy"):
    c=yaml.safe_load(open(f"conf/{task}.yaml")); pc=dict(c["problem"])
    for k in("policy_problem_override","test_problem_override"): pc.update(c.get(k,{}))
    pc.update(use_current_obs=True,num_variations=1000)
    set_seeds(7); P=problem_dict[task]["problem"](**pc); P.randomize_reset=False
    for hold,noise in((1,0),(5,0),(5,.01)):
        if noise and task=="scattered_copy": continue
        ref="fifo" if hold==1 else "change" if not noise else "copies"
        n=same=last=end=0; ex=None; i=-1
        while n<200:
            i+=1
            P.reset_sidx(i)
            o=[torch.as_tensor(P.get_sample(t)).clone() for t in range(P.seq_len)]
            if task=="scattered_copy": key=[int(x)<=8 or int(x)==18 for x in o]
            elif task=="add": key=[bool(x[1]>.5 or x[2]>.5) for x in o]
            else:
                key=[t in(0,len(o)-1) for t in range(len(o))]
            if hold>1 and any(key[t] and key[t-1] and torch.equal(o[t],o[t-1]) for t in range(1,len(o))): continue
            n+=1; g=torch.Generator().manual_seed(i)
            q={r:RULES[r](maxsize=P.buffer_size,use_current_obs=True) for r in(ref,"view")}
            ok=True
            for t in range(len(o)):
                for h in range(hold):
                    v=o[t].clone()
                    if noise: v=v.float()+noise*torch.randn(v.shape,generator=g)
                    for r in q: q[r].push(v,float(key[t]))
                    z=torch.equal(q[ref].get(),q["view"].get())
                    if not z and ex is None: ex=(i,t,h,q[ref].get().tolist()[:8],q["view"].get().tolist()[:8])
                    ok&=z
            same+=ok; last+=z
        print(task,"frames",len(o),"buffer",P.buffer_size,"hold",hold,"noise",noise,"| same as",ref,"at every step:",same,"/",n,"at the last step:",last,"" if same==n else ex,flush=True)
