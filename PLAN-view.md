# Third plan, written before its run (23 December 2026)

**Why.** `copies` failed on Scattered Copy with frames held (outcome in [PLAN-copies.md](PLAN-copies.md)): the policy sees repeated copies of a frame before the memory is full. `change` does not have this fault, but it loses a key frame when two equal ones follow each other, and sensor noise switches it off.

**The new rule, `view`** (`CountViews` in [rules.py](rules.py)). It is `copies` with one more step: as long as every frame so far has stayed in view for more than one step, the policy does not get to see the stored copies. The first frame that is in view for one step only shows that the frames are not held; from then on the copies are visible, as in the released training queue.

**What is known before the run.** With an ideal selector, 200 episodes per case ([same_memory.py](same_memory.py)), the memory the policy gets was compared step by step with that of a rule whose result is known. Frames seen once: the same as the released training queue at every step on all three tasks. Frames held: the same as `change` at every step on all three tasks. With noise: the same as `copies` at the last step of every episode.

**Runs.** The released training, unchanged, for `tmaze`, `add` and `scattered_copy`, with **new** training seeds 20-29. Same three cases, same evaluation and same rules as in the second plan, with `view` added. New for Scattered Copy: `answers`, whether all symbols to be given back are right, whatever the policy does at the other steps. It tests the explanation above and is not used to judge `view`.

**Judged by.** The same criteria as in the second plan, now for `view`: success per training seed, exact two-sided sign-flip test over ten seeds, p < 0.05;
- with frames seen once it loses nothing against the training queue on any task (mean difference not below -1 point);
- with frames held it beats the training queue on all three tasks, and the inference queue with its own policy on Add and Scattered Copy, and does not lose to it on T-Maze (not below -1 point);
- with noise the same holds on T-Maze and Add.

**Expected.** All of this. For `copies` on Scattered Copy with frames held: `success` near 0, `answers` near 100%.
