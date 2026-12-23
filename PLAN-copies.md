# Second plan, written before its run (23 December 2026)

**Why.** The rule proposed in [PLAN.md](PLAN.md), `change`, has two faults, found in an outside review. On Scattered Copy two equal tokens can come directly after each other as two real cues; this happens in about 63% of the test episodes, and `change` stores only one of them, also when each frame is seen once. And it compares frames for exact equality, so the smallest sensor noise switches it off.

**The new rule, `copies`** (`CopiesFirst` in [rules.py](rules.py)). The released training queue, unchanged, until the memory is full. When it is full, stored copies of a frame go first, and from then on copies are not stored. A copy is a frame that differs from the one before it by at most 0.05 in every value. As long as the key frames fit into the memory, the rule is the released training queue.

**How it was chosen.** With an ideal selector it loses no key frame on Scattered Copy, once or held (200 episodes). Trial runs with seeds 900 and 901 on T-Maze and Add (run 51259747298): the same success as the training queue with frames seen once, in all three cases below, within one episode in 100.

**Runs.** The released training, unchanged, for `tmaze`, `add` and `scattered_copy`, with **new** training seeds 10-19. Same evaluation as before, and a third case:
1. each frame seen once;
2. each frame held for five steps;
3. each frame held for five steps, each with its own sensor noise (standard deviation 0.01; the selector sees the noisy frame too). T-Maze and Add only, because the frames of Scattered Copy are whole numbers.

**Compared with** the released training queue, and with the released inference queue used the way the lab's grid and robot code uses it: with a policy trained on its own buffers. The inference queue with the policy of the training queue is reported too.

**Judged by.** Success per training seed, exact two-sided sign-flip test over ten seeds, p < 0.05. The rule is worth proposing if
- with frames seen once it loses nothing against the training queue on any task (mean difference not below -1 point);
- with frames held it beats the training queue on all three tasks, and the inference queue with its own policy on Add and Scattered Copy, and does not lose to it on T-Maze (not below -1 point);
- with noise the same holds on T-Maze and Add.

**Expected.** All of this. On T-Maze the inference queue with its own policy reaches 100% too, because the maze can be solved with one cue in memory.

**Outcome (added 23 December 2026).** Not met. T-Maze and Add came out as expected. On Scattered Copy with frames held, `copies` has 1.2%, no better than the training queue, although all 20 key frames are in memory at the end; `change` has 100% there. Seen step by step, the memories of the two rules are the same during recall and differ only before: until the memory is full, `copies` shows the policy the same symbol up to five times, a memory it never saw in training, and an episode counts only if the policy is right at every step. The ideal-selector test looked at the memory at the end and missed this. The [third plan](PLAN-view.md) tests a rule without this fault.
