# Plan, written before the main run

**Question.** Keyframe Mnemonics keeps a frame when the selector gives it a priority of at least 0.5. When the memory is full or frames repeat, a queue rule decides what stays. Do the released rules keep one copy of every key frame?

**What the code shows (commit `375a460`).**
- `InferencePriorityQueue` (used by the grid and robot evaluation scripts) refuses a frame whose priority is within 0.05 of the last accepted one. If the selector gives every key frame the priority 1.0, the second different key frame is refused as well.
- `TrainingPriorityQueue` (used by the synthetic training and evaluation scripts) replaces the oldest of the lowest frames. If one key frame stays in view for several steps, its copies push out the earlier key frames.

**Two small changes tested.** Both keep the no-repeat test but forget the last accepted priority when the repeat is over:
- `gap`: after a frame the selector does not want.
- `change`: when a frame differs from the frame before it.

**Runs.** The released three-stage training, unchanged, for `tmaze`, `add` and `scattered_copy`, training seeds 0-9. Each trained model is then evaluated with the same weights under five rules: `fifo` (released training queue), `norepeat` (released inference queue), `lifo` (released inference queue with the no-repeat test off), `gap`, `change`. As a control the final policy is also retrained on buffers filled by `norepeat`, so that this rule is not judged with a policy that never saw such buffers.

**Test episodes.** 100 per training seed, the same for all rules, at the long horizons of the released configuration:
1. as released, each frame seen once;
2. each frame seen five times in a row, as with a camera that watches a cue for a moment. Episodes in which the same symbol comes twice in a row are left out here, because held frames make the two look like one.

**Success.** T-Maze and Scattered-Copy: every action of the episode is right. Add: the final answer is within 0.05; the mean squared error of the paper is reported too.

**Judged by.** Success per training seed, so ten pairs per task. The change is worth proposing if, with frames held, `change` beats both released rules on at least two of the three tasks (exact sign-flip test over the ten seeds, p < 0.05), and with frames seen once it loses nothing against `fifo` on any task (mean difference not below -1 point).

**Expected.** From trial runs with seeds 900 and 901 on `tmaze` and `add`: `fifo` near 100% with frames seen once and near 0% with frames held; `norepeat` keeps one key frame in both cases; `change` equal to `fifo` with frames seen once, and the same with frames held. Some seeds will not learn the task well (901 did not on `add`); they stay in the results.

**Outcome (added 23 December 2026).** Not proposed. `change` has the two faults described in the [second plan](PLAN-copies.md), which tests its successor `copies`.
