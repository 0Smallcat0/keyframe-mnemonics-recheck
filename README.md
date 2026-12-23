# Which key frames stay in memory? Queue rules for Keyframe Mnemonics

[Keyframe Mnemonics](https://github.com/prabinrath/keyframe-mnemonics) teaches a robot policy which camera frames to remember. When a cue stays in view for five steps instead of one, success with the released training rule falls from 100% to 0.0% on T-Maze and from 78.5% to 3.7% on Add. The released inference rule gives 55.0% and 7.6% in both cases. A change of a few lines to the inference rule gives 100% and 78.5% in both cases. Nothing is retrained.

![Success rate of the released memory rules and of the proposed change, with each frame seen once and five times](figure.png)

*Mean over ten training seeds; dots are single seeds. 100 test episodes per seed, the same for every rule.*

## Results

The method is from P. K. Rath, O. Patil and N. Gopalan, "Self-Supervised Keyframe Discovery for Horizon-Invariant Behavior Cloning" ([arXiv 2610.10857](https://arxiv.org/abs/2610.10857)). This is an independent run of its released training, unchanged at commit `375a460`, on the synthetic tasks. Each trained model is evaluated with the same weights under each memory rule.

| Memory rule | T-Maze, frames once | T-Maze, held 5 steps | Add, frames once | Add, held 5 steps |
|---|---|---|---|---|
| Released training rule (`TrainingPriorityQueue`) | 100% | 0.0% | 78.5% | 3.7% |
| Released inference rule (`InferencePriorityQueue`) | 55.0% | 55.0% | 7.6% | 7.6% |
| Same, policy retrained on its buffers | 100% | 100% | 17.1% | 17.1% |
| Inference rule, no-repeat test off | 100% | 100% | 78.5% | 7.7% |
| Forget after an unwanted frame (`gap`) | 100% | 100% | 68.6% | 68.6% |
| **Forget when the frame changes (`change`)** | **100%** | **100%** | **78.5%** | **78.5%** |

- With frames held, `change` beats both released rules on both tasks (exact sign-flip test over ten seeds: p = 0.002 against the training rule on both tasks and against the inference rule on Add, p = 0.016 against it on T-Maze). With frames seen once it gives the same success as the training rule on every seed.
- The questions, rules, seeds and test were [committed before this run](PLAN.md). The third task of the plan, Scattered Copy, is still running and will be added here, whatever it shows.
- On Add, four of the ten seeds did not learn the task fully (22%, 34%, 44%, 85%). They stay in all averages.
- T-Maze can be solved with one of its two cues in memory if the policy is trained that way. Add cannot.
- The evaluation here gives the same number as the lab's own evaluation script for all 20 models (largest difference 5e-7).

## Why cues are lost

The selector gives each frame a priority from 0 to 1. After training, the key frames of one episode mostly get the same value: in 95% of the test episodes all of them are above 0.95.

- **Training rule:** when the memory is full, the oldest of the lowest frames goes. Copies of a cue that stays in view push out the earlier cues.
- **Inference rule:** a frame is refused when its priority is within 0.05 of the last accepted one. This stops copies, but a second, different cue with the same priority is refused too.

## The change

`change` keeps the no-repeat test and forgets the last accepted priority as soon as a frame differs from the one before it. A copy is still refused, a new cue is stored. The code is in [rules.py](rules.py).

## Limits

- Synthetic tasks only. Holding frames for five steps is an addition of this test and not part of the paper. The robot tasks were not run.
- `change` compares frames for exact equality. Camera images would need a distance threshold. `gap` needs no comparison, but loses a cue that directly follows another one.
- Test episodes with the same symbol twice in a row are left out when frames are held, because the two would look like one.

## Run it

Python 3.10, no GPU. The [workflow](.github/workflows/run.yml) holds the exact versions.

```
git clone https://github.com/prabinrath/keyframe-mnemonics km && git -C km checkout 375a460
python run_seed.py --lab km --task add --seed 0 --out add-0.jsonl
python stats.py      # tables from results/
python figure.py
```

`results/` holds one line per episode and rule.

## Credit and license

Method, tasks and training code: P. K. Rath, O. Patil and N. Gopalan. The rules here extend their queue classes, so this repository uses their license, [CC BY-NC-SA 4.0](LICENSE).
