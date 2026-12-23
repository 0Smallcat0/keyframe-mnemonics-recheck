# When the memory is full, drop copies first: a queue rule for Keyframe Mnemonics

[Keyframe Mnemonics](https://github.com/prabinrath/keyframe-mnemonics) teaches a robot policy which camera frames to remember. In its synthetic tasks each cue is seen for one step. When every frame stays in view for five steps, as a camera would see it, success with the released training rule falls from 100% to 0.0% on T-Maze and from 75.7% to 3.2% on Add. One added step brings it back to 100% and 75.7%: when the memory is full, copies of a frame go first. Nothing is retrained, and as long as the key frames fit into the memory the rule is the released one.

![Success rate of the released memory rules and of the proposed rule, with each frame seen once and held for five steps](figure.png)

*Mean over ten training seeds; dots are single seeds. 100 test episodes per seed, the same for every rule.*

## Results

The method is from P. K. Rath, O. Patil and N. Gopalan, "Self-Supervised Keyframe Discovery for Horizon-Invariant Behavior Cloning" ([arXiv 2610.10857](https://arxiv.org/abs/2610.10857)). This is an independent run of its released training, unchanged at commit `375a460`, on the synthetic tasks. Each trained model is evaluated with the same weights under each memory rule.

| Memory rule | T-Maze, once | T-Maze, held | T-Maze, held, noise | Add, once | Add, held | Add, held, noise |
|---|---|---|---|---|---|---|
| Released training rule | 100% | 0.0% | 0.0% | 75.7% | 3.2% | 3.4% |
| Released inference rule, own policy | 100% | 100% | 100% | 13.0% | 13.0% | 10.7% |
| Released inference rule | 44.2% | 44.2% | 45.6% | 3.1% | 3.1% | 3.4% |
| Released inference rule, no-repeat test off | 100% | 100% | 100% | 75.7% | 10.3% | 10.2% |
| **Copies go first (`copies`)** | **100%** | **100%** | **99.6%** | **75.7%** | **75.7%** | **75.2%** |

"Own policy": trained on the buffers of the inference rule, as in the lab's grid and robot code. The other rows use the released policy.

- With frames held, `copies` beats the training rule on both tasks, with and without sensor noise (exact sign-flip test over ten seeds, p = 0.002 each).
- It beats the inference rule with its own policy on Add (p ≤ 0.012) and is level with it on T-Maze.
- With frames seen once it gives the same success as the training rule on every seed.
- Rules, seeds and test were [committed before this run](PLAN-copies.md).
- On the third task of the plan, Scattered Copy, `copies` **fails** with frames held: 1.2%, against 0% for the training rule and 100% for the earlier version `change`. With frames seen once it has 100%, like the training rule. The cause is named in the [plan](PLAN-copies.md), and a rule without this fault is being tested with new seeds ([third plan](PLAN-view.md)).
- T-Maze has one cue; its other key frame, the junction, is in view at the decision. So there the inference rule is as good. Add needs every key frame.
- On Add, three of the ten seeds did not learn the task (15%, 18%, 24%). They stay in all averages.
- The evaluation here gives the same number as the lab's own evaluation script for all 20 models (largest difference 5e-7).

## Why cues are lost

The selector gives each frame a priority from 0 to 1. After training, all key frames of an episode mostly get nearly the same value.

- **Training rule** (`TrainingPriorityQueue`, used by the synthetic scripts for training and evaluation): when the memory is full, the oldest of the lowest frames goes. Copies of a cue that stays in view push out the earlier cues.
- **Inference rule** (`InferencePriorityQueue`, used by the grid and robot scripts): a frame is refused when its priority is within 0.05 of the last one that passed this test. This stops copies, but a second, different key frame with the same priority is refused too. The paper reports that both rules do equally well on the synthetic tasks; that holds with each frame seen once and this test switched off.

## The rule

`copies` is the released training rule until the memory is full. Then stored copies go first, and from then on copies are not stored. A copy is a frame that differs from the one before it by at most 0.05 in every value. The code is `CopiesFirst` in [rules.py](rules.py).

An earlier version, `change`, refused every copy from the start. It was dropped: two equal cues can come directly after each other, as in most episodes of Scattered Copy, and it stores only one of them. It also compared frames for exact equality, so the smallest sensor noise switched it off (Add: 10.2% with noise).

## Limits

- Synthetic tasks only. Holding frames for five steps and the sensor noise are additions of this test and not part of the paper. The robot tasks were not run.
- Once copies have filled the memory, the same cue shown twice in a row counts as one cue. Test episodes where this happens are left out when frames are held, because the two cannot be told apart.
- Camera images need another distance than the largest difference of a value, for example a distance between image features.

## Plans and run

The [first plan](PLAN.md) (seeds 0-9) tested `change`; the [second plan](PLAN-copies.md) (new seeds 10-19) tests `copies`. Both were committed before their runs. All numbers above are from the second run; `python stats.py` prints both.

Python 3.10, no GPU. The [workflow](.github/workflows/run.yml) holds the exact versions.

```
pip install torch==2.7.1 "numpy<2.3" pyyaml h5py tqdm stable-baselines3==2.7.1 gymnasium wandb matplotlib
git clone https://github.com/prabinrath/keyframe-mnemonics km && git -C km checkout 375a460
python run_seed.py --lab km --task add --seed 10 --out add-10.jsonl
python stats.py      # tables from results/
python figure.py
```

`results/` holds one line per episode and rule.

## Credit and license

Method, tasks and training code: P. K. Rath, O. Patil and N. Gopalan. The rules here extend their queue classes, so this repository uses their license, [CC BY-NC-SA 4.0](LICENSE).
