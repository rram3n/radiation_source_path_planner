# Radiation Source Estimation and Seeking Robot in Python

# Description

This repository is a Python implementation of the radiation source estimation and seeking robot. Prior to implementing the project in ROS2, the algorithm's functionalities are tested in Python first. For a more detailed description of this project, please visit [my uom_intern_testbot repo](https://github.com/rram3n/uom_intern_testbot).

# RL Source Seeker

A reinforcement learning policy that finds a radiation source whose location is unknown. Instead of estimating one source position and planning a path to it, the policy looks at the whole belief map and chooses the next move. Because there is no single goal point, an estimate that falls inside an obstacle is no longer a problem.

## Files

| File | Purpose |
|---|---|
| `rl_seeker_core.py` | Shared code: maps, environment, belief filter, all methods, model loading, GIFs |
| `rl_seeker_train.py` | Train a policy |
| `rl_seeker_evaluate.py` | Compare methods over many random episodes |
| `rl_seeker_single.py` | Run chosen methods on one fixed start and goal |
| `rl_seeker_slam.py` | Same search on an unknown map, built from lidar as the robot moves |
| `requirements.txt` | Package versions used (Python 3.11) |
| `models/small_sc02_s0.zip`, `small_sc02_s1.zip` | Pretrained small-map policies, with their config, training log and progress plot |
| `results/test_sc02_s*_lb3_h095/` | Final test of those models against A* (summary, per-episode CSV, example GIFs) |
| `maze.txt` | ROS map (216x216 at 0.05 m, row 0 = bottom, 1 = obstacle) |
| `small_maze.txt` | 20x20 test maze, same format |

## How it works

Every step the robot moves one cell, takes a radiation reading, updates its belief and picks the next move.

| Part | Implementation |
|---|---|
| Map | `maze.txt` (ROS `/map`, 216x216 at 0.05 m) downsampled to 54x54 at 0.2 m. A coarse cell is an obstacle if any fine cell in it is. `small_maze.txt` (20x20 test maze, same format) is used at 0.5 m per cell |
| Sensor | Gamma model (default): `lambda = S * eff * A * dt / (4 pi (d^2 + h^2)) * exp(-mu L) + B * dt`, reading `z ~ Poisson(lambda)`. Inverse square and Poisson counts as in Proctor et al. 2021; `L` is the wall thickness on the straight line source to detector, ray cast on the full-resolution map (as in Bandstra et al. 2021). Defaults: S = 3e5 gammas/s (about a 10 uCi Cs-137 source, assumption), A = 4 pi cm^2, eff = 1, B = 5 cps (low end of typical background), dt = 1 s, h = 0.3 m, mu = 0.2 /cm (assumed concrete-like walls). `--attenuation binary` blocks the signal without line of sight (Proctor); `none` makes walls transparent. `--sensor legacy` is the model of small_v2 to small_v4 (`20/(d^2+0.09) + 2` counts, walls transparent) |
| Belief | Grid Bayes filter over all reachable free cells. Each reading adds the Poisson log-likelihood `z log(lambda) - lambda` to every candidate cell, so all past readings are kept |
| Observation | Robot-centred 27x27 view at two scales: a local crop at full resolution and a coarse view covering the whole map. 6 channels: occupancy, belief, visited cells (local and coarse). From v6 the visited channels hold visit counts, `min(visits, 4) / 4`, so the policy can see a loop; older models used 0/1 |
| Action | 8 moves (straight and diagonal). Moves into walls and diagonal corner cutting are masked |
| Reward | v6 default: `-0.1` per step (`-0.14` diagonal) + potential-based shaping on the true path distance to the source + `10` for reaching the source (within the success radius) + `-0.05` for entering a cell on its third or later visit. The information-gain and belief-approach terms are still available but off by default (see Training) |
| Episode | Random source and start every episode, maximum 300 steps |
| Algorithm | `MaskablePPO` (sb3-contrib) with a small CNN. Curriculum: starts begin close to the source and reach full distance after 30% of training. Learning rate and entropy bonus decay linearly over training |

### Methods compared

All methods run in the same environment with the same seeds and the same belief filter. Only the decision rule changes.

| Method | Decision rule |
|---|---|
| `rl` | Trained policy. With `--loop-break K` it takes its best move unless that move re-enters a cell already visited K times, in which case it samples a move from the policy. With `--handoff P` the policy searches until the most likely cell has probability above P, then A* drives there (0.95 is the setting used) |
| `astar` | A* to the most likely cell (mode). If the mode can't be used (in an obstacle, unreachable, or the robot is on it), A* to the belief mean. If neither can be used, follow the last planned path, else wait and measure again |
| `astar_slam` | Unknown map (SLAM mode): A* on the map built so far, unknown cells assumed passable, replanned every step, to the belief mode (mean / old path as fallbacks) |

Infotaxis and the oracle were removed. Every GIF now draws the ideal path instead: the shortest path from the start to the true source (green dashed line), computed from the true map.

Every episode also records the shortest possible path: from the start to the nearest cell within the success radius of the true source. `ratio = path length / shortest path`, so 1.00 is ideal and 3.00 means the method drove three times further than necessary.

### Final result on the small map (v6h + step cost 0.2 + hand-off 0.95)

Two training seeds (`small_sc02_s0/s1`), each trained from scratch with the three-stage recipe below (2M steps), evaluated with `--loop-break 3 --handoff 0.95` on 500 test episodes each (seeds `300000`, never used for tuning). All episodes, failures included; difference to `astar` with 95% bootstrap CI:

| Model | Success % | SPL (astar 0.511) | SPL vs astar | Steps (astar 28.8) | Steps vs astar |
|---|---|---|---|---|---|
| `small_sc02_s0` | 100.0 | 0.538 | +0.027 [+0.004, +0.051] | 25.4 | -3.3 [-5.2, -1.4] |
| `small_sc02_s1` | 100.0 | 0.543 | +0.032 [+0.011, +0.054] | 26.1 | -2.6 [-4.3, -0.9] |
| all 1000 episodes | 100.0 | 0.541 | +0.030 [+0.014, +0.046] | 25.8 | -3.0 [-4.3, -1.7] |

Examples (`small_sc02_s0`, same test episodes for both methods):

| Episode | RL policy | A* |
|---|---|---|
| 13 (RL 9 steps, A* 33, shortest 5) | ![RL policy, test episode 13](results/test_sc02_s0_lb3_h095/rl_small_sc02_s0_ep13.gif) | ![A*, test episode 13](results/test_sc02_s0_lb3_h095/astar_ep13.gif) |
| 182 (RL 29 steps, A* 66, shortest 19) | ![RL policy, test episode 182](results/test_sc02_s0_lb3_h095/rl_small_sc02_s0_ep182.gif) | ![A*, test episode 182](results/test_sc02_s0_lb3_h095/astar_ep182.gif) |

More examples (5 test episodes per seed, both methods) are in `results/test_sc02_s*_lb3_h095/`.

The hand-off drives 4% of the steps (A* takes over in about 75% of episodes, for the last few cells); the policy drives the other 96%.

Training (seed 0; repeat with `--seed 1` and the matching names). Each stage starts from the model of the previous one:

| Stage | Model | Steps | Change | Why |
|---|---|---|---|---|
| 1 | `small_v6_s0` | 1M | `--revisit-penalty 0.05 --revisit-from 3` | Learn to search without looping |
| 2 | `small_v6h_s0` | +500k | `--hard-replay 0.3 --lr 1e-4 --lr-final 1e-5` | Replay failed episodes (corner pockets) at a small learning rate |
| 3 | `small_sc02_s0` | +500k | `--step-cost 0.2` | Shorter paths once it succeeds reliably |

```
python rl_seeker_train.py --map small --envs 8 --seed 0 --steps 1000000 --revisit-penalty 0.05 --revisit-from 3 --name small_v6_s0
python rl_seeker_train.py --map small --envs 8 --seed 0 --from small_v6_s0 --steps 500000 --revisit-penalty 0.05 --revisit-from 3 --hard-replay 0.3 --lr 1e-4 --lr-final 1e-5 --name small_v6h_s0
python rl_seeker_train.py --map small --envs 8 --seed 0 --from small_v6h_s0 --steps 500000 --revisit-penalty 0.05 --revisit-from 3 --hard-replay 0.3 --lr 1e-4 --lr-final 1e-5 --step-cost 0.2 --name small_sc02_s0
```

Options are not taken from the parent model, so each stage repeats them. `--from` copies the parent model and its training log, so `models/small_sc02_s0_progress.png` shows all 2M steps with the stages marked. One seed takes about 4.5 h with 8 environments (2.2 h for stage 1, 1.1 h for each fine-tune).

![Training progress of small_sc02_s0](models/small_sc02_s0_progress.png)

Evaluation:

```
for %s in (0 1) do python rl_seeker_evaluate.py --model small_sc02_s%s --methods rl astar --loop-break 3 --handoff 0.95 --episodes 500 --seed-base 300000 --gif 5 --out test_sc02_s%s_lb3_h095
```

The episode reward drops at 1.5M steps in the training plots because the step cost doubles there, not because the policy got worse. Episode length rises a little at 1M steps because the hard-episode replay starts there.

### v6 results on the small map (gamma sensor, success = standing on the source cell, 0.2 m)

Tuning runs that led to the final recipe. These models were trained before the final retrain and are not included.

Recipe (v6h): 1M steps with the v6 defaults plus `--revisit-penalty 0.05 --revisit-from 3`, then a 500k-step fine-tune of a copy with hard-episode replay:

```
python rl_seeker_train.py --map small --steps 1000000 --seed 0 --revisit-penalty 0.05 --revisit-from 3 --name small_v6_s0
python rl_seeker_train.py --map small --name small_v6h_s0 --from small_v6_s0 --steps 500000 --hard-replay 0.3 --revisit-penalty 0.05 --revisit-from 3 --lr 1e-4 --lr-final 1e-5
python rl_seeker_evaluate.py --model small_v6h_s0 --methods rl astar --loop-break 3 --episodes 500 --seed-base 300000 --out test_v6h_s0_loopbreak3
```

`small_v6h_s0`, 500 episodes on the held-out seeds `200000` (all episodes, failures included; difference to `astar` with 95% CI):

| Method | Success % | SPL | Steps | Steps vs astar |
|---|---|---|---|---|
| astar | 100.0 | 0.498 | 30.1 | |
| rl, deterministic | 97.8 | 0.531 | 31.2 | +1.1 [-2.6, +5.0] |
| rl, `--stochastic` | 100.0 | 0.510 | 27.1 | -3.0 [-4.9, -1.1] |
| rl, `--loop-break 3` | **100.0** | **0.539** | **25.6** | **-4.5 [-6.3, -2.8]** |

Step cost (seed 1, 500 episodes on the tuning seeds `100000`, `--loop-break 3`, each a 500k-step fine-tune of `small_v6h_s1` with the v6h options):

| Model | Step cost | Success % | SPL | Steps | Steps vs astar |
|---|---|---|---|---|---|
| `small_v6h_s1` (parent) | 0.1 | 99.8 | 0.494 | 26.4 | -3.7 [-5.9, -1.6] |
| `small_sc01_s1` | 0.1 | 99.6 | 0.506 | 27.4 | -2.7 [-5.3, +0.1] |
| `small_sc02_s1` | 0.2 | 99.8 | 0.516 | 25.9 | -4.3 [-6.5, -2.1] |
| astar | | 100.0 | 0.484 | 30.1 | |

`--step-cost 0.2` raises SPL over its parent by +0.023 [+0.007, +0.038]; more training at 0.1 does not. All three fail the same episode (105, source at (12, 14)): the belief is certain of the source by step 25, but the policy never steps into that corner pocket against the diagonal wall and wanders off.

With the hand-off (`--loop-break 3 --handoff P`, same episodes):

| Model | Hand-off | Success % | SPL | Steps | Steps vs astar |
|---|---|---|---|---|---|
| `small_v6h_s1` | 0.5 | 100.0 | 0.517 | 25.0 | -5.1 [-6.9, -3.3] |
| `small_sc01_s1` | 0.5 | 100.0 | 0.525 | 25.2 | -4.9 [-6.8, -3.1] |
| `small_sc02_s1` | 0.9 | 100.0 | 0.529 | 24.6 | -5.6 [-7.3, -3.9] |
| `small_sc02_s1` | 0.5 | 100.0 | 0.539 | 24.2 | -5.9 [-7.6, -4.2] |
| `small_sc02_s1` | **0.95** | **100.0** | **0.528** | **24.6** | **-5.5 [-7.3, -3.8]** |

The hand-off is set to 0.95 (switch to A* only when the most likely cell holds more than 95% of the belief). Report final numbers on the test seeds `300000`.

Before the hard-replay fine-tune (`small_v6_s0`, same episodes): 96.6% deterministic, 99.2% with `--loop-break 3`. The failures were sources the belief had already found but the policy could not reach (behind the diagonal wall, top-right pocket). These held-out failures were used to design the fix, so final results are reported on the fresh test seeds `300000`.

### Older results on the small map (legacy sensor, success within 0.5 m, 200 episodes)

| Method | Success % | Steps | Path (m) | Shortest (m) | Ratio |
|---|---|---|---|---|---|
| rl, 400k steps, deterministic | 88.0 | 40.7 | 20.35 | 5.73 | 3.81 |
| rl, 400k steps, `--stochastic` | 99.0 | 48.3 | 25.11 | 5.84 | 4.66 |
| astar | 100.0 | 29.9 | 16.73 | 5.81 | 3.11 |
| oracle | 100.0 | 9.9 | 5.81 | 5.81 | 1.00 |

### Baselines on the ROS map (100 episodes, RL not trained yet)

| Method | Success % | Steps | Path (m) | Shortest (m) | Ratio |
|---|---|---|---|---|---|
| astar | 100.0 | 59.6 | 13.31 | 5.97 | 2.24 |
| oracle | 100.0 | 25.3 | 5.97 | 5.97 | 1.00 |

Results above use the legacy sensor. On the gamma sensor (small map, 200 episodes): astar 100% / ratio 2.96, infotaxis 97.0% / 3.46, oracle 1.00, and small_v4 (trained on legacy) drops to 83.5% / 3.07. On the ROS map (100 episodes): astar 100% / 2.91.

In these older tables steps, path, shortest and ratio are averaged over each method's own successful runs, so a method that fails more often is averaged over easier episodes and looks better than it is. Use the SPL and paired tables of `rl_seeker_evaluate.py` instead (see Evaluation). With the grid filter the mode is always a free, reachable cell, so `astar` rarely needs the mean. Planning to the mean only (the old approach) succeeded in about 64% of episodes on both maps, because the arc-shaped belief puts the mean where the source cannot be.

## How start and goal positions are chosen

| Where | Source (goal) | Start |
|---|---|---|
| Training | Random free, reachable cell (uniform) | Random reachable cell at least 1.5 m from the source. The curriculum limits the maximum distance at first (1.5 m + a growing fraction of the map), reaching the full map after 30% of training |
| Evaluation | Same rule, full distance range. Episode `i` uses seed `100000 + i`, so every method and model gets the same start, source and sensor noise | Same |
| Single run | `--goal X Y` | `--start X Y` |

Training environments are seeded `0..n_envs-1` once, then keep drawing new random positions every episode, so a policy sees many thousands of different start/source pairs.

## Installation

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training (`rl_seeker_train.py`)

| Command | What it does |
|---|---|
| `python rl_seeker_train.py --name ros_v1` | Train on the ROS map (2M steps), save as `models/ros_v1.zip` |
| `python rl_seeker_train.py --map small --steps 400000 --name small_v2` | Train on the 20x20 maze (minutes) |
| `python rl_seeker_train.py --name ros_v1 --steps 1000000 --resume` | Continue `ros_v1` from its newest save or checkpoint |
| `python rl_seeker_train.py --list` | List trained models (map, training steps, training time) |
| `python rl_seeker_train.py --plot small_v2 small_v3` | Plot training curves of one model, or overlay several |

| Option | Default | Meaning |
|---|---|---|
| `--map ros/small` | `ros` | Map to train on |
| `--name` | `rl_source_seeker_<map>` | Model name, saved as `models/<name>.zip` |
| `--steps` | `2000000` | Training timesteps |
| `--envs` | min(8, CPUs) | Parallel environments |
| `--curriculum` | `0.3` | Fraction of training used to ramp the start distance |
| `--resume` | off | Continue from the newest saved model or checkpoint |
| `--downsample` | ros 4, small 1 | Map file cells per grid cell |
| `--sensor gamma/legacy` | gamma | Sensor model. Also `--source-gps`, `--background-cps`, `--wall-mu`, `--attenuation exp/binary/none` |
| `--max-steps` | `300` | Episode length limit |
| `--verbose` | off | Also print the full SB3 table every rollout |
| `--success-radius` | `0.2` | Metres from the source (cell centre to cell centre) that count as found. 0.2 m means standing on the source cell on the small map (0.5 m cells) and on it or a straight neighbour on the ROS map (0.2 m cells). Models trained before this option used 0.5 m and are evaluated with 0.5 m unless overridden |

Reward options (`--step-cost 0.1`, `--info-weight 0`, `--success-bonus 10`, `--revisit-penalty 0`, `--revisit-from 2`, `--approach-weight 0`), plus `--true-distance-weight` (default 1): potential-based shaping `w (gamma Phi(s') - Phi(s))` with `Phi = -true path distance to the source [m]` (Ng et al. 1999; distance as in Proctor et al. 2021). It uses the true source position, which is allowed because the reward is only used in training; the policy never sees it. `--revisit-from 3` applies `--revisit-penalty` only from a cell's third visit, so normal backtracking is not punished (a penalty on every revisit stopped learning in v3/v4b). Observation options: `--visit-channel count` (default) or `binary`, `--visit-cap 4`. `--hard-replay 0.3` (training only) stores start/source pairs that failed, or were solved with a path longer than `--hard-ratio 4` x the shortest path, and replays one at 30% of resets until it is solved efficiently. With `--resume`, `--lr` and `--lr-final` set the learning-rate schedule of the resumed run. PPO options (`--lr 3e-4` decaying to `--lr-final 3e-5`, `--n-steps 256`, `--batch-size 512`, `--n-epochs 10`, `--gamma 0.99`, `--ent-coef 0.01` decaying to `--ent-final 0`) are saved in `models/<name>_config.json`. `--approach-weight` rewards each metre a move shortens the belief-weighted path distance to the source (measured with the current belief for both positions, so belief jumps after a reading add no noise); it builds a path-distance table once (about 30 s on the ROS map, cached in `models/cache/`).

Training prints one line per rollout: `[step/total %] success ep_len reward steps/s elapsed ETA`, logs the same to `models/<name>_progress.csv`, and saves a plot of success rate, episode length and reward to `models/<name>_progress.png` when training ends (also after Ctrl+C).

Defaults are the v6 settings (see the v6 results above). The table below is the earlier v2 to v4 tuning (legacy sensor, 500k steps, 8 envs, 200 episodes each on the tuning seeds `100000` / held-out seeds `200000`). v4 behaviour: `--approach-weight 1 --info-weight 1 --true-distance-weight 0 --visit-channel binary --n-epochs 4 --lr-final 3e-4 --ent-final 0.01`:

| Model | Reward change from v2 | Success % | Path ratio | Approach steps | Revisits |
|---|---|---|---|---|---|
| small_v2 | none | 89.0 / 89.0 | 3.94 / 3.50 | 18.3 / 15.2 | 42.6 / 40.4 |
| small_v3 | noisy approach reward + revisit penalty 0.05 + curriculum 0.5 | 6.5 / 7.0 | | | 266 / 264 |
| v4b | move-only approach reward + revisit penalty 0.05 | 5.5 / - | | | 268 |
| v4a | move-only approach reward | 91.0 / 92.5 | 3.43 / 3.85 | 9.8 / 12.0 | 30.5 / 30.0 |
| **small_v4** (v4a settings, `--seed 1`) | move-only approach reward | **96.0 / 94.5** | **3.52 / 2.92** | **10.2 / 8.3** | **18.6 / 18.5** |
| astar | (baseline) | 100 / 100 | 3.11 / 3.05 | 8.2 / 9.3 | 5.7 / 6.1 |

Episode rewards of runs with different reward settings are on different scales, so compare runs on success rate and episode length, and on `rl_seeker_evaluate.py` results. RL results vary between seeds, so confirm a promising setting with a second `--seed`.

`Ctrl+C` saves the current model. Checkpoints are saved every 100k steps.

## Evaluation over many episodes (`rl_seeker_evaluate.py`)

Each episode is one full search: a random start and source are chosen, and the robot moves, measures and updates its belief until it is within the success radius of the source (success) or 300 steps pass. Episode `i` uses the same start, source and sensor noise for every method, so the comparison is fair and repeatable.

| Command | What it does |
|---|---|
| `python rl_seeker_evaluate.py --model ros_v1 --gif 2` | All methods, 200 episodes, GIFs of 2 random episodes (same episodes for every method) |
| `python rl_seeker_evaluate.py --model small_sc02_s0` | Included small-map model vs all baselines (map taken from the model) |
| `python rl_seeker_evaluate.py --model ros_v1 --methods rl --stochastic` | Only RL, sampling actions (avoids loops) |
| `python rl_seeker_evaluate.py --methods astar --out baselines` | Baselines only, no model needed, saved in `results/baselines/` |

| Option | Default | Meaning |
|---|---|---|
| `--model` | `rl_source_seeker_<map>` | Model name in `models/` or a path to a `.zip` |
| `--map ros/small` | the model's map, else `ros` | Map to evaluate on |
| `--episodes` | `200` | Episodes per method |
| `--methods` | `rl astar` (`rl astar_slam` in SLAM mode) | Without `--methods`, RL is skipped with a warning if the model does not exist |
| `--gif N` | `3` | GIFs of N random episodes, picked with a fixed seed so they are the same episodes for every method and model (for the same `--episodes`). `--gif 0` for none |
| `--out NAME` | date_time name | Output folder inside `results/` |
| `--stochastic` | off | Sample RL actions instead of taking the best one |
| `--loop-break K` | `0` (off) | `rl`: take the best move, but sample a move from the policy when the best one would re-enter a cell already visited K times |
| `--success-radius` | the model's own, else `0.2` | Override the success radius |
| `--sensor` ... | the model's own sensor, else gamma | Same sensor options as training. A model is evaluated on the sensor it was trained on unless you override it (e.g. `--sensor gamma` to test a legacy model on the new physics) |
| `--seed-base` | `100000` | Episode i uses seed `seed_base + i`. Tune on the default, report final results on another value (e.g. `200000`) |

## Single start and goal (`rl_seeker_single.py`)

| Command | What it does |
|---|---|
| `python rl_seeker_single.py --start 5 5 --goal 40 30 --gif` | All methods on the ROS map from cell (5, 5) to a source at (40, 30), save GIFs |
| `python rl_seeker_single.py --map small --start 0 0 --goal 15 11 --methods rl astar --gif --path` | Chosen methods on the small map, print the visited cells |
| `python rl_seeker_single.py --model ros_v1 --start 5 5 --goal 40 30 --methods rl --stochastic --runs 20` | Same start and goal 20 times with different sensor noise |

Positions are cells `(x, y)` with the origin at the bottom left: 54x54 cells of 0.2 m on the ROS map (a `maze.txt` cell divided by 4), 20x20 cells of 0.5 m on the small map. A start or goal inside an obstacle gives an error with the nearest usable cell.

Extra options: `--model`, `--stochastic`, `--seed` (sensor noise), `--runs N`, `--gif`, `--path`, `--out NAME`.

## Output files

| File | Content |
|---|---|
| `models/<name>.zip` | Trained model |
| `models/<name>_config.json` | All settings: map checksum, downsample, observation shape, sensor, reward weights and approach formula, PPO values, seed and the exact training command. Models without a `sensor` entry (small_v2 to small_v4) used the legacy sensor |
| `models/checkpoints/` | Checkpoint every 100k steps |

Every evaluation or single run gets its own folder in `results/`:

| Run | Folder | Contents |
|---|---|---|
| Evaluation | `results/<date_time>_eval_<map>[_<model>]/` | `results.csv`, `summary.txt`, `run_info.json` (options, model, GIF episodes), `<method>_ep<i>.gif` |

The evaluation summary has three tables. The first averages each method over its own successful runs, so a method with a lower success rate is averaged over different (usually easier) episodes. The second, **Paired**, uses only the episodes every method solved. The third, **All episodes vs astar**, is the one to report: success rate, SPL (success weighted by path length, Anderson et al. 2018; a failure scores 0) and steps over every episode (a failure counts as the full 300 steps), each as a difference to `astar` with a 95% bootstrap confidence interval. A difference is significant when its interval does not contain 0. `opt st` and `opt m` are the moves and metres of the shortest path on the true map (the ideal path in the GIFs); `shorter than` is the % of paired episodes where a method's path was shorter than the other's; `fewer steps` is the % of episodes where a method needed fewer steps than `astar`.
| Single | `results/<date_time>_single_<map>_s<x>-<y>_g<x>-<y>/` | `results.csv`, `summary.txt`, `<method>.gif` |

`--out NAME` replaces the date_time name with `results/NAME/`.

Every GIF (evaluation and single run) has four panels that move together, one frame per step:

| Panel | Shows |
|---|---|
| 1. True world | Real map, ideal path (green dashed), start, robot path, true source |
| 2. Robot's view | What the robot has seen: not yet seen grey, cells the lidar revealed this step green, lidar range dotted, visited cells (blue tint, darker = more visits), the current A* plan and goal (orange) or the policy's local view (purple dashed box), belief mode and mean, true source, the last reading. SLAM: the robot's own map. Known map: the map is given to the planner and the policy; the grey shows what a 3.5 m lidar would have seen so far along the path |
| 3. Belief | The grid Bayes filter drawn as weighted particles, one per free cell, dot size = probability; belief mode and mean; true source for reference |
| 4. Radiation model | Expected counts per reading for a detector on each cell (true source, wall attenuation, log colour scale), robot path, the reading just taken and its expected value |

Every panel shows the true source. Symbols are the same in every panel and every script: start red square, robot path blue line, robot blue circle, true source green x, belief mean cyan triangle, belief mode magenta star.

CSV columns:

| Column | Meaning |
|---|---|
| `start_x, start_y, goal_x, goal_y` | Start cell and source cell |
| `start_goal_dist_m` | Straight-line distance from start to source |
| `success` | 1 if the robot got within the success radius of the source |
| `spl` | Success weighted by path length: `optimal_m / max(path_length_m, optimal_m)` if successful, else 0 |
| `steps`, `path_length_m` | Steps taken and distance driven |
| `optimal_m` | Shortest possible path (A* from the start to the nearest cell within the success radius of the source) |
| `path_ratio`, `extra_m` | `path / optimal` and `path - optimal` (successful runs only) |
| `final_dist_to_goal_m` | Robot to source distance at the end |
| `final_error_mode_m`, `final_error_mean_m` | Distance from the most likely cell / the belief mean to the source at the end |
| `steps_to_localize` | First step the most likely cell is within the success radius of the source (-1 = never). Search phase |
| `approach_steps` | Steps from localizing to reaching the source (successful runs). Approach phase |
| `start_entropy`, `final_entropy` | Belief uncertainty at the start and end (nats) |
| `mean_in_obstacle_steps` | Steps where the belief mean is inside an obstacle or unreachable |
| `mean_fallback_steps` | `astar` only: steps planned to the mean because the mode could not be used |
| `old_path_steps` | `astar` only: steps on the old path or waiting because neither mode nor mean could be used |
| `stay_steps`, `revisits`, `turns` | Waiting steps, moves onto visited cells, heading changes |
| `decision_ms` | Average time per decision |

## Tuning

1. Fix the target: success rate, SPL and steps on all episodes (failures included), as differences to `astar` with 95% CIs (last table of the evaluation summary). Tune on `--seed-base 100000`, report on `200000`, and train at least 3 `--seed`s per setting.
2. Find where steps are lost: `locate` (search phase) vs `approach` (approach phase), and look at failed episodes in `results.csv` (`revisits`, `final_dist_to_goal_m`, `steps_to_localize`).
3. Change one setting at a time on the small map, with the same `--seed`, and give each run its own `--name`.
4. Evaluate every run on the same episodes, then confirm the best one with a different `--seed-base`, and on the ROS map.

| Symptom (data) | Likely cause | Change |
|---|---|---|
| Rare failures where the belief has already found the source (`final_error_mode_m` 0) but the robot ends far away | Hard start/source pairs (source behind a wall, in a pocket) are too rare in training | Fine-tune with `--hard-replay 0.3` (v6h) |
| Failures that hit 300 steps with many `revisits` | Deterministic loops | `--visit-channel count` and `--revisit-penalty 0.05 --revisit-from 3` (v6); `--loop-break 3` at evaluation as a safety net. A penalty on every revisit stopped learning in tests |
| Long `locate` | Not enough reward for informative moves | `--info-weight 2` |
| Path ratio high but success fine | Step cost too small to matter | `--step-cost 0.2` to `0.3` |
| Training `success_rate` collapses while the curriculum ramps | Difficulty increases too fast | `--curriculum 0.5` |
| Training `success_rate` stays around 0.3 long after the curriculum ends | A reward term is too noisy or fights the goal | Measure each reward term per step (mean and spread); fix or remove the noisy one |
| `explained_variance` below about 0.3 for long (`--verbose`) | Critic can't predict returns | `--n-steps 512`, `--n-epochs 8` |
| `approx_kl` above about 0.03 or `clip_fraction` above 0.2 | Updates too large | `--lr 1e-4` |
| `entropy_loss` near -2.08 late in training, or `--stochastic` much worse than deterministic | Policy still near random | `--ent-final 0` (default) or a lower `--ent-coef` |
| Success still rising at the end of training | Not converged | `--resume` with more `--steps` |

## Training notes

* `success_rate` in the console starts high (starts are close to the source), drops when the curriculum reaches full distance, then climbs again. Train until it is around 0.95.
* Measured speed with 2 CPUs: about 340 steps/s on the ROS map and 360 steps/s on the small map. The environment alone runs at about 10k steps/s, so the network is the bottleneck.
* To give RL more room to beat `astar`, make the sensor less informative (lower `source_strength` or higher `background` in `SourceSeekEnv`, `rl_seeker_core.py`).
* Training on Colab works the same way: upload this folder to Google Drive, `%cd` into it and run the same commands with `!python`. Use `--resume` after a disconnect.

# Unknown maps: RL + SLAM (`rl_seeker_slam.py`)

The robot starts without a map. A simulated 360 degree lidar (3.5 m range) reveals cells each step, like slam_toolbox's occupancy grid; everything else stays unknown.

| Part | Known map | SLAM mode |
|---|---|---|
| Map | Fixed map, fully known | `--map random`: a new random 20x20 map (0.5 m cells) every episode (rooms with doorways and/or clutter). `--map small --slam`: the small maze, unknown at the start (an unseen test map only if the model was trained on `--map random`) |
| Map validity | | A map is only used if A* finds a path from the random start to the true source; the source is always in a free cell |
| Possible source cells | Reachable free cells | Every cell that is not a known wall and not cut off from the robot by known walls (unexplored cells included) |
| Radiation likelihood | Known walls | Known walls attenuate; each unexplored cell on the line of sight is a wall with probability `--wall-prior` (0.2), so the likelihood mixes "clear" and "blocked" |
| Observation | 6 channels | 8 channels: known walls, unexplored cells, belief, visited (local and coarse) |
| Moves | Free cells | Cells known to be free |
| Reward defaults | v4 settings | Best v5 result: `--true-distance-weight 1 --info-weight 0 --approach-weight 0` |
| Baseline | `astar` | `astar_slam` (A* + SLAM) |

The RL policy is meant to work on maps it has never seen, so it should be trained on random maps and tested on new random maps and on the small maze. Note: `slam_small_s0` was trained with `--map small --slam`, so its `slam_small_heldout` result uses new episodes on its training map, not an unseen map. GIFs in SLAM mode show explored free cells in white, unexplored cells in blue-grey, walls not yet seen in light grey and seen walls in dark grey.

Baseline results (200 episodes, gamma sensor): `astar_slam` 100% success, path ratio 2.34 on random maps and 2.85 on the small maze (the known-map `astar` gets 2.96 there).

```
python rl_seeker_train.py --map random --steps 2000000 --name slam_truedist_s0
python rl_seeker_evaluate.py --model slam_truedist_s0 --seed-base 200000 --out slam_heldout_random
python rl_seeker_evaluate.py --model slam_truedist_s0 --map small --seed-base 200000 --out slam_heldout_small
python rl_seeker_single.py --model slam_truedist_s0 --map small --start 0 0 --goal 15 11 --gif
python rl_seeker_evaluate.py --map random --methods astar_slam --out slam_baseline
```
