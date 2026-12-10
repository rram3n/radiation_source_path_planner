# Radiation Source Seeking with Reinforcement Learning

A mobile robot has to find a hidden gamma radiation source in an indoor map, using only noisy count readings from a detector. This repo compares two planners that share the same Bayesian belief over the source position:

- **A\***: drives to the most likely source cell and replans every step.
- **RL**: a PPO policy that looks at the whole belief map and picks the next move.

On 1000 random test episodes on the small map, the RL policy finds the source every time and needs **10% fewer steps than A\*** (25.8 vs 28.8).

This is the Python part of a summer internship project at The University of Manchester. The algorithms were developed and tested here first. The ROS 2 / Gazebo version is in [uom_intern_testbot](https://github.com/rram3n/uom_intern_testbot).

| RL policy (9 steps) | A\* (33 steps) |
|---|---|
| ![RL policy, test episode 13](results/test_sc02_s0_lb3_h095/rl_small_sc02_s0_ep13.gif) | ![A*, test episode 13](results/test_sc02_s0_lb3_h095/astar_ep13.gif) |

Each GIF has four panels that move together:

1. **True map:** the shortest path to the source is the green dashed line.
2. **Robot's view:** cells the lidar hasn't seen yet are grey. Also shows the current A\* plan, or the policy's local view.
3. **Belief:** drawn as particles.
4. **Radiation field:** with each reading.

Symbols:

| Symbol | Meaning |
|---|---|
| Green dashed line | Ideal path: the shortest path from the robot's start to the true source, on the true map |
| Red square | Start |
| Blue line, blue circle | Robot path, robot |
| Green x | True source |
| Magenta star | Belief mode (most likely cell) |
| Cyan triangle | Belief mean |

## Results

Small map (20x20 cells of 0.5 m), 500 test episodes per model. The test seeds (`300000`) were never used for tuning. Failures are included, and differences to A\* have 95% bootstrap confidence intervals:

| Model | Success | Steps | Steps vs A\* | SPL | SPL vs A\* |
|---|---|---|---|---|---|
| A\* | 100% | 28.8 | | 0.511 | |
| `small_sc02_s0` | 100% | 25.4 | -3.3 [-5.2, -1.4] | 0.538 | +0.027 [+0.004, +0.051] |
| `small_sc02_s1` | 100% | 26.1 | -2.6 [-4.3, -0.9] | 0.543 | +0.032 [+0.011, +0.054] |
| Both (1000 episodes) | 100% | 25.8 | **-3.0 [-4.3, -1.7]** | 0.541 | **+0.030 [+0.014, +0.046]** |

SPL is success weighted by path length (Anderson et al. 2018). 1 means the shortest path every time, and a failure scores 0.

**Where the gain comes from:** the search phase.
- RL is confident about the source location after about 21 steps; A\* takes about 24. After that, both need about the same number of steps to reach it.
- A\* always drives to the current most likely cell, which jumps around while the belief is spread out. The policy learns moves that narrow the belief down faster.

More example GIFs (5 episodes per model, both methods) are in `results/test_sc02_s*_lb3_h095/`.

Training progress of `small_sc02_s0`, all three stages (2M steps). The reward drops at 1.5M because the step cost doubles there:

![Training progress](models/small_sc02_s0_progress.png)

## How it works

### Radiation model

Every step the robot moves one cell and takes a 1 s reading. A source at distance `d` gives an expected count of

```
lambda = S * eff * A * dt / (4 pi (d^2 + h^2)) * exp(-mu * L) + B * dt
z ~ Poisson(lambda)
```

This combines:
- inverse-square falloff and Poisson counting noise (as in Proctor et al. 2021)
- attenuation through walls, where `L` is the wall thickness on the straight line from source to detector (as in Bandstra et al. 2021). It is measured on the full-resolution map by sampling 256 points along the line: `L = fraction of points inside walls x line length`. The values for every pair of cells are computed once and cached in `models/cache/`

| Parameter | Value |
|---|---|
| Source strength `S` | 3e5 gammas/s (about a 10 uCi Cs-137 source) |
| Detector area `A` | 4 pi cm^2 |
| Detector efficiency `eff` | 1 |
| Detector height `h` | 0.3 m |
| Wall attenuation `mu` | 0.2 /cm (concrete-like) |
| Background `B` | 5 counts/s |

### Belief

A grid Bayes filter over every reachable free cell. Each reading adds its Poisson log-likelihood `z log(lambda) - lambda` to every candidate cell, so no reading is forgotten. The belief is calibrated: when the most likely cell has probability p, it is the true source about p of the time.

### Planners

**A\*:** 8-connected A\* with an octile heuristic, to the most likely cell. If the mode can't be used, it plans to the belief mean instead. Replans every step.

**RL:** MaskablePPO (sb3-contrib) with a small CNN. Moves into walls and diagonal corner cutting are masked.

- **Observation:** a 27x27 view centred on the robot, at two scales: a full-resolution local crop and a coarse view of the whole map. Each scale has 3 channels:
  - walls
  - belief
  - visit count, as `min(visits, 4) / 4`
- **Reward:**
  - `-0.2` per step (x1.41 for diagonal moves)
  - shaping on the true path distance to the source. It's potential-based (Ng et al. 1999), so it can't change the optimal policy. It only exists in training; the policy never sees the source.
  - `-0.05` for entering a cell for the 3rd time or more
  - `+10` for reaching the source
- **Training:** the start distance follows a curriculum, and the learning rate and entropy bonus decay linearly. Three stages, 2M steps in total:

| Stage | Steps | Change | Why |
|---|---|---|---|
| 1 | 1M | Revisit penalty from the 3rd visit (step cost 0.1) | Learn to search without looping |
| 2 | +500k | Hard-episode replay (30% of resets), learning rate 1e-4 | Fix rare failures where the source sits in a pocket behind a wall |
| 3 | +500k | Step cost 0.2 | Shorter paths once it succeeds reliably |

**Safety nets at test time** (both reported in the results above):

- **Loop breaker (`--loop-break 3`):** if the best move would enter a cell already visited 3 times, the policy samples a move instead.
- **Hand-off (`--handoff 0.95`):** once one cell holds more than 95% of the belief, A\* drives the last few cells. This covers 4% of all steps.

### Unknown maps (SLAM mode)

The robot can also start without a map. A simulated 360 degree lidar (3.5 m range) reveals cells every step, like the occupancy grid from slam_toolbox.

| | Known map | SLAM mode |
|---|---|---|
| Source candidates | Reachable free cells | Every cell not cut off by known walls, including unexplored ones |
| Wall attenuation | Known walls | Known walls. Each unexplored cell on the line of sight is a wall with probability 0.2 |
| Policy input | 6 channels | 8 channels (adds unexplored cells) |
| Baseline | A\* | A\* on the map built so far, unknown cells assumed free |
| Maps | Fixed | A new random 20x20 map every episode (`--map random`), so the policy has to generalise to layouts it hasn't seen |

The A\* + SLAM baseline finds the source in 100% of episodes. RL in SLAM mode is still experimental (see Future work).

## Installation

Tested with Python 3.11 on Windows.

```
git clone https://github.com/rram3n/radiation_source_path_planner.git
cd radiation_source_path_planner
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## How to run

**Evaluate a pretrained model against A\*.** This writes `summary.txt`, `results.csv` and GIFs to `results/test_s0/`:

```
python rl_seeker_evaluate.py --model small_sc02_s0 --methods rl astar --loop-break 3 --handoff 0.95 --episodes 500 --seed-base 300000 --gif 5 --out test_s0
```

**One start and source.** Cells are `(x, y)` with the origin at the bottom left:

```
python rl_seeker_single.py --model small_sc02_s0 --start 0 0 --goal 15 11 --methods rl astar --loop-break 3 --handoff 0.95 --gif
```

**Train one seed.** Takes about 4.5 h with 8 parallel environments. `--from` starts a stage from the previous model and keeps its training log:

```
python rl_seeker_train.py --map small --envs 8 --seed 0 --steps 1000000 --revisit-penalty 0.05 --revisit-from 3 --name small_v6_s0
python rl_seeker_train.py --map small --envs 8 --seed 0 --from small_v6_s0 --steps 500000 --revisit-penalty 0.05 --revisit-from 3 --hard-replay 0.3 --lr 1e-4 --lr-final 1e-5 --name small_v6h_s0
python rl_seeker_train.py --map small --envs 8 --seed 0 --from small_v6h_s0 --steps 500000 --revisit-penalty 0.05 --revisit-from 3 --hard-replay 0.3 --lr 1e-4 --lr-final 1e-5 --step-cost 0.2 --name small_sc02_s0
```

During training:
- Ctrl+C saves the model.
- `--resume` continues a run.
- A checkpoint is saved every 100k steps.
- Each model's settings and exact command are saved in `models/<name>_config.json`.

**SLAM mode:**

```
python rl_seeker_evaluate.py --map random --methods astar_slam --out slam_baseline
python rl_seeker_train.py --map random --steps 2000000 --name slam_s0
```

Add `-h` to any script for all options: sensor parameters, reward weights, PPO settings and evaluation seeds.

## Repository structure

| Path | Content |
|---|---|
| `rl_seeker_core.py` | Maps, radiation model, belief filter, environment, A\*, policy wrapper, GIFs |
| `rl_seeker_train.py` | Training, progress log and plot |
| `rl_seeker_evaluate.py` | Compares methods on the same random episodes (SPL, bootstrap CIs) |
| `rl_seeker_single.py` | Runs methods on one start and source |
| `rl_seeker_slam.py` | Unknown-map mode: lidar, random maps, A\* + SLAM baseline |
| `small_maze.txt` | 20x20 test maze (1 = wall, row 0 = bottom) |
| `maze.txt` | Map of the ROS 2 Gazebo world, 216x216 at 0.05 m (used at 54x54, 0.2 m) |
| `models/` | Pretrained small-map policies `small_sc02_s0/s1`, each with its config, training log and plot |
| `results/` | Final test of the pretrained models |

## Limitations and future work

- **Larger map:** the policy has only been trained on the 20x20 map. Next is the full Gazebo map (54x54 cells), where the search phase is longer and RL has more room to beat A\*.
- **ROS 2:** connect the trained policy to the nodes in [uom_intern_testbot](https://github.com/rram3n/uom_intern_testbot) and test it in Gazebo.
- **SLAM mode:** train the RL policy on random maps and compare it with A\* + SLAM on maps it hasn't seen.
- **Safety nets:** the loop breaker and hand-off are small but still needed for 100% success. More hard-episode training or a recurrent policy could remove them.
- **Realism:** continuous motion, a real detector response, background that varies with position, and more than one source.
- **Tuning:** the training curves level off after about 500k steps, so most of the later training adds little. The schedule, reward weights and PPO settings could be refined further, for a better policy in less training time.

## References

- P. Proctor, C. Teuscher, A. Hecht, M. Osiński, "Proximal Policy Optimization for Radiation Source Search", Journal of Nuclear Engineering 2(4), 2021.
- M. S. Bandstra et al., "Improved Gamma-Ray Point Source Quantification in Three Dimensions by Modeling Attenuation in the Scene", IEEE Transactions on Nuclear Science 68(11), 2021.
- A. Y. Ng, D. Harada, S. Russell, "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping", ICML 1999.
- P. Anderson et al., "On Evaluation of Embodied Navigation Agents", arXiv:1807.06757, 2018.
- S. Huang, S. Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022.
