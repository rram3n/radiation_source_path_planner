'''
Train the source-seeking policy (MaskablePPO).

    python rl_seeker_train.py --map small --steps 1000000 --name my_model
    python rl_seeker_train.py --map small --name my_model --steps 500000 --resume
    python rl_seeker_train.py --list                                list the trained models
    python rl_seeker_train.py --plot my_model my_model_2         compare training curves

Ctrl+C saves the current model. Checkpoints are saved in models/checkpoints/ every 100k steps.
Progress is printed once per rollout and logged to models/<name>_progress.csv.

Options (all saved in models/<name>_config.json):
    reward:       --step-cost --info-weight --success-bonus --revisit-penalty --revisit-from --approach-weight
                  --true-distance-weight --hard-replay --hard-ratio
    observation:  --visit-channel --visit-cap
    PPO:          --lr --lr-final --n-steps --batch-size --n-epochs --gamma --ent-coef --ent-final --curriculum

Defaults:
    reward       shaping on the true path distance to the source (--true-distance-weight 1), no information
                 or approach reward
    observation  visited channels hold min(visits, 4) / 4, so the policy can see loops
    PPO          10 epochs per rollout, learning rate 3e-4 -> 3e-5 and entropy bonus 0.01 -> 0 (both linear)

Recipe of the final small-map models (small_sc02_s0/s1):
    1. 1M steps with the defaults plus --revisit-penalty 0.05 --revisit-from 3
    2. --from <model of step 1> --steps 500000 --hard-replay 0.3 --lr 1e-4 --lr-final 1e-5
       (same reward options as step 1)
    3. --from <model of step 2> --steps 500000 --step-cost 0.2 (same options as step 2)
--from starts a new model from a copy of another one and keeps its training log, so the progress plot shows the
whole training with each stage marked.
'''

import argparse
import json
import os
import sys
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from rl_seeker_core import (HERE, MAPS, add_sensor_args, build_env, choose_sensor, describe_sensor,
                            default_downsample, default_model_name, env_config,
                            latest_model, make_env, model_paths, policy_kwargs, _has_tensorboard)


def linear(start, end):
    ''' Linear schedule for SB3. progress_remaining goes from 1 to 0 over the run. '''
    def schedule(progress_remaining):
        return end + (start - end) * progress_remaining
    return schedule


class EntropyCallback(BaseCallback):
    ''' Lower the entropy bonus linearly from start to end over the run, so the final policy is decisive. '''
    def __init__(self, total, start, end):
        super().__init__()
        self.total = total
        self.start = start
        self.end = end

    def _on_step(self):
        fraction = min(1.0, self.num_timesteps / max(1, self.total))
        self.model.ent_coef = self.start + (self.end - self.start) * fraction
        return True


class CurriculumCallback(BaseCallback):
    ''' Start close to the source and reach the full start distance after `fraction` of the training. '''
    def __init__(self, total, fraction, state):
        super().__init__()
        self.total = total
        self.fraction = fraction
        self.state = state              # shared with ProgressCallback for the log
        self.last = -1.0

    def _on_step(self):
        value = min(1.0, self.num_timesteps / max(1, self.fraction * self.total))
        if value - self.last >= 0.02 or (value == 1.0 and self.last < 1.0):
            self.training_env.env_method("set_curriculum", value)
            self.logger.record("train/curriculum", value)
            self.state["curriculum"] = value
            self.last = value
        return True


class ProgressCallback(BaseCallback):
    ''' Print one line per rollout (steps, success, episode length, reward, speed, ETA) and log it to a CSV.
    The stage column holds the model name, so a model fine-tuned from another (--from) keeps the whole history. '''
    def __init__(self, csv_file, resume, state, stage):
        super().__init__()
        self.csv_file = csv_file
        self.resume = resume
        self.state = state
        self.stage = stage

    def _on_training_start(self):
        self.start_time = time.time()
        self.start_steps = self.num_timesteps
        new_file = not (self.resume and os.path.exists(self.csv_file))
        if new_file:
            self.has_stage = True
            self.file = open(self.csv_file, "w")
            self.file.write("timesteps,success_rate,ep_len_mean,ep_rew_mean,fps,elapsed_s,curriculum,stage\n")
        else:
            # Logs from before the stage column existed are continued without it
            with open(self.csv_file) as file:
                self.has_stage = "stage" in file.readline().strip().split(",")
            self.file = open(self.csv_file, "a")

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        total = self.model._total_timesteps
        done = self.num_timesteps
        elapsed = time.time() - self.start_time
        fps = (done - self.start_steps) / max(elapsed, 1e-6)
        eta = max(0, total - done) / max(fps, 1e-6)

        # Averages over the last 100 episodes
        episodes = self.model.ep_info_buffer
        successes = self.model.ep_success_buffer
        success_rate = np.mean(successes) if len(successes) else float("nan")
        ep_length = np.mean([ep["l"] for ep in episodes]) if len(episodes) else float("nan")
        ep_reward = np.mean([ep["r"] for ep in episodes]) if len(episodes) else float("nan")

        print(f"[{done:>9,}/{total:,} {min(100.0, 100 * done / total):5.1f}%] success {success_rate:4.2f}  "
              f"ep_len {ep_length:6.1f}  reward {ep_reward:6.2f}  {fps:5.0f} steps/s  "
              f"elapsed {elapsed / 60:5.1f} min  ETA {eta / 60:5.1f} min", flush=True)
        row = f"{done},{success_rate:.4f},{ep_length:.2f},{ep_reward:.3f},{fps:.0f},{elapsed:.0f}," \
              f"{self.state['curriculum']:.3f}"
        if self.has_stage:
            row += f",{self.stage}"
        self.file.write(row + "\n")
        self.file.flush()

    def _on_training_end(self):
        self.file.close()


def copy_parent(parent_name, model_file, model_name):
    ''' Start a new model from a copy of a trained one (--from). The parent's training log is copied too, with its
    rows marked by stage, so the progress plot of the new model shows the whole training. '''
    import shutil
    parent_file, _, parent_name = model_paths(parent_name)
    if not os.path.exists(parent_file):
        raise FileNotFoundError(f"No model at {parent_file}")
    if os.path.exists(model_file):
        raise FileExistsError(f"{model_file} already exists. Use --resume to continue it, or pick another --name")
    shutil.copy(parent_file, model_file)

    parent_log = os.path.join(HERE, "models", f"{parent_name}_progress.csv")
    if os.path.exists(parent_log):
        with open(parent_log) as file:
            header = file.readline().strip().split(",")
            rows = [line.strip().split(",") for line in file if line.strip()]
        with open(os.path.join(HERE, "models", f"{model_name}_progress.csv"), "w") as file:
            file.write(",".join([name for name in header if name != "stage"] + ["stage"]) + "\n")
            for row in rows:
                if "stage" not in header:
                    row = row + [parent_name]
                file.write(",".join(row) + "\n")
    print(f"Copied {parent_file} to {model_file}")


def train(args):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
    from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

    downsample = args.downsample or default_downsample(args.map)
    slam = bool(args.slam or args.map == "random")

    # Reward defaults: only the shaping on the true path distance
    if args.approach_weight is None:
        args.approach_weight = 0.0
    if args.true_distance_weight is None:
        args.true_distance_weight = 1.0
    if args.info_weight is None:
        args.info_weight = 0.0
    reward = {"step_cost": args.step_cost, "info_weight": args.info_weight, "success_bonus": args.success_bonus,
              "revisit_penalty": args.revisit_penalty, "revisit_from": args.revisit_from,
              "approach_weight": args.approach_weight,
              "true_distance_weight": args.true_distance_weight, "shaping_gamma": args.gamma,
              "visit_channel": args.visit_channel, "visit_cap": args.visit_cap,
              "hard_replay": args.hard_replay, "hard_ratio": args.hard_ratio}
    if slam:
        slam_cfg = {"lidar_range_m": args.lidar_range, "lidar_rays": 90, "wall_prior": args.wall_prior,
                    "map_size": 20}
    else:
        slam_cfg = {}
    cfg = env_config(args.map, downsample, args.max_steps, sensor=choose_sensor(args), slam=slam,
                     success_radius=args.success_radius, **reward, **slam_cfg)
    model_file, config_file, model_name = model_paths(args.name or default_model_name(args.map))
    if args.parent:
        copy_parent(args.parent, model_file, model_name)
        args.resume = True

    # Build the cached tables once before the parallel environments start
    probe = build_env(cfg)
    if not slam:
        if probe.sensor_config()["sensor_model"] == "gamma":
            probe.attenuation_table()
        if args.approach_weight or args.true_distance_weight:
            probe.geodesic_table()

    # Parallel environments
    n_envs = args.envs or min(8, os.cpu_count() or 1)
    vec_class = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    venv = VecMonitor(vec_class([make_env(cfg, i) for i in range(n_envs)]))

    # Save the config now, so checkpoints can be used if the run is cut off
    ckpt_dir = os.path.join(HERE, "models", "checkpoints")
    hyper = {"lr": args.lr, "lr_final": args.lr_final, "n_steps": args.n_steps, "batch_size": args.batch_size,
             "n_epochs": args.n_epochs, "gamma": args.gamma, "ent_coef": args.ent_coef, "ent_final": args.ent_final,
             "curriculum": args.curriculum, "n_envs": n_envs}
    config = {**cfg, "sensor": probe.sensor_config(), "map_md5": probe.map_md5, "resolution": probe.res,
              "obs_shape": list(probe.observation_space.shape), "ppo": hyper, "seed": args.seed,
              "approach_formula": "move_only" if args.approach_weight else "none",
              "true_distance_formula": "potential_based" if args.true_distance_weight else "none",
              "command": "python " + " ".join(sys.argv)}
    with open(config_file, "w") as file:
        json.dump({**config, "timesteps": 0}, file, indent=2)

    # New model, or continue from the newest saved model / checkpoint
    resume_file = latest_model(model_file, ckpt_dir, model_name) if args.resume else None
    if resume_file:
        print(f"Resuming from {resume_file}")
        # --lr and --lr-final set the schedule of the resumed run. The saved schedules only load on the Python
        # version that saved them, so they are replaced
        model = MaskablePPO.load(resume_file, env=venv, custom_objects={
            "policy_kwargs": policy_kwargs(), "learning_rate": linear(args.lr, args.lr_final),
            "clip_range": 0.2})
        curriculum_fraction = 0.0
    else:
        model = MaskablePPO(
            "CnnPolicy", venv,
            policy_kwargs=policy_kwargs(),
            learning_rate=linear(args.lr, args.lr_final), n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=0.95, ent_coef=args.ent_coef, clip_range=0.2,
            verbose=1 if args.verbose else 0, seed=args.seed,
            tensorboard_log=os.path.join(HERE, "runs") if _has_tensorboard() else None)
        curriculum_fraction = args.curriculum

    state = {"curriculum": 1.0}
    if curriculum_fraction > 0:
        curriculum = CurriculumCallback(args.steps, curriculum_fraction, state)
    else:
        curriculum = CurriculumCallback(1, 1e-9, state)
    callbacks = CallbackList([
        curriculum,
        CheckpointCallback(save_freq=max(1, 100_000 // n_envs), save_path=ckpt_dir, name_prefix=model_name),
        ProgressCallback(os.path.join(HERE, "models", f"{model_name}_progress.csv"), args.resume, state, model_name),
        EntropyCallback(args.steps, args.ent_coef, args.ent_final),
    ])

    print(f"Map {args.map}: {probe.W}x{probe.H} cells @ {probe.res:.2f} m, {probe.n_cand} candidate cells, "
          f"{n_envs} envs" + (f"  |  SLAM: unknown map, lidar {args.lidar_range} m" if slam else ""))
    print(f"Sensor: {describe_sensor(probe.sensor_config())}")
    print(f"Reward: {reward}")
    print(f"PPO: {hyper}")

    # Train
    start_time = time.time()
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    reset_num_timesteps=not args.resume, progress_bar=False)
    except KeyboardInterrupt:
        print("Interrupted, saving current model...")
    model.save(model_file)
    with open(config_file, "w") as file:
        json.dump({**config, "timesteps": int(model.num_timesteps),
                   "train_time_s": round(time.time() - start_time)}, file, indent=2)
    print(f"Saved model to {model_file}\nSaved config to {config_file}")
    venv.close()
    plot_progress([model_name])
    print(f"Evaluate it with: python rl_seeker_evaluate.py --model {model_name}")


# Training curves

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read_progress(name):
    progress_file = os.path.join(HERE, "models", f"{name}_progress.csv")
    if not os.path.exists(progress_file):
        raise FileNotFoundError(f"No training log {progress_file}")
    with open(progress_file) as file:
        header = file.readline().strip().split(",")
        rows = [dict(zip(header, line.strip().split(","))) for line in file if line.strip()]
    data = {}
    for key in header:
        if key == "stage":
            data[key] = np.array([row.get(key) or name for row in rows])
        else:
            data[key] = np.array([float(row[key]) for row in rows])
    data["timesteps"] = data["timesteps"] / 1000.0        # plot in thousands
    return data


def add_gaps(data, key):
    ''' x and y of a curve with NaN where rollouts are missing from the log, so the line shows a gap. '''
    x, y = data["timesteps"], data[key]
    step = np.median(np.diff(x)) if len(x) > 1 else 0
    x_out, y_out = [], []
    for i in range(len(x)):
        if i > 0 and step > 0 and x[i] - x[i - 1] > 3 * step:
            x_out.append((x[i] + x[i - 1]) / 2)
            y_out.append(np.nan)
        x_out.append(x[i])
        y_out.append(y[i])
    return np.array(x_out), np.array(y_out)


def plot_progress(names, out_file=None):
    ''' Plot the training curves (success rate, episode length, episode reward) of one run, or several overlaid. '''
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [(name, read_progress(name)) for name in names]
    panels = [("success_rate", "Success rate (last 100 episodes)", (0, 1.02)),
              ("ep_len_mean", "Episode length (steps)", None),
              ("ep_rew_mean", "Episode reward", None)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 8.5), sharex=True)
    for ax, (key, title, ylim) in zip(axes, panels):
        line_ends = []
        for i, (name, data) in enumerate(runs):
            color = SERIES[i % len(SERIES)]
            ax.plot(*add_gaps(data, key), color=color, lw=2, label=name)
            line_ends.append([data[key][-1], data["timesteps"][-1], name])
        if ylim:
            ax.set_ylim(*ylim)

        # Label each line at its end, pushed apart so the labels don't overlap
        if 1 < len(runs) <= 4:
            low, high = ax.get_ylim()
            gap = 0.075 * (high - low)
            line_ends.sort(key=lambda end: end[0])
            for k in range(1, len(line_ends)):
                line_ends[k][0] = max(line_ends[k][0], line_ends[k - 1][0] + gap)
            shift = max(0.0, line_ends[-1][0] - high)
            last_x = max(end[1] for end in line_ends)
            for y, x, name in line_ends:
                ax.annotate(name, (last_x, y - shift), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TEXT, annotation_clip=False)

        # Mark where each training stage starts (models fine-tuned with --from)
        if len(runs) == 1 and "stage" in runs[0][1]:
            data = runs[0][1]
            stages = data["stage"]
            for i in range(len(stages)):
                if i == 0 or stages[i] != stages[i - 1]:
                    if i > 0:
                        ax.axvline(data["timesteps"][i], color="#999999", ls="--", lw=1)
                    if key == "success_rate":
                        ax.text(data["timesteps"][i], 0.2, f" {stages[i]}", fontsize=7, color=TEXT2,
                                va="bottom", ha="left", rotation=90)

        # Shade the curriculum ramp
        if len(runs) == 1 and "curriculum" in runs[0][1]:
            data = runs[0][1]
            ramp = data["timesteps"][data["curriculum"] < 0.999]
            if len(ramp):
                ax.axvspan(0, ramp[-1], color="#f2f2f2", zorder=0, lw=0)
                if key == "success_rate":
                    ax.text(ramp[-1] / 2, 0.04, "curriculum ramp", ha="center", fontsize=8, color=TEXT2)

        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors=TEXT2, labelsize=8)

    axes[-1].set_xlabel("Training steps (thousands)", color=TEXT2, fontsize=9)
    title = "Training progress: " + names[0] if len(runs) == 1 else "Training progress"
    fig.suptitle(title, x=0.06, y=0.995, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95) if len(runs) > 1 else (0, 0, 1, 0.98))
    if len(runs) > 1:
        # Legend on its own row under the title
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=min(len(runs), 3), fontsize=8,
                   frameon=False, bbox_to_anchor=(0.05, 0.965))
        x_max = max(data["timesteps"][-1] for _, data in runs)
        for ax in axes:
            ax.set_xlim(0, x_max * 1.14)

    if out_file is None:
        if len(names) == 1:
            out_file = os.path.join(HERE, "models", f"{names[0]}_progress.png")
        else:
            out_file = os.path.join(HERE, "results", "compare_" + "_vs_".join(names) + ".png")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    fig.savefig(out_file, dpi=130)
    plt.close(fig)
    print(f"Training plot: {out_file}")
    return out_file


def list_models():
    folder = os.path.join(HERE, "models")
    found = sorted(file for file in os.listdir(folder) if file.endswith(".zip")) if os.path.isdir(folder) else []
    if not found:
        print("No models in models/. Train one with: python rl_seeker_train.py --name <name>")
        return
    print(f"{'name':<32}{'map':<7}{'steps':>10}{'train time':>12}")
    for file in found:
        name = file[:-4]
        cfg_file = os.path.join(folder, name + "_config.json")
        cfg = json.load(open(cfg_file)) if os.path.exists(cfg_file) else {}
        train_time = cfg.get("train_time_s")
        print(f"{name:<32}{cfg.get('map_name', '?'):<7}{cfg.get('timesteps', '?'):>10}"
              f"{(f'{train_time / 60:.0f} min' if train_time else '?'):>12}")


def main():
    parser = argparse.ArgumentParser(description="Train the RL source-seeking policy")
    parser.add_argument("--map", choices=list(MAPS), default="ros")
    parser.add_argument("--downsample", type=int, default=None,
                        help="map file cells per grid cell (default: ros 4, small 1)")
    parser.add_argument("--max-steps", type=int, default=300, help="episode length limit")
    parser.add_argument("--success-radius", type=float, default=0.2,
                        help="m from the source that counts as found (0.2: on the cell for 0.5 m cells, "
                             "next cell for 0.2 m)")
    parser.add_argument("--name", default=None,
                        help="model name, saved as models/<name>.zip (default: rl_source_seeker_<map>)")
    parser.add_argument("--steps", type=int, default=2_000_000, help="training timesteps")
    parser.add_argument("--envs", type=int, default=0, help="parallel envs (default: min(8, CPU count))")
    parser.add_argument("--curriculum", type=float, default=0.3, help="fraction of training to ramp the start distance")
    parser.add_argument("--resume", action="store_true", help="continue from the newest saved model or checkpoint")
    parser.add_argument("--from", dest="parent", default=None, metavar="MODEL",
                        help="start --name from a copy of MODEL (fine-tuning) and keep its training log")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--list", action="store_true", help="list trained models and exit")
    parser.add_argument("--plot", nargs="+", metavar="NAME", help="plot training curves of these models and exit")
    add_sensor_args(parser, for_training=True)

    slam_group = parser.add_argument_group("SLAM (unknown map)")
    slam_group.add_argument("--slam", action="store_true",
                            help="map unknown at start, revealed by lidar (automatic for --map random)")
    slam_group.add_argument("--lidar-range", type=float, default=3.5, help="lidar range in m")
    slam_group.add_argument("--wall-prior", type=float, default=0.2,
                            help="assumed wall probability of an unexplored cell")
    parser.add_argument("--verbose", action="store_true", help="also print the full SB3 table every rollout")

    reward_group = parser.add_argument_group("reward")
    reward_group.add_argument("--step-cost", type=float, default=0.1, help="cost per cell moved (diagonal 1.41 cells)")
    reward_group.add_argument("--info-weight", type=float, default=None,
                              help="reward per nat of belief entropy reduction (default 0)")
    reward_group.add_argument("--success-bonus", type=float, default=10.0, help="reward for reaching the source")
    reward_group.add_argument("--revisit-penalty", type=float, default=0.0,
                              help="cost for moving onto a visited cell (see --revisit-from)")
    reward_group.add_argument("--hard-replay", type=float, default=0.0,
                              help="probability of replaying a stored hard start/source pair at reset (failed, or "
                                   "path longer than --hard-ratio x shortest). Training only")
    reward_group.add_argument("--hard-ratio", type=float, default=4.0,
                              help="path / shortest path above which a solved episode counts as hard")
    reward_group.add_argument("--revisit-from", type=int, default=2,
                              help="revisit penalty from this visit of a cell on (2 = every revisit, "
                                   "3 = third visit and later)")
    reward_group.add_argument("--approach-weight", type=float, default=None,
                              help="reward per m a move shortens the belief-weighted path distance to the source "
                                   "(default 0)")
    reward_group.add_argument("--true-distance-weight", type=float, default=None,
                              help="potential-based shaping on the true path distance to the source (default 1)")

    obs_group = parser.add_argument_group("observation")
    obs_group.add_argument("--visit-channel", choices=["count", "binary"], default="count",
                           help="visited channels: count = min(visits, cap) / cap, binary = visited or not")
    obs_group.add_argument("--visit-cap", type=int, default=4, help="visit count that saturates the count channel")

    ppo_group = parser.add_argument_group("PPO")
    ppo_group.add_argument("--lr", type=float, default=3e-4, help="learning rate at the start")
    ppo_group.add_argument("--lr-final", type=float, default=3e-5, help="learning rate at the end (linear decay)")
    ppo_group.add_argument("--n-steps", type=int, default=256, help="steps per env per rollout")
    ppo_group.add_argument("--batch-size", type=int, default=512)
    ppo_group.add_argument("--n-epochs", type=int, default=10, help="passes over each rollout")
    ppo_group.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    ppo_group.add_argument("--ent-coef", type=float, default=0.01, help="entropy bonus at the start (exploration)")
    ppo_group.add_argument("--ent-final", type=float, default=0.0, help="entropy bonus at the end (linear decay)")
    args = parser.parse_args()

    if args.list:
        list_models()
    elif args.plot:
        plot_progress(args.plot)
    else:
        train(args)


if __name__ == "__main__":
    main()
