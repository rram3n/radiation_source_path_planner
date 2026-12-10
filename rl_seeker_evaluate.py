'''
Compare the methods over many random episodes (random start and source, the same episodes for every method).

    python rl_seeker_evaluate.py --model small_sc02_s1 --loop-break 3 --handoff 0.95
    python rl_seeker_evaluate.py --model small_sc02_s1 --methods rl --stochastic --out sc02_stochastic
    python rl_seeker_evaluate.py --map small --methods astar --episodes 500

Episode i always uses seed seed_base + i (start, source and sensor noise) for every method and model, so the results
can be compared directly. GIF episodes are picked at random with a fixed seed, so they are also the same for every
method and model (for the same --episodes).

Each run is saved in its own folder, results/<date_time>_eval_<map>[_<model>]/ (or results/<--out>/):
    results.csv     one row per episode and method
    summary.txt     the summary tables
    run_info.json   command options, model, GIF episodes
    <method>_ep<i>.gif
'''

import argparse
import json
import os
import sys
import time

import numpy as np

from rl_seeker_core import (MAPS, METHOD_NAMES, add_sensor_args, build_env, choose_sensor, describe_sensor,
                            env_config, load_rl_model, make_method, make_run_dir, resolve_model, run_episode,
                            obs_from_config, save_gif, sensor_from_config, success_radius_from_config,
                            write_csv)

SEED_BASE = 100_000   # episode i uses seed SEED_BASE + i
GIF_SEED = 2026       # fixed seed for picking which episodes get a GIF


def uses_model(method_names):
    return "rl" in method_names


def evaluate(args):
    # Methods and model
    rl_required = args.methods is not None and uses_model(args.methods)
    names = list(args.methods or ["rl", "astar"])
    model_file, config_file, model_name, map_name, downsample, rl_available, saved = resolve_model(
        args.model, args.map, args.downsample, uses_model(names), rl_required)
    if not rl_available:
        names = [name for name in names if name != "rl"]
    slam = bool(args.slam or map_name == "random" or (saved and saved.get("slam")))
    if slam and args.methods is None:
        # A* needs the full map, so compare against A* + SLAM
        names = [("astar_slam" if name == "astar" else name) for name in names]
    if slam and "astar" in names:
        raise ValueError("astar needs the full map; in SLAM mode compare against astar_slam")

    # Environment (same sensor, success radius and observation as the model was trained with)
    sensor = choose_sensor(args, sensor_from_config(saved) if saved else None)
    radius = args.success_radius or (success_radius_from_config(saved) if saved else 0.2)
    slam_cfg = {}
    if saved and slam:
        for key in ("lidar_range_m", "lidar_rays", "wall_prior", "map_size"):
            if key in saved:
                slam_cfg[key] = saved[key]
    env = build_env(env_config(map_name, downsample, args.max_steps, sensor=sensor, slam=slam, success_radius=radius,
                               **slam_cfg, **obs_from_config(saved)))
    model = load_rl_model(model_file, config_file, env, downsample) if uses_model(names) else None
    methods = [make_method(name, model, args.stochastic, args.loop_break, args.handoff) for name in names]

    # Episodes that get a GIF
    n_gif = min(args.gif, args.episodes)
    random_gif_eps = {int(i) for i in np.random.default_rng(GIF_SEED).choice(args.episodes, n_gif, replace=False)}
    chosen_gif_eps = {i for i in args.gif_episodes if i < args.episodes}
    gif_eps = sorted(random_gif_eps | chosen_gif_eps)

    # Output folder
    run_dir = make_run_dir("eval", map_name + ("_slam" if slam and map_name != "random" else ""),
                           model_name if model is not None else None, out=args.out)
    with open(os.path.join(run_dir, "run_info.json"), "w") as file:
        json.dump({"command": " ".join(sys.argv), "map": map_name, "downsample": downsample,
                   "model": model_file if model is not None else None, "methods": names,
                   "episodes": args.episodes, "seed_base": args.seed_base, "gif_episodes": gif_eps,
                   "stochastic": args.stochastic, "sensor": env.sensor_config(), "slam": slam,
                   "success_radius": radius, "loop_break": args.loop_break,
                   "handoff": args.handoff}, file, indent=2)

    print(f"\nEvaluating {args.episodes} episodes per method on map '{map_name}' ({env.W}x{env.H} @ {env.res:.2f} m)")
    print(f"Sensor: {describe_sensor(env.sensor_config())}" + ("  |  SLAM: map unknown, revealed by lidar" if slam else "")
          + f"  |  success within {radius:g} m")
    if args.loop_break:
        print(f"rl loop breaker: sample a move when the best one re-enters a cell visited {args.loop_break}+ times")
    if args.handoff:
        print(f"rl hand-off: A* drives to the most likely cell once its probability is above {args.handoff:g}")
    if gif_eps:
        print(f"GIF episodes: {gif_eps}")

    # Run every method on every episode
    rows = []
    for method in methods:
        start_time = time.time()
        for i in range(args.episodes):
            stats, frames = run_episode(env, method, seed=args.seed_base + i, record=i in gif_eps)
            rows.append({"episode": i, **stats})
            if frames:
                label = f"{method.name}_{model_name}" if method.name == "rl" else method.name
                save_gif(env, frames, os.path.join(run_dir, f"{label}_ep{i}.gif"), f"{method.name} ep{i}")
        print(f"  {method.name}: done in {time.time() - start_time:.1f} s")

    write_csv(rows, os.path.join(run_dir, "results.csv"))
    summary = summary_lines(rows, [method.name for method in methods])
    print("\n" + "\n".join(summary))
    with open(os.path.join(run_dir, "summary.txt"), "w") as file:
        file.write("\n".join(summary) + "\n")
    print(f"\nSaved to {run_dir}")


def boot_ci(values, n_resamples=2000, seed=0):
    ''' 95% bootstrap confidence interval of the mean (episodes resampled with replacement). '''
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(n_resamples)]
    return np.percentile(means, [2.5, 97.5])


def summary_lines(rows, names):
    ''' The three summary tables as a list of lines. '''

    def mean(key, rows_subset):
        values = [row[key] for row in rows_subset if row.get(key, "") != "" and row[key] >= 0]
        return np.mean(values) if values else float("nan")

    # Table 1: each method over its own successful episodes
    header = (f"{'method':<12}{'success%':>9}{'steps':>7}{'opt st':>7}{'path m':>8}{'opt m':>7}{'ratio':>7}"
              f"{'locate':>8}{'approach':>9}{'mean blk':>9}{'revisit':>8}{'turns':>7}{'err m':>7}{'ms/step':>9}"
              f"{'SPL':>7}")
    lines = ["Mean over each method's own successful runs (failures excluded, so a method with a lower success rate",
             "is averaged over a different, usually easier, set of episodes):", header]
    for name in names:
        method_rows = [row for row in rows if row["method"] == name]
        solved = [row for row in method_rows if row["success"]]
        lines.append(f"{name:<12}{100 * len(solved) / len(method_rows):>9.1f}{mean('steps', solved):>7.1f}"
                     f"{mean('optimal_steps', solved):>7.1f}{mean('path_length_m', solved):>8.2f}"
                     f"{mean('optimal_m', solved):>7.2f}{mean('path_ratio', solved):>7.2f}"
                     f"{mean('steps_to_localize', solved):>8.1f}{mean('approach_steps', solved):>9.1f}"
                     f"{mean('mean_in_obstacle_steps', method_rows):>9.1f}{mean('revisits', method_rows):>8.1f}"
                     f"{mean('turns', solved):>7.1f}"
                     f"{np.median([row['final_error_mode_m'] for row in method_rows]):>7.2f}"
                     f"{mean('decision_ms', method_rows):>9.2f}"
                     f"{np.mean([row['spl'] for row in method_rows]):>7.3f}")

    # Group the rows by episode
    by_episode = {}
    for row in rows:
        by_episode.setdefault(row["episode"], {})[row["method"]] = row
    common = [ep for ep, ep_rows in by_episode.items()
              if all(name in ep_rows and ep_rows[name]["success"] for name in names)]

    if len(names) > 1:
        # Table 2: only the episodes every method solved
        lines += ["", f"Paired: the {len(common)} of {len(by_episode)} episodes that every method solved "
                      f"(same episodes for all):",
                  f"{'method':<12}{'steps':>7}{'opt st':>7}{'path m':>8}{'opt m':>7}{'ratio':>7}{'shorter than':>18}"]
        for name in names:
            method_rows = [by_episode[ep][name] for ep in common]
            others = [other for other in names if other != name]
            wins = ""
            if len(others) == 1 and common:
                other = others[0]
                n_shorter = sum(by_episode[ep][name]["path_length_m"] < by_episode[ep][other]["path_length_m"] - 1e-9
                                for ep in common)
                wins = f"{other} {100 * n_shorter / len(common):.0f}%"
            lines.append(f"{name:<12}{mean('steps', method_rows):>7.1f}{mean('optimal_steps', method_rows):>7.1f}"
                         f"{mean('path_length_m', method_rows):>8.2f}{mean('optimal_m', method_rows):>7.2f}"
                         f"{mean('path_ratio', method_rows):>7.2f}{wins:>18}")

        # Table 3: every episode (failures included) against the A* baseline, with 95% bootstrap confidence intervals
        baseline = next((name for name in ("astar", "astar_slam") if name in names), names[-1])
        episodes = sorted(ep for ep, ep_rows in by_episode.items() if all(name in ep_rows for name in names))
        lines += ["", f"All {len(episodes)} episodes vs {baseline} (failures count: SPL 0, steps = episode limit), "
                      f"difference = method - {baseline}, [95% bootstrap CI]:",
                  f"{'method':<12}{'success%':>9}{'SPL':>7}{'dSPL':>8}{'dSPL CI':>18}{'steps':>7}{'dsteps':>8}"
                  f"{'dsteps CI':>18}{'fewer steps':>13}"]
        baseline_spl = np.array([by_episode[ep][baseline]["spl"] for ep in episodes])
        baseline_steps = np.array([by_episode[ep][baseline]["steps"] for ep in episodes], dtype=float)
        for name in names:
            spl = np.array([by_episode[ep][name]["spl"] for ep in episodes])
            steps = np.array([by_episode[ep][name]["steps"] for ep in episodes], dtype=float)
            success_rate = np.mean([by_episode[ep][name]["success"] for ep in episodes]) * 100
            diff_spl = spl - baseline_spl
            diff_steps = steps - baseline_steps
            ci_spl, ci_steps = boot_ci(diff_spl), boot_ci(diff_steps)
            fewer = np.mean(steps < baseline_steps) * 100
            lines.append(f"{name:<12}{success_rate:>9.1f}{spl.mean():>7.3f}{diff_spl.mean():>+8.3f}"
                         f"{f'[{ci_spl[0]:+.3f},{ci_spl[1]:+.3f}]':>18}{steps.mean():>7.1f}{diff_steps.mean():>+8.1f}"
                         f"{f'[{ci_steps[0]:+.1f},{ci_steps[1]:+.1f}]':>18}{fewer:>12.0f}%")

    lines += ["",
              "steps, path: the robot's moves and metres. opt st, opt m: moves and metres of the shortest path from the",
              "          start to the source on the true map (the ideal path in the GIFs). ratio: path / opt (1.00 = ideal).",
              "locate: steps until the most likely cell is within the success radius of the source (search phase);",
              "          approach: steps from locate to reaching the source (approach phase). turns: heading changes.",
              "all runs: mean blk (steps with the belief mean inside an obstacle), revisit, err (median final error),",
              "          ms/step (decision time per step), SPL (see below).",
              "shorter than: % of paired episodes where this method's path was shorter (ties count for neither).",
              "SPL: success weighted by path length, mean over all episodes of",
              "          success * opt / max(path, opt); 1 = ideal path every time, a failure scores 0.",
              "fewer steps: % of episodes where this method needed fewer steps than the baseline.",
              "A difference is significant when its CI does not contain 0."]
    return lines


def main():
    parser = argparse.ArgumentParser(description="Compare source-seeking methods over many random episodes")
    parser.add_argument("--map", choices=list(MAPS), default=None,
                        help="default: the model's map, else ros. random = new random map per episode (SLAM)")
    parser.add_argument("--downsample", type=int, default=None, help="default: the model's, else ros 4 / small 1")
    parser.add_argument("--max-steps", type=int, default=300, help="episode length limit")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--methods", nargs="+", choices=METHOD_NAMES, default=None,
                        help="default: rl and astar (astar_slam in SLAM mode); rl is skipped with a warning "
                             "if no model exists")
    parser.add_argument("--slam", action="store_true",
                        help="unknown map revealed by lidar (automatic for --map random and SLAM models)")
    parser.add_argument("--model", default=None, help="model name in models/ or a path to a .zip")
    parser.add_argument("--gif", type=int, default=3,
                        help="save GIFs of N random episodes (same episodes for every method)")
    parser.add_argument("--gif-episodes", type=int, nargs="+", default=[], metavar="I",
                        help="also save GIFs of these episode numbers (use --gif 0 for only these)")
    parser.add_argument("--seed-base", type=int, default=SEED_BASE,
                        help="episode i uses seed seed_base + i. Use a different value for a final held-out test")
    parser.add_argument("--out", default=None,
                        help="output folder name inside results/ (default: date_time_eval_map_model)")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample RL actions instead of the best one (avoids loops)")
    parser.add_argument("--handoff", type=float, default=0.0, metavar="P",
                        help="rl: once the most likely cell has probability above P, A* drives there "
                             "(0 = off; 0.95 used)")
    parser.add_argument("--loop-break", type=int, default=0, metavar="K",
                        help="rl: best move, but sample one when the best re-enters a cell visited K+ times (0 = off)")
    parser.add_argument("--success-radius", type=float, default=None,
                        help="m from the source that counts as found (default: the model's own, else 0.2)")
    add_sensor_args(parser)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
