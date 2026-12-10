'''
Run the methods on one chosen start and goal (source) cell.

    python rl_seeker_single.py --model small_sc02_s1 --start 0 0 --goal 15 11 --loop-break 3 --handoff 0.95 --gif
    python rl_seeker_single.py --map small --start 0 0 --goal 15 11 --methods astar --gif --path
    python rl_seeker_single.py --model small_sc02_s1 --start 0 0 --goal 15 11 --methods rl --stochastic --runs 20

Positions are grid cells (x, y) with the origin at the bottom left:
    ros    54 x 54 cells of 0.2 m (a maze.txt cell divided by 4)
    small  20 x 20 cells of 0.5 m
Position in metres from the map corner = (cell + 0.5) * cell size.

--runs N repeats the same start and goal with different sensor noise (seed, seed + 1, ...).
Each run is saved in results/<date_time>_single_<map>_s<x>-<y>_g<x>-<y>/ (or results/<--out>/):
results.csv, summary.txt and <method>.gif.
'''

import argparse
import os

import numpy as np

from rl_seeker_core import (MAPS, METHOD_NAMES, add_sensor_args, build_env, choose_sensor, describe_sensor,
                            env_config, load_rl_model, make_method, make_run_dir, resolve_model, run_episode,
                            obs_from_config, save_gif, sensor_from_config, success_radius_from_config,
                            write_csv)


def mean_of(key, rows):
    values = [row[key] for row in rows if row[key] != "" and row[key] >= 0]
    return np.mean(values) if values else float("nan")


def main():
    # Command line options
    parser = argparse.ArgumentParser(description="Run methods on a fixed start and goal")
    parser.add_argument("--start", nargs=2, type=int, required=True, metavar=("X", "Y"), help="robot start cell")
    parser.add_argument("--goal", nargs=2, type=int, required=True, metavar=("X", "Y"), help="source cell")
    parser.add_argument("--methods", nargs="+", choices=METHOD_NAMES, default=None,
                        help="default: rl and astar (astar_slam with --slam)")
    parser.add_argument("--slam", action="store_true", help="the map is unknown at the start and revealed by lidar")
    parser.add_argument("--map", choices=list(MAPS), default=None, help="default: the model's map, else ros")
    parser.add_argument("--downsample", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--model", default=None, help="model name in models/ or a path to a .zip")
    parser.add_argument("--stochastic", action="store_true", help="sample RL actions instead of the best one")
    parser.add_argument("--loop-break", type=int, default=0, metavar="K",
                        help="rl: sample when the best move re-enters a cell visited K+ times")
    parser.add_argument("--handoff", type=float, default=0.0, metavar="P",
                        help="rl: once the most likely cell has probability above P, A* drives there "
                             "(0 = off; 0.95 used)")
    parser.add_argument("--success-radius", type=float, default=None, help="m (default: the model's own, else 0.2)")
    parser.add_argument("--seed", type=int, default=0, help="sensor noise seed")
    parser.add_argument("--runs", type=int, default=1, help="repeat with seeds seed..seed+runs-1")
    parser.add_argument("--gif", action="store_true", help="save a GIF of the first run of each method")
    parser.add_argument("--path", action="store_true", help="print the visited cells")
    parser.add_argument("--out", default=None, help="output folder name inside results/")
    add_sensor_args(parser)
    args = parser.parse_args()

    # Methods and model
    rl_required = args.methods is not None and "rl" in args.methods
    names = list(args.methods or ["rl", "astar"])
    model_file, config_file, model_name, map_name, downsample, rl_available, saved = resolve_model(
        args.model, args.map, args.downsample, "rl" in names, rl_required)
    if not rl_available:
        names = [name for name in names if name != "rl"]
    if map_name == "random":
        raise ValueError("Fixed start and goal need a fixed map: use --map small (add --slam for an unknown map)")
    slam = bool(args.slam or (saved and saved.get("slam")))
    if slam and args.methods is None:
        names = [("astar_slam" if name == "astar" else name) for name in names]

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
    model = load_rl_model(model_file, config_file, env, downsample) if "rl" in names else None
    start = env.check_cell(args.start, "Start")
    goal = env.check_cell(args.goal, "Goal (source)")
    options = {"start": start, "source": goal}
    print(f"\nMap '{map_name}' {env.W}x{env.H} @ {env.res:.2f} m | start {start} -> goal {goal} | "
          f"{args.runs} run(s) per method")
    print(f"Sensor: {describe_sensor(env.sensor_config())}" + ("  |  SLAM: map unknown, revealed by lidar" if slam else "")
          + f"  |  success within {radius:g} m")

    # Run every method
    tag = f"s{start[0]}-{start[1]}_g{goal[0]}-{goal[1]}"
    run_dir = make_run_dir("single", map_name, extra=tag, out=args.out)
    rows = []
    for name in names:
        method = make_method(name, model, args.stochastic, args.loop_break, args.handoff)
        for run in range(args.runs):
            stats, frames = run_episode(env, method, seed=args.seed + run, options=options,
                                        record=args.gif and run == 0)
            rows.append({"run": run, "seed": args.seed + run, **stats})
            if frames:
                label = f"{name}_{model_name}" if name == "rl" else name
                save_gif(env, frames, os.path.join(run_dir, f"{label}.gif"), name)
            if args.path and run == 0:
                print(f"  {name} path: " + " -> ".join(f"({x},{y})" for x, y in env.path))

    # Summary
    summary = [f"{'method':<12}{'success':>9}{'steps':>7}{'opt st':>7}{'path m':>8}{'opt m':>7}{'ratio':>7}"
               f"{'locate':>8}{'mean blk':>9}{'revisit':>8}{'turns':>7}"]
    for name in names:
        method_rows = [row for row in rows if row["method"] == name]
        solved = [row for row in method_rows if row["success"]]
        summary.append(f"{name:<12}{f'{len(solved)}/{len(method_rows)}':>9}{mean_of('steps', solved):>7.1f}"
                       f"{method_rows[0]['optimal_steps']:>7}{mean_of('path_length_m', solved):>8.2f}"
                       f"{method_rows[0]['optimal_m']:>7.2f}{mean_of('path_ratio', solved):>7.2f}"
                       f"{mean_of('steps_to_localize', method_rows):>8.1f}"
                       f"{mean_of('mean_in_obstacle_steps', method_rows):>9.1f}"
                       f"{mean_of('revisits', method_rows):>8.1f}{mean_of('turns', solved):>7.1f}")

    print("\n" + "\n".join(summary))
    write_csv(rows, os.path.join(run_dir, "results.csv"))
    with open(os.path.join(run_dir, "summary.txt"), "w") as file:
        file.write(f"start {start} goal {goal} map {map_name}\n" + "\n".join(summary) + "\n")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
