'''
Shared code for the radiation source seeker: maps, sensor model, environment, methods, model files and GIFs.
Used by:
    rl_seeker_train.py      train a policy
    rl_seeker_evaluate.py   compare the methods over many random episodes
    rl_seeker_single.py     run the methods on one chosen start and goal

The robot does not know where the source is. A grid Bayes filter keeps a belief (the probability of the source
being in each free cell) and updates it with every radiation reading. The methods share the environment and the
belief filter, only the decision rule differs:
    rl          trained policy (MaskablePPO), looks at the whole belief map and picks the next move
    astar       A* to the most likely cell (mode), the belief mean if the mode can't be used, else the old path
    astar_slam  A* on the map built so far when the map is unknown (rl_seeker_slam.py)

Maps are text files holding a Python list of rows, row 0 = bottom (same as the ROS /map), 1 = obstacle.
'''

import ast
import hashlib
import heapq
import json
import math
import os
import re
import time
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# Maps

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (file, metres per cell in the file, default downsample)
MAPS = {
    "ros": ("maze.txt", 0.05, 4),          # map of the Gazebo world, 216x216 -> 54x54 cells of 0.2 m
    "small": ("small_maze.txt", 0.5, 1),   # 20x20 test maze, 10 m x 10 m
    "random": (None, 0.5, 1),              # SLAM mode: a new random 20x20 map every episode (rl_seeker_slam.py)
}
METHOD_NAMES = ["rl", "astar", "astar_slam"]


def default_downsample(map_name):
    return MAPS[map_name][2]


def load_full_map(map_name="ros"):
    ''' Load the map file at its own resolution. Returns (grid[y][x] with 1 = obstacle, metres per cell). '''
    file_name, file_res, _ = MAPS[map_name]
    with open(os.path.join(HERE, file_name), "r") as file:
        content = file.read()
    return np.array(ast.literal_eval(content), dtype=np.int8), file_res


def load_map(map_name="ros", downsample=None):
    ''' Load and downsample a map. Returns (maze_layout[y][x] with 1 = obstacle, metres per cell, md5 of the file). '''
    file_name, file_res, default_ds = MAPS[map_name]
    downsample = downsample or default_ds
    full_map, _ = load_full_map(map_name)
    md5 = hashlib.md5(full_map.tobytes()).hexdigest()

    # Cut the map to a multiple of the downsample factor
    height = (full_map.shape[0] // downsample) * downsample
    width = (full_map.shape[1] // downsample) * downsample

    # A coarse cell is an obstacle if any fine cell inside it is an obstacle
    blocks = full_map[:height, :width].reshape(height // downsample, downsample, width // downsample, downsample)
    maze_layout = blocks.max(axis=(1, 3))
    return maze_layout, file_res * downsample, md5


# Sensor model
#
# "gamma" (default): inverse square point source with wall attenuation and Poisson counts
#     lambda = S * eff * A * dt / (4 pi (d^2 + h^2)) * exp(-mu * L) + B * dt      [counts per reading]
#     z ~ Poisson(lambda)
#   S    source emission rate [gammas/s]           A    detector area [cm^2]       eff  detector efficiency
#   d    source to detector distance [cm]          h    detector height above the source [cm]
#   L    wall thickness on the straight line from the source to the detector [cm]
#   mu   attenuation coefficient of the walls [1/cm]                                B    background [counts/s]
# attenuation: "exp" = exp(-mu L), "binary" = no signal without line of sight, "none" = walls are transparent
#
# "legacy": lambda = (20 / (d^2 + 0.3^2) + 2) counts per reading (d in m), walls are transparent.
# Only used by the first models (trained before the gamma model existed).

SENSOR_DEFAULTS = {
    "sensor_model": "gamma",
    "source_gps": 3.0e5,          # gammas/s, roughly a 10 uCi Cs-137 check source
    "detector_area_cm2": 12.57,   # 4 pi cm^2
    "efficiency": 1.0,            # a real NaI detector is lower
    "background_cps": 5.0,        # low end of typical background readings
    "dwell_time_s": 1.0,          # one reading per step
    "detector_height_m": 0.3,     # keeps 1/d^2 finite when the robot is on top of the source
    "wall_mu_per_cm": 0.2,        # concrete-like walls at 662 keV (assumption)
    "attenuation": "exp",
}
LEGACY_SENSOR = {"sensor_model": "legacy"}


# Environment

ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (0, 0)]  # 8 moves, last = stay
STAY = 8


class SourceSeekEnv(gym.Env):
    ''' Grid world with a hidden radiation source. The robot moves one cell per step and takes a reading. '''
    metadata = {"render_modes": []}

    def __init__(self, map_name="ros", downsample=None, max_steps=300,
                 source_strength=20.0, source_height=0.3, background=2.0, dwell_time=1.0, sensor=None,
                 success_radius=0.2, allow_stay=False, curriculum=1.0, crop_size=27,
                 step_cost=0.1, info_weight=1.0, success_bonus=10.0, revisit_penalty=0.0,
                 approach_weight=0.0, true_distance_weight=0.0, shaping_gamma=0.99,
                 visit_channel="binary", visit_cap=4, revisit_from=2, hard_replay=0.0, hard_ratio=4.0):
        super().__init__()
        self.maze_layout, self.res, self.map_md5 = load_map(map_name, downsample)
        self.map_name = map_name
        self.H, self.W = self.maze_layout.shape
        self.max_steps = max_steps

        # Legacy sensor parameters
        self.A = source_strength          # counts/s * m^2
        self.h2 = source_height ** 2      # keeps 1/d^2 finite
        self.b = background               # counts/s
        self.dt = dwell_time              # seconds per reading

        # Sensor model (gamma or legacy, see SENSOR_DEFAULTS)
        self.sensor = {**SENSOR_DEFAULTS, **(sensor or {})}
        if self.sensor["sensor_model"] == "legacy":
            self.sensor = dict(LEGACY_SENSOR)
        self._atten = None                # wall attenuation between every pair of cells, built when first needed

        self.success_radius = success_radius
        self.allow_stay = allow_stay
        self.curriculum = curriculum      # 0 to 1, limits the start distance during training

        # Reward weights (see step())
        self.step_cost = step_cost                  # per cell moved (diagonal = 1.41 cells), staying also costs
        self.info_weight = info_weight              # per nat of entropy reduction of the belief
        self.success_bonus = success_bonus          # for reaching the source
        self.revisit_penalty = revisit_penalty      # for moving onto an already visited cell
        self.revisit_from = revisit_from            # the penalty starts from this visit (2 = every revisit)
        self.approach_weight = approach_weight      # per metre the move shortens the belief-weighted path distance
        self.true_distance_weight = true_distance_weight    # shaping on the true path distance to the source
        self.shaping_gamma = shaping_gamma          # must be the same as the PPO discount

        # Visited channels of the observation: "binary" (visited or not) or "count" (min(visits, visit_cap) / visit_cap)
        self.visit_channel = visit_channel
        self.visit_cap = visit_cap

        # Hard-episode replay (training only): start/source pairs that failed, or were solved with a path longer
        # than hard_ratio x the shortest path, are stored and replayed at the next resets with probability hard_replay
        self.hard_replay = hard_replay
        self.hard_ratio = hard_ratio
        self._hard = deque(maxlen=500)
        self.replayed = False

        self._geo = None                  # path distance between every pair of cells (m), built when first needed

        # Allowed moves: valid[y, x, action] is True if the move stays in the map, lands on a free cell
        # and does not cut a corner
        free = self.maze_layout == 0
        self.valid = np.zeros((self.H, self.W, len(ACTIONS)), dtype=bool)
        for y in range(self.H):
            for x in range(self.W):
                if not free[y, x]:
                    continue
                for action, (dx, dy) in enumerate(ACTIONS):
                    new_x, new_y = x + dx, y + dy
                    if not (0 <= new_x < self.W and 0 <= new_y < self.H and free[new_y, new_x]):
                        continue
                    # Diagonal moves need both side cells to be free
                    if dx != 0 and dy != 0 and not (free[y, new_x] and free[new_y, x]):
                        continue
                    self.valid[y, x, action] = True

        # Candidate source cells = the largest connected free area
        self.cand_cells = self._largest_component(free)                 # (N, 2) as (x, y)
        self.n_cand = len(self.cand_cells)
        self.cand_xy = (self.cand_cells + 0.5) * self.res               # cell centres in metres
        self.cand_index = -np.ones((self.H, self.W), dtype=np.int64)
        self.cand_index[self.cand_cells[:, 1], self.cand_cells[:, 0]] = np.arange(self.n_cand)
        self.max_entropy = math.log(self.n_cand)

        # Observation: two robot-centred views with the robot in the middle
        #   local   crop_size x crop_size cells at full resolution
        #   coarse  crop_size x crop_size pixels, each pixel = pool x pool cells, covers the whole map
        # Channels: local occupancy, belief, visited, then the same three for the coarse view
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.crop = crop_size
        self.pool = max(1, math.ceil((2 * max(self.H, self.W) - 1) / crop_size))
        self.R = (self.crop * self.pool) // 2 + 1        # padding around the map
        self.observation_space = spaces.Box(0.0, 1.0, shape=(6, self.crop, self.crop), dtype=np.float32)
        self._occ = (~free).astype(np.float32)
        self._occ_pad = np.pad(self._occ, self.R, constant_values=1.0)    # outside the map counts as obstacle
        self._ctg_cache = {}

    def _largest_component(self, free):
        ''' Find the largest connected area of free cells (flood fill). Returns an array of (x, y) cells. '''
        seen = np.zeros_like(free)
        largest = []
        for start_y in range(self.H):
            for start_x in range(self.W):
                if not free[start_y, start_x] or seen[start_y, start_x]:
                    continue
                component = []
                queue = deque([(start_x, start_y)])
                seen[start_y, start_x] = True
                while queue:
                    x, y = queue.popleft()
                    component.append((x, y))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        new_x, new_y = x + dx, y + dy
                        if 0 <= new_x < self.W and 0 <= new_y < self.H and free[new_y, new_x] \
                                and not seen[new_y, new_x]:
                            seen[new_y, new_x] = True
                            queue.append((new_x, new_y))
                if len(component) > len(largest):
                    largest = component
        return np.array(largest, dtype=np.int64)

    # Sensor

    def expected_counts(self, robot_xy, source_xy):
        ''' Legacy sensor: expected counts per reading, inverse square plus background, no walls. '''
        dist_sq = np.sum((np.asarray(source_xy) - np.asarray(robot_xy)) ** 2, axis=-1)
        return (self.A / (dist_sq + self.h2) + self.b) * self.dt

    def sensor_config(self):
        return dict(self.sensor)

    def attenuation_table(self):
        ''' exp(-mu L) for the straight line between every pair of candidate cells, with L measured on the
        full-resolution map. Saved in models/cache/ so it is only computed once per map. '''
        if self._atten is not None:
            return self._atten
        sensor = self.sensor
        if sensor["attenuation"] == "none":
            self._atten = np.ones((self.n_cand, self.n_cand), dtype=np.float32)
            return self._atten

        # Load the table if it was computed before
        if sensor["attenuation"] == "exp":
            tag = f"{sensor['attenuation']}_{sensor['wall_mu_per_cm']:g}"
        else:
            tag = "binary"
        cache_dir = os.path.join(HERE, "models", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"atten_{self.map_md5[:10]}_{self.W}x{self.H}_{tag}.npy")
        if os.path.exists(cache_file):
            self._atten = np.load(cache_file)
            return self._atten

        full_map, full_res = load_full_map(self.map_name)
        full_height, full_width = full_map.shape
        num_samples = 256
        t = (np.arange(num_samples) + 0.5) / num_samples          # sample points along each line
        cell_xy = self.cand_xy                                    # metres
        table = np.empty((self.n_cand, self.n_cand), dtype=np.float32)
        for i in range(self.n_cand):
            # Lines from cell i to every other cell
            line = cell_xy - cell_xy[i]                           # (N, 2)
            length_cm = np.linalg.norm(line, axis=1) * 100.0
            sample_x = cell_xy[i, 0] + line[:, 0, None] * t[None, :]      # (N, num_samples)
            sample_y = cell_xy[i, 1] + line[:, 1, None] * t[None, :]
            col = np.clip((sample_x / full_res).astype(np.int64), 0, full_width - 1)
            row = np.clip((sample_y / full_res).astype(np.int64), 0, full_height - 1)

            # Wall thickness = fraction of the samples inside walls x line length
            wall_fraction = full_map[row, col].mean(axis=1)
            wall_cm = wall_fraction * length_cm
            if sensor["attenuation"] == "binary":
                table[i] = (wall_cm == 0).astype(np.float32)
            else:
                table[i] = np.exp(-sensor["wall_mu_per_cm"] * wall_cm)

        # Save to a temporary file first so parallel training processes never read a half-written file
        temp_file = cache_file + f".{os.getpid()}.tmp.npy"
        np.save(temp_file, table)
        os.replace(temp_file, cache_file)
        self._atten = table
        return table

    def expected_counts_at(self, i):
        ''' Expected counts per reading with the detector on candidate cell i, for every possible source cell. '''
        if self.sensor["sensor_model"] == "legacy":
            return self.expected_counts(self.cand_xy[i], self.cand_xy)
        sensor = self.sensor
        dist_sq_cm = np.sum((self.cand_xy - self.cand_xy[i]) ** 2, axis=1) * 1e4 \
            + (sensor["detector_height_m"] * 100) ** 2
        source_term = sensor["source_gps"] * sensor["efficiency"] * sensor["detector_area_cm2"] \
            * sensor["dwell_time_s"] / (4 * np.pi)
        return source_term / dist_sq_cm * self.attenuation_table()[i] + sensor["background_cps"] * sensor["dwell_time_s"]

    def robot_xy(self):
        return (np.array(self.robot) + 0.5) * self.res

    def radiation_field(self):
        ''' Expected counts per reading with the detector on each cell, for the true source (only used for
        the GIFs). Returns an (H, W) array, NaN where the robot can't be. '''
        j = self.cand_index[self.source_cell[1], self.source_cell[0]]
        if self.sensor["sensor_model"] == "legacy":
            expected = self.expected_counts(self.cand_xy, self.source_xy)
        else:
            sensor = self.sensor
            dist_sq_cm = np.sum((self.cand_xy - self.source_xy) ** 2, axis=1) * 1e4 \
                + (sensor["detector_height_m"] * 100) ** 2
            source_term = sensor["source_gps"] * sensor["efficiency"] * sensor["detector_area_cm2"] \
                * sensor["dwell_time_s"] / (4 * np.pi)
            expected = source_term / dist_sq_cm * self.attenuation_table()[:, j] \
                + sensor["background_cps"] * sensor["dwell_time_s"]
        field = np.full((self.H, self.W), np.nan)
        field[self.cand_cells[:, 1], self.cand_cells[:, 0]] = expected
        return field

    # Belief

    def entropy(self):
        prob = self.belief
        nonzero = prob > 0
        return float(-np.sum(prob[nonzero] * np.log(prob[nonzero])))

    def _measure(self):
        ''' Take a reading at the robot and update the belief with the Poisson log-likelihood. '''
        expected = self.expected_counts_at(self.cand_index[self.robot[1], self.robot[0]])
        expected_true = expected[self.cand_index[self.source_cell[1], self.source_cell[0]]]
        count = self.np_random.poisson(expected_true)
        self.log_belief += count * np.log(expected) - expected
        self.log_belief -= self.log_belief.max()
        self.belief = np.exp(self.log_belief)
        self.belief /= self.belief.sum()
        self.last_count = int(count)
        self.counts.append(int(count))

    # Observation

    def _crop(self, padded, size):
        ''' size x size window of a padded map, centred on the robot. '''
        centre_x, centre_y = self.robot[0] + self.R, self.robot[1] + self.R
        half = size // 2
        return padded[centre_y - half: centre_y - half + size, centre_x - half: centre_x - half + size]

    def _obs(self):
        belief_map = np.zeros((self.H, self.W), dtype=np.float32)
        belief_map[self.cand_cells[:, 1], self.cand_cells[:, 0]] = self.belief
        belief_pad = np.pad(belief_map, self.R)
        visit_pad = np.pad(self._visit_map(), self.R)
        belief_max = belief_map.max()

        # Local view at full resolution
        local = [self._crop(self._occ_pad, self.crop),
                 self._crop(belief_pad, self.crop) / belief_max,
                 self._crop(visit_pad, self.crop)]

        # Coarse view: pool x pool cells per pixel
        big = self.crop * self.pool
        pool, crop = self.pool, self.crop
        occ_coarse = self._crop(self._occ_pad, big).reshape(crop, pool, crop, pool).mean(axis=(1, 3))
        belief_coarse = self._crop(belief_pad, big).reshape(crop, pool, crop, pool).sum(axis=(1, 3))
        visit_coarse = self._crop(visit_pad, big).reshape(crop, pool, crop, pool).max(axis=(1, 3))
        belief_coarse = belief_coarse / max(belief_coarse.max(), 1e-12)
        return np.stack(local + [occ_coarse, belief_coarse, visit_coarse]).astype(np.float32)

    def _visit_map(self):
        if self.visit_channel == "count":
            return np.minimum(self.visit_count, self.visit_cap).astype(np.float32) / self.visit_cap
        return self.visited.astype(np.float32)

    def action_masks(self):
        mask = self.valid[self.robot[1], self.robot[0]].copy()
        if not self.allow_stay:
            mask[STAY] = False
        return mask

    def set_curriculum(self, value):
        self.curriculum = float(value)

    # Belief estimates (used by A* and the statistics)

    def belief_grid(self):
        grid = np.zeros((self.H, self.W))
        grid[self.cand_cells[:, 1], self.cand_cells[:, 0]] = self.belief
        return grid

    def estimate_mean(self):
        mean_xy = np.sum(self.cand_cells * self.belief[:, None], axis=0)
        return (int(round(mean_xy[0])), int(round(mean_xy[1])))

    def estimate_mode(self):
        return tuple(int(v) for v in self.cand_cells[np.argmax(self.belief)])

    def estimate_error(self):
        mode_xy = (np.array(self.estimate_mode()) + 0.5) * self.res
        return float(np.linalg.norm(mode_xy - self.source_xy))

    # Path planning

    def cost_to_go(self, goal, cache=True):
        ''' Dijkstra from the goal (8 moves, diagonals cost sqrt(2)). Returns the path cost from every cell. '''
        goal = tuple(goal)
        if cache and goal in self._ctg_cache:
            return self._ctg_cache[goal]
        dist = np.full((self.H, self.W), np.inf)
        dist[goal[1], goal[0]] = 0.0
        open_list = [(0.0, goal)]
        while open_list:
            cost, (x, y) = heapq.heappop(open_list)
            if cost > dist[y, x]:
                continue
            for action in range(8):
                # Moves are symmetric, so expanding from the goal gives the cost to reach it
                if self.valid[y, x, action]:
                    dx, dy = ACTIONS[action]
                    new_cost = cost + (1.4142135 if dx and dy else 1.0)
                    if new_cost < dist[y + dy, x + dx]:
                        dist[y + dy, x + dx] = new_cost
                        heapq.heappush(open_list, (new_cost, (x + dx, y + dy)))
        if cache:
            if len(self._ctg_cache) > 2000:
                self._ctg_cache.clear()
            self._ctg_cache[goal] = dist
        return dist

    def optimal_target(self):
        ''' Nearest cell (by path length from the start) that counts as reaching the source.
        Returns (cell, shortest path length in m). '''
        dist = self.cost_to_go(self.path[0], cache=False)
        near = np.linalg.norm(self.cand_xy - self.source_xy, axis=1) <= self.success_radius
        cells = self.cand_cells[near]
        lengths = dist[cells[:, 1], cells[:, 0]]
        nearest = int(np.argmin(lengths))
        return tuple(int(v) for v in cells[nearest]), float(lengths[nearest] * self.res)

    def ideal_path(self):
        ''' Shortest path from the start to the true source (only for the GIFs, the robot never sees it). '''
        goal, _ = self.optimal_target()
        return self.plan_path(self.start_cell, goal)

    def plan_path(self, start, goal):
        ''' Shortest path from start to goal (same result as A*). Returns a list of cells, None if unreachable. '''
        dist = self.cost_to_go(goal)
        if not np.isfinite(dist[start[1], start[0]]):
            return None
        path = [tuple(start)]
        current = tuple(start)
        while current != tuple(goal):
            # Step to the neighbour with the lowest move cost + cost to go
            best_cell, best_cost = None, np.inf
            for action in range(8):
                if self.valid[current[1], current[0], action]:
                    dx, dy = ACTIONS[action]
                    cost = (1.4142135 if dx and dy else 1.0) + dist[current[1] + dy, current[0] + dx]
                    if cost < best_cost:
                        best_cell, best_cost = (current[0] + dx, current[1] + dy), cost
            current = best_cell
            path.append(current)
        return path

    # Gym API

    def check_cell(self, cell, what):
        ''' Raise a clear error if a cell given by the user can't be used. '''
        x, y = int(cell[0]), int(cell[1])
        cell = (x, y)
        if not (0 <= x < self.W and 0 <= y < self.H):
            raise ValueError(f"{what} {cell} is outside the map (x 0..{self.W - 1}, y 0..{self.H - 1})")
        if self.cand_index[y, x] < 0:
            dist = np.abs(self.cand_cells - np.array([x, y])).sum(axis=1)
            nearest = tuple(int(v) for v in self.cand_cells[np.argmin(dist)])
            kind = "an obstacle" if self.maze_layout[y, x] else "not reachable from the main area"
            raise ValueError(f"{what} {cell} is {kind}. Nearest usable cell: {nearest}")
        return (x, y)

    def reset(self, seed=None, options=None):
        ''' Start a new episode. options = {"start": (x, y), "source": (x, y)} fixes the cells, otherwise random. '''
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}

        # Replay a stored hard start/source pair (training only)
        self.replayed = False
        if (self.hard_replay and self._hard and options.get("source") is None and options.get("start") is None
                and rng.random() < self.hard_replay):
            index = int(rng.integers(len(self._hard)))
            start, source = self._hard[index]
            del self._hard[index]          # added again if it is still hard
            options = {"start": start, "source": source}
            self.replayed = True

        # Source cell
        if options.get("source") is not None:
            self.source_cell = self.check_cell(options["source"], "Goal (source)")
        else:
            self.source_cell = tuple(int(v) for v in self.cand_cells[rng.integers(self.n_cand)])
        self.source_xy = (np.array(self.source_cell) + 0.5) * self.res

        # Start cell: at least 1.5 m from the source, the curriculum limits the maximum distance
        if options.get("start") is not None:
            self.robot = self.check_cell(options["start"], "Start")
        else:
            dist = np.linalg.norm(self.cand_xy - self.source_xy, axis=1)
            max_dist = 1.5 + self.curriculum * dist.max()
            allowed = np.where((dist > max(1.5, self.success_radius + self.res)) & (dist <= max_dist))[0]
            if len(allowed) == 0:
                allowed = np.where(dist > self.success_radius + self.res)[0]
            self.robot = tuple(int(v) for v in self.cand_cells[rng.choice(allowed)])
        self.start_cell = self.robot

        # Statistics for the evaluation
        self.revisits = 0               # moves onto an already visited cell
        self.stays = 0                  # steps without moving
        self.turns = 0                  # changes of heading
        self.mean_blocked = 0           # steps where the belief mean is in an obstacle or unreachable
        self.localized_step = -1        # first step the most likely cell is within success_radius of the source
        self._last_move = None

        # Belief starts uniform over all candidate cells
        self.log_belief = np.zeros(self.n_cand)
        self.belief = np.full(self.n_cand, 1.0 / self.n_cand)
        self.visited = np.zeros((self.H, self.W), dtype=bool)
        self.visited[self.robot[1], self.robot[0]] = True
        self.visit_count = np.zeros((self.H, self.W), dtype=np.int32)
        self.visit_count[self.robot[1], self.robot[0]] = 1
        self.path = [self.robot]
        self.counts = []
        self.steps = 0
        self.path_length = 0.0

        # First reading at the start
        self._measure()
        self.prev_entropy = self.entropy()
        self.start_entropy = self.prev_entropy
        if self.approach_weight or self.true_distance_weight:
            self.geodesic_table()
        if self.true_distance_weight:
            self.prev_potential = self.true_potential()
        self._update_stats()
        return self._obs(), self._info(False)

    def geodesic_table(self):
        ''' Path distance (m) between every pair of candidate cells. Saved in models/cache/. '''
        if self._geo is not None:
            return self._geo
        cache_dir = os.path.join(HERE, "models", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"geodesic_{self.map_md5[:10]}_{self.W}x{self.H}.npy")
        if os.path.exists(cache_file):
            self._geo = np.load(cache_file)
        else:
            geo = np.empty((self.n_cand, self.n_cand), dtype=np.float32)
            for i, cell in enumerate(self.cand_cells):
                dist = self.cost_to_go(tuple(cell), cache=False)
                geo[i] = dist[self.cand_cells[:, 1], self.cand_cells[:, 0]] * self.res
            temp_file = cache_file + f".{os.getpid()}.tmp.npy"
            np.save(temp_file, geo)
            os.replace(temp_file, cache_file)
            self._geo = geo
        return self._geo

    def true_potential(self):
        ''' Shaping potential = -(true path distance from the robot to the source) in m. '''
        geo = self.geodesic_table()
        i = self.cand_index[self.robot[1], self.robot[0]]
        j = self.cand_index[self.source_cell[1], self.source_cell[0]]
        return -float(geo[i, j])

    def expected_distance(self):
        ''' Belief-weighted path distance from the robot to the source (m). '''
        i = self.cand_index[self.robot[1], self.robot[0]]
        return float(self.geodesic_table()[i] @ self.belief)

    def mean_is_blocked(self):
        mean_x, mean_y = self.estimate_mean()
        return not (0 <= mean_x < self.W and 0 <= mean_y < self.H and self.cand_index[mean_y, mean_x] >= 0)

    def _update_stats(self):
        if self.mean_is_blocked():
            self.mean_blocked += 1
        if self.localized_step < 0 and self.estimate_error() <= self.success_radius:
            self.localized_step = self.steps

    def _info(self, success):
        return {"is_success": success, "steps": self.steps, "path_length_m": self.path_length,
                "estimate_error_m": self.estimate_error(), "entropy": self.prev_entropy}

    def step(self, action):
        action = int(action)
        reward = 0.0

        # An invalid move becomes a stay (only possible if the action mask is ignored)
        if not self.valid[self.robot[1], self.robot[0], action]:
            action = STAY
            reward -= 1.0
        dx, dy = ACTIONS[action]
        step_cells = math.hypot(dx, dy)
        if action == STAY:
            self.stays += 1
        else:
            if self._last_move is not None and action != self._last_move:
                self.turns += 1
            self._last_move = action

        # Move the robot
        prev_robot = self.robot
        self.robot = (self.robot[0] + dx, self.robot[1] + dy)
        revisited = action != STAY and bool(self.visited[self.robot[1], self.robot[0]])
        if revisited:
            self.revisits += 1
        self.visited[self.robot[1], self.robot[0]] = True
        self.visit_count[self.robot[1], self.robot[0]] += 1
        self.path.append(self.robot)
        self.path_length += step_cells * self.res
        self.steps += 1

        # Take a reading and update the belief
        self._measure()
        self._update_stats()
        entropy = self.entropy()
        success = bool(np.linalg.norm(self.robot_xy() - self.source_xy) <= self.success_radius)

        # Reward
        reward += -self.step_cost * max(step_cells, 1.0)               # distance cost, staying also costs
        reward += self.info_weight * (self.prev_entropy - entropy)     # information gain (nats)
        if success:
            reward += self.success_bonus
        if self.revisit_penalty and revisited and self.visit_count[self.robot[1], self.robot[0]] >= self.revisit_from:
            reward -= self.revisit_penalty
        if self.approach_weight:
            # How much closer the move brought the robot to where the source probably is. Both positions use the
            # current belief, so a change of belief after the reading does not count as progress
            geo = self.geodesic_table()
            i_prev = self.cand_index[prev_robot[1], prev_robot[0]]
            i_now = self.cand_index[self.robot[1], self.robot[0]]
            reward += self.approach_weight * float((geo[i_prev] - geo[i_now]) @ self.belief)
        if self.true_distance_weight:
            # Potential-based shaping: w * (gamma * phi(new) - phi(old)), phi = -true path distance, 0 at the source
            potential = 0.0 if success else self.true_potential()
            reward += self.true_distance_weight * (self.shaping_gamma * potential - self.prev_potential)
            self.prev_potential = potential
        self.prev_entropy = entropy

        terminated = success
        truncated = self.steps >= self.max_steps

        # Store hard start/source pairs for replay
        if self.hard_replay and (terminated or truncated):
            geo = self.geodesic_table()
            shortest = geo[self.cand_index[self.start_cell[1], self.start_cell[0]],
                           self.cand_index[self.source_cell[1], self.source_cell[0]]]
            if not success or self.path_length > self.hard_ratio * max(shortest, self.res):
                self._hard.append((self.start_cell, self.source_cell))
        return self._obs(), reward, terminated, truncated, self._info(success)


# Methods

class AStarPlanner:
    ''' A* to a belief estimate. Goal in order of priority:
        1. the most likely cell (mode)
        2. the belief mean, if the mode can't be used (in an obstacle, unreachable, or the robot is already on it)
        3. the rest of the last planned path, if neither can be used
        4. wait and measure again, if there is no old path left '''
    name = "astar"

    def reset(self, env):
        self.old_path = []
        self.plan = None                # current planned path (drawn in the GIFs)
        self.mean_fallback_steps = 0    # steps planned to the mean because the mode could not be used
        self.old_path_steps = 0         # steps on the old path (or waiting) because neither goal could be used

    @staticmethod
    def _usable(env, cell):
        x, y = cell
        return 0 <= x < env.W and 0 <= y < env.H and env.cand_index[y, x] >= 0 and (x, y) != env.robot

    def act(self, env):
        # Try the mode first, then the mean
        for goal, is_mean in ((env.estimate_mode(), False), (env.estimate_mean(), True)):
            if not self._usable(env, goal):
                continue
            path = env.plan_path(env.robot, goal)
            if path is None or len(path) < 2:
                continue
            if is_mean:
                self.mean_fallback_steps += 1
            self.old_path = path[2:]
            self.plan = path
            return ACTIONS.index((path[1][0] - env.robot[0], path[1][1] - env.robot[1]))

        # Neither goal can be used: follow the old path, or wait
        self.old_path_steps += 1
        if not self.old_path:
            self.plan = None
            return STAY
        self.plan = [env.robot] + self.old_path
        next_cell = self.old_path.pop(0)
        return ACTIONS.index((next_cell[0] - env.robot[0], next_cell[1] - env.robot[1]))


class RLPolicy:
    ''' Trained policy.
        loop_break k > 0: take the best move, but if it would enter a cell already visited k times, sample a move
                          from the policy instead (gets the robot out of loops)
        handoff p > 0:    once more than p of the belief is on one cell, A* drives to that cell
                          (the policy searches, A* approaches). 0.95 is the setting used '''
    name = "rl"

    def __init__(self, model, deterministic=True, loop_break=0, handoff=0.0):
        self.model = model
        self.deterministic = deterministic
        self.loop_break = loop_break
        self.handoff = handoff

    def reset(self, env):
        self.rng = np.random.default_rng(0)
        self.visits = {}
        self.plan = None
        self.handoff_steps = 0          # steps driven by A* after the hand-off
        if self.handoff:
            if hasattr(env, "known"):
                from rl_seeker_slam import AStarSlam
                self._astar = AStarSlam()
            else:
                self._astar = AStarPlanner()
            self._astar.reset(env)

    def _probs(self, env, mask):
        ''' Probability of each move from the policy. '''
        import torch
        obs = torch.as_tensor(env._obs()[None])
        with torch.no_grad():
            distribution = self.model.policy.get_distribution(obs, action_masks=mask[None])
        return distribution.distribution.probs[0].numpy()

    def _count(self, env):
        self.visits[env.robot] = self.visits.get(env.robot, 0) + 1

    def would_loop(self, env, action, max_visits):
        dx, dy = ACTIONS[action]
        return self.visits.get((env.robot[0] + dx, env.robot[1] + dy), 0) >= max_visits

    def act(self, env):
        self._count(env)
        self.plan = None

        # Hand-off: A* drives once the belief is confident
        if self.handoff and env.belief.max() > self.handoff:
            action = self._astar.act(env)
            if action != STAY:          # no usable goal: let the policy move instead (it can't wait)
                self.plan = self._astar.plan
                self.handoff_steps += 1
                return action

        mask = env.action_masks()
        if not self.loop_break:
            action, _ = self.model.predict(env._obs(), action_masks=mask, deterministic=self.deterministic)
            return int(action)

        # Loop breaker: sample a move if the chosen one re-enters a cell visited loop_break times
        probs = self._probs(env, mask)
        if self.deterministic:
            action = int(np.argmax(probs))
        else:
            action = int(self.rng.choice(len(probs), p=probs / probs.sum()))
        if self.would_loop(env, action, self.loop_break):
            action = int(self.rng.choice(len(probs), p=probs / probs.sum()))
        return action


# Model and config files

def default_model_name(map_name):
    return f"rl_source_seeker_{map_name}"


def model_paths(name_or_path):
    ''' A bare name means models/<name>.zip, a path (with folders or .zip) is used as given.
    Returns (model .zip, config .json, short name). '''
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    if name_or_path.endswith(".zip") or os.sep in name_or_path or "/" in name_or_path:
        base = os.path.abspath(name_or_path)
        if base.endswith(".zip"):
            base = base[:-4]
    else:
        base = os.path.join(HERE, "models", name_or_path)
    config = base + "_config.json"

    # A checkpoint (models/checkpoints/<name>_<N>_steps.zip) uses the config of its model
    match = re.match(r"(.+)_(\d+)_steps$", os.path.basename(base))
    if not os.path.exists(config) and match:
        config = os.path.join(HERE, "models", match.group(1) + "_config.json")
    return base + ".zip", config, os.path.basename(base)


def env_config(map_name, downsample, max_steps, sensor=None, slam=False, success_radius=0.2, **reward):
    ''' Settings of an environment as a dict (saved in the model config).
        reward:  optional step_cost, info_weight, success_bonus, revisit_penalty, approach_weight, ...
        sensor:  dict overriding SENSOR_DEFAULTS, or {"sensor_model": "legacy"}
        slam:    unknown map revealed by a simulated lidar (always on for map "random") '''
    return {"map_name": map_name, "downsample": downsample, "max_steps": max_steps, "sensor": sensor,
            "slam": bool(slam or map_name == "random"), "success_radius": success_radius, **reward}


def success_radius_from_config(saved):
    # Models saved before the option existed used 0.5 m
    return saved.get("success_radius", 0.5)


def build_env(cfg):
    ''' SourceSeekEnv (known map) or SlamSeekEnv (unknown map) from an env_config dict. '''
    if cfg.get("slam") or cfg.get("map_name") == "random":
        from rl_seeker_slam import SlamSeekEnv
        return SlamSeekEnv(**cfg)
    slam_keys = ("slam", "lidar_range_m", "lidar_rays", "wall_prior", "map_size")
    known_map_cfg = {key: value for key, value in cfg.items() if key not in slam_keys}
    return SourceSeekEnv(**known_map_cfg)


def obs_from_config(saved):
    # Observation settings of a saved model (older models have none and used the binary visited channel)
    if not saved:
        return {}
    return {key: saved[key] for key in ("visit_channel", "visit_cap") if key in saved}


def sensor_from_config(saved):
    # Sensor of a saved model (models without a "sensor" entry used the legacy sensor)
    return saved.get("sensor") or dict(LEGACY_SENSOR)


def make_env(cfg, rank=0):
    def _init():
        import torch
        torch.set_num_threads(1)
        env = build_env(cfg)
        env.reset(seed=rank)
        return env
    return _init


try:
    import torch
    import torch.nn as nn
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    class SmallCNN(BaseFeaturesExtractor):
        ''' Small CNN for the 27x27 robot-centred views (the default NatureCNN needs at least 36x36). '''
        def __init__(self, observation_space, features_dim=256):
            super().__init__(observation_space, features_dim)
            channels = observation_space.shape[0]
            self.cnn = nn.Sequential(
                nn.Conv2d(channels, 32, 3, stride=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=2), nn.ReLU(),
                nn.Flatten())
            # Size of the CNN output for one observation
            with torch.no_grad():
                n_flatten = self.cnn(torch.zeros(1, *observation_space.shape)).shape[1]
            self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

        def forward(self, obs):
            return self.linear(self.cnn(obs))
except ImportError:
    # The A* baselines still run without torch installed
    SmallCNN = None


def policy_kwargs():
    return dict(features_extractor_class=SmallCNN,
                features_extractor_kwargs=dict(features_dim=256),
                normalize_images=False)


def latest_model(model_file, ckpt_dir, model_name):
    ''' Newest of the saved model and its checkpoints (to continue after an interrupted run). '''
    files = [model_file] if os.path.exists(model_file) else []
    if os.path.isdir(ckpt_dir):
        for file in os.listdir(ckpt_dir):
            if file.startswith(f"{model_name}_") and file.endswith("_steps.zip"):
                files.append(os.path.join(ckpt_dir, file))
    return max(files, key=os.path.getmtime) if files else None


def _has_tensorboard():
    try:
        import tensorboard  # noqa: F401
        return True
    except ImportError:
        return False


def load_rl_model(model_file, config_file, env, downsample):
    ''' Load a trained model after checking that it was trained on this map. '''
    from sb3_contrib import MaskablePPO
    with open(config_file) as file:
        saved = json.load(file)

    # Check SLAM / known map
    slam_model = bool(saved.get("slam"))
    slam_env = hasattr(env, "slam_settings")
    if slam_model != slam_env:
        raise ValueError(f"{model_file} was trained {'with' if slam_model else 'without'} SLAM (unknown map), "
                         f"but this run is {'with' if slam_env else 'without'}. "
                         + ("Add --slam." if slam_model else "Remove --slam / --map random."))

    # Check the map (SLAM models are meant for new maps, so only the grid size has to match)
    if slam_model:
        if list(env.observation_space.shape) != saved["obs_shape"] or env.W != saved.get("map_size", env.W):
            raise ValueError(f"{model_file} was trained on {saved.get('map_size')}x{saved.get('map_size')} maps; "
                             f"this map is {env.W}x{env.H}.")
    elif saved["map_md5"] != env.map_md5 or saved["downsample"] != downsample \
            or list(env.observation_space.shape) != saved["obs_shape"]:
        raise ValueError(f"{model_file} was trained with --map {saved['map_name']} --downsample {saved['downsample']}, "
                         f"but this run uses --map {env.map_name} --downsample {downsample}.")

    match = re.search(r"_(\d+)_steps\.zip$", model_file)
    steps = int(match.group(1)) if match else saved["timesteps"]
    print(f"Loaded {model_file} ({steps} training steps)")

    # Use SmallCNN from this file instead of the copy saved in the zip. The saved learning rate and clip schedules
    # only load on the Python version that saved them and are not needed here, so constants replace them
    return MaskablePPO.load(model_file, device="cpu", custom_objects={
        "policy_kwargs": policy_kwargs(), "learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.2})


def resolve_model(model_arg, map_arg, downsample_arg, need_rl, rl_required):
    ''' Find the model file and take the map and downsample from its config when they are not given.
    Returns (model_file, config_file, model_name, map_name, downsample, rl_available, saved config or None). '''
    model_file = config_file = model_name = None
    rl_available = False
    saved = None
    if need_rl:
        model_file, config_file, model_name = model_paths(model_arg or default_model_name(map_arg or "ros"))
        if os.path.exists(config_file):
            with open(config_file) as file:
                saved = json.load(file)
            map_arg = map_arg or saved["map_name"]
            downsample_arg = downsample_arg or saved["downsample"]
        rl_available = os.path.exists(model_file)
        if not rl_available:
            message = f"No trained model at {model_file}. Train one with: python rl_seeker_train.py"
            if rl_required or model_arg:
                raise FileNotFoundError(message)
            print(f"WARNING: {message}\n         Skipping rl, running the other methods.")
    map_name = map_arg or "ros"
    downsample = downsample_arg or default_downsample(map_name)
    return model_file, config_file, model_name, map_name, downsample, rl_available, saved


def add_sensor_args(parser, for_training=False):
    group = parser.add_argument_group("sensor (gamma model)")
    group.add_argument("--sensor", choices=["gamma", "legacy"], default=None,
                       help="gamma = physical model with wall attenuation; legacy = model of the first models. "
                            + ("default gamma" if for_training else "default: the model's own, else gamma"))
    group.add_argument("--source-gps", type=float, default=None,
                       help=f"gammas/s (default {SENSOR_DEFAULTS['source_gps']:g})")
    group.add_argument("--background-cps", type=float, default=None,
                       help=f"background counts/s (default {SENSOR_DEFAULTS['background_cps']:g})")
    group.add_argument("--wall-mu", type=float, default=None,
                       help=f"wall attenuation 1/cm (default {SENSOR_DEFAULTS['wall_mu_per_cm']:g})")
    group.add_argument("--attenuation", choices=["exp", "binary", "none"], default=None, help="default exp")


def choose_sensor(args, model_sensor=None):
    ''' Sensor for this run: command line options, then the model's own sensor, then the gamma defaults. '''
    if args.sensor == "legacy":
        return dict(LEGACY_SENSOR)
    if model_sensor and args.sensor is None:
        sensor = dict(model_sensor)
    else:
        sensor = {"sensor_model": "gamma"}
    if sensor.get("sensor_model") == "legacy":
        overrides = [args.source_gps, args.background_cps, args.wall_mu, args.attenuation]
        if any(value is not None for value in overrides):
            raise ValueError("Sensor options need --sensor gamma (this model was trained on the legacy sensor)")
        return sensor
    for key, value in (("source_gps", args.source_gps), ("background_cps", args.background_cps),
                       ("wall_mu_per_cm", args.wall_mu), ("attenuation", args.attenuation)):
        if value is not None:
            sensor[key] = value
    return {**SENSOR_DEFAULTS, **sensor}


def describe_sensor(sensor):
    if sensor.get("sensor_model") == "legacy":
        return "legacy (20/(d^2+0.09) + 2 counts, walls transparent)"
    return (f"gamma: {sensor['source_gps']:g} gps, background {sensor['background_cps']:g} cps, "
            f"walls {sensor['attenuation']} mu={sensor['wall_mu_per_cm']:g}/cm")


def make_method(name, model=None, stochastic=False, loop_break=0, handoff=0.0):
    if name == "rl":
        return RLPolicy(model, deterministic=not stochastic, loop_break=loop_break, handoff=handoff)
    if name == "astar_slam":
        from rl_seeker_slam import AStarSlam
        return AStarSlam()
    return {"astar": AStarPlanner}[name]()


# Running episodes

def run_episode(env, method, seed=None, options=None, record=False):
    ''' Run one search. Returns (statistics dict, frames for the GIF or None). '''
    env.allow_stay = method.name != "rl"    # the baselines may wait, the policy never stays
    obs, info = env.reset(seed=seed, options=options)
    _, optimal_m = env.optimal_target()
    ideal = env.ideal_path()
    optimal_steps = len(ideal) - 1 if ideal else ""
    method.reset(env)
    frames = [snapshot(env, method)] if record else None
    decide_time = 0.0
    done = False
    while not done:
        start_time = time.perf_counter()
        action = method.act(env)
        decide_time += time.perf_counter() - start_time
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if record:
            frames.append(snapshot(env, method))

    success = bool(info["is_success"])
    path_m = env.path_length
    mean_xy = (np.array(env.estimate_mean()) + 0.5) * env.res
    start_xy = (np.array(env.start_cell) + 0.5) * env.res
    stats = {
        "method": method.name,
        "start_x": env.start_cell[0], "start_y": env.start_cell[1],
        "goal_x": env.source_cell[0], "goal_y": env.source_cell[1],
        "start_goal_dist_m": round(float(np.linalg.norm(start_xy - env.source_xy)), 3),
        "success": int(success),
        "steps": env.steps,
        "path_length_m": round(path_m, 3),
        "optimal_m": round(optimal_m, 3),
        "optimal_steps": optimal_steps,
        "path_ratio": round(path_m / optimal_m, 3) if success and optimal_m > 0 else "",
        # SPL: success weighted by path length, 1 = shortest path, 0 = failure
        "spl": round(optimal_m / max(path_m, optimal_m), 4) if success and optimal_m > 0 else 0.0,
        "extra_m": round(path_m - optimal_m, 3) if success else "",
        "final_dist_to_goal_m": round(float(np.linalg.norm(env.robot_xy() - env.source_xy)), 3),
        "final_error_mode_m": round(env.estimate_error(), 3),
        "final_error_mean_m": round(float(np.linalg.norm(mean_xy - env.source_xy)), 3),
        "steps_to_localize": env.localized_step,
        "approach_steps": env.steps - env.localized_step if success and env.localized_step >= 0 else "",
        "start_entropy": round(env.start_entropy, 3),
        "final_entropy": round(env.entropy(), 3),
        "mean_in_obstacle_steps": env.mean_blocked,
        "mean_fallback_steps": getattr(method, "mean_fallback_steps", 0),
        "old_path_steps": getattr(method, "old_path_steps", 0),
        "handoff_steps": getattr(method, "handoff_steps", 0),
        "stay_steps": env.stays,
        "revisits": env.revisits,
        "turns": env.turns,
        "decision_ms": round(1000 * decide_time / max(1, env.steps), 3),
    }
    return stats, frames


def make_run_dir(kind, map_name, model_name=None, extra=None, out=None):
    ''' One folder per run: results/<out> or results/<YYYYmmdd_HHMMSS>_<kind>_<map>[_<model>][_<extra>]. '''
    if out is None:
        parts = [time.strftime("%Y%m%d_%H%M%S"), kind, map_name]
        parts += [part for part in (model_name, extra) if part]
        out = "_".join(parts)
    run_dir = os.path.join(HERE, "results", out)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def write_csv(rows, filename):
    with open(filename, "w") as file:
        file.write(",".join(rows[0].keys()) + "\n")
        for row in rows:
            file.write(",".join(str(value) for value in row.values()) + "\n")


# GIFs

def snapshot(env, method=None):
    ''' Everything the GIF needs from one step. '''
    plan = getattr(method, "plan", None)
    if hasattr(env, "visit_count"):
        visits = env.visit_count.copy()
    else:
        visits = env.visited.astype(np.int32)
    frame = {"belief": env.belief_grid(), "path": list(env.path), "robot": env.robot,
             "mean": env.estimate_mean(), "mode": env.estimate_mode(), "count": env.last_count,
             "method": getattr(method, "name", ""), "plan": list(plan) if plan else None,
             "visits": visits, "entropy": env.entropy()}
    if hasattr(env, "known"):
        frame["known"] = env.known.copy()
    return frame


def lidar_rays(range_cells, n_rays=90):
    ''' Cell offsets along each ray of a 360 degree lidar, nearest first (same as in rl_seeker_slam.py). '''
    rays = []
    for k in range(n_rays):
        angle = 2 * math.pi * k / n_rays
        cells, seen = [], set()
        for dist in np.arange(0.25, range_cells, 0.25):
            cell = (int(math.floor(0.5 + dist * math.cos(angle))), int(math.floor(0.5 + dist * math.sin(angle))))
            if cell != (0, 0) and cell not in seen:
                seen.add(cell)
                cells.append(cell)
        rays.append(cells)
    return rays


def lidar_scan(maze_layout, robot, rays, known):
    ''' Mark the cells a lidar at the robot sees in known (-1 unseen, 0 free, 1 wall). Each ray stops at a wall. '''
    height, width = maze_layout.shape
    robot_x, robot_y = robot
    known[robot_y, robot_x] = 0
    for ray in rays:
        for dx, dy in ray:
            x, y = robot_x + dx, robot_y + dy
            if not (0 <= x < width and 0 <= y < height):
                break
            if maze_layout[y, x]:
                known[y, x] = 1
                break
            known[y, x] = 0
    return known


def save_gif(env, frames, filename, title, lidar_range_m=3.5):
    ''' Save a 2x2 GIF, one frame per step:
        1 true world       real map, ideal (shortest) path, start, robot path, true source
        2 robot's view     what the robot has seen: unseen cells grey, cells the lidar revealed this step green,
                           lidar range, visited cells, its current plan (A*) or local view (RL), belief mode and mean.
                           With SLAM this is the robot's own map. With a known map the planner and the policy get
                           the whole map, the grey shows what a lidar (lidar_range_m) would have seen so far
        3 belief           the belief drawn as weighted particles (one per free cell, size = probability)
        4 radiation model  expected counts per reading for a detector on each cell, and the reading just taken
    Every panel uses the same symbols: start red square, robot path blue line, robot blue circle, true source green x,
    belief mean cyan triangle, belief mode magenta star, ideal path green dashed line. '''
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle, Rectangle
    from PIL import Image
    import io

    source = env.source_cell
    ideal = env.ideal_path()
    ideal = np.array(ideal) if ideal else None
    walls = env.maze_layout == 1
    field = env.radiation_field()
    field_min, field_max = np.nanmin(field), np.nanmax(field)
    lidar_range = getattr(env, "lidar_range", None)
    slam = "known" in frames[0]

    # Known map: work out what a lidar would have seen along the path
    if not slam:
        lidar_range = lidar_range_m / env.res
        rays = lidar_rays(lidar_range)
        seen = np.full(walls.shape, -1, dtype=np.int8)
        for frame in frames:
            frame["known"] = lidar_scan(env.maze_layout, frame["robot"], rays, seen).copy()
    crop = getattr(env, "crop", 27)
    cell_y, cell_x = np.mgrid[0:env.H, 0:env.W]
    extent = (-0.5, env.W - 0.5, -0.5, env.H - 0.5)

    def plot_markers(ax, frame, show_source=True, show_estimates=False):
        path = np.array(frame["path"])
        ax.plot(path[:, 0], path[:, 1], "b-", lw=1.5, label="robot path")
        ax.plot(*env.start_cell, "rs", ms=7, label="start")
        ax.plot(*frame["robot"], "bo", ms=7, label="robot")
        if show_source:
            ax.plot(*source, "gx", ms=10, mew=3, label="true source")
        if show_estimates:
            ax.plot(*frame["mean"], "c^", ms=7, label="belief mean")
            ax.plot(*frame["mode"], "m*", ms=9, label="belief mode")

    images = []
    prev_known = None
    for step, frame in enumerate(frames):
        fig, axs = plt.subplots(2, 2, figsize=(9.4, 9.6))

        # 1. True world
        ax = axs[0, 0]
        ax.imshow(env.maze_layout, origin="lower", cmap="Greys", vmin=0, vmax=1.5)
        if ideal is not None:
            ax.plot(ideal[:, 0], ideal[:, 1], color="#00b894", ls="--", lw=2, label="ideal path")
        plot_markers(ax, frame)
        ax.set_title("1. True world", fontsize=9)

        # 2. Robot's view of the world
        ax = axs[0, 1]
        rgb = np.ones(walls.shape + (3,))
        known = frame["known"]
        rgb[known == -1] = (0.78, 0.80, 0.84)        # unseen = grey
        rgb[known == 1] = (0.15, 0.15, 0.15)         # wall = dark grey
        if prev_known is not None:
            # Cells seen for the first time this step = green
            new = (prev_known == -1) & (known != -1)
            rgb[new & (known == 0)] = (0.70, 0.93, 0.72)
            rgb[new & (known == 1)] = (0.10, 0.45, 0.15)
        prev_known = known
        seen_percent = 100 * np.mean(known != -1)
        if slam:
            view_text = f"SLAM map, {seen_percent:.0f}% explored, green = seen this step"
        else:
            view_text = f"map given, lidar has seen {seen_percent:.0f}%, green = seen this step"

        # Visited cells get a blue tint, darker for more visits
        visit_shade = np.minimum(frame["visits"], 4)[..., None] / 4.0
        rgb = rgb * (1 - 0.45 * visit_shade) + np.array([0.15, 0.35, 0.9]) * 0.45 * visit_shade
        ax.imshow(rgb, origin="lower")
        if lidar_range:
            ax.add_patch(Circle(frame["robot"], lidar_range, fill=False, ls=":", lw=1, color="#2a6fdb",
                                label="lidar range"))
        if frame["plan"] and len(frame["plan"]) > 1:
            # The plan was made one step ago, the robot is now on its second cell
            plan = np.array(frame["plan"][1:])
            ax.plot(plan[:, 0], plan[:, 1], color="#f47230", lw=2, label="A* plan")
            ax.plot(*plan[-1], "o", mfc="none", mec="#f47230", mew=2, ms=10, label="A* goal")
        if frame["method"] == "rl":
            # Local view of the policy (it also gets a coarse view of the whole map)
            half = crop / 2
            ax.add_patch(Rectangle((frame["robot"][0] - half, frame["robot"][1] - half), crop, crop, fill=False,
                                   ls="--", lw=1, color="#6a4ce2", label="policy local view"))
        plot_markers(ax, frame, show_estimates=True)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_title(f"2. Robot's view: {view_text}\nblue tint = visited, reading {frame['count']} counts",
                     fontsize=9)

        # 3. Belief as weighted particles
        ax = axs[1, 0]
        ax.imshow(np.where(walls, 0.55, 1.0), origin="lower", cmap="gray", vmin=0, vmax=1)
        belief = frame["belief"]
        belief_norm = belief / max(belief.max(), 1e-12)
        keep = belief_norm > 1e-3
        ax.scatter(cell_x[keep], cell_y[keep], s=4 + 140 * belief_norm[keep], c="k",
                   alpha=0.35 + 0.5 * belief_norm[keep], lw=0, label="particles (size = probability)")
        plot_markers(ax, frame, show_estimates=True)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_title(f"3. Belief: max {belief.max():.2f}, entropy {frame['entropy']:.2f} nats", fontsize=9)

        # 4. Radiation model
        ax = axs[1, 1]
        image = ax.imshow(np.ma.masked_invalid(field), origin="lower", cmap="viridis",
                          norm=LogNorm(vmin=max(field_min, 1e-3), vmax=field_max))
        ax.imshow(np.ma.masked_where(~walls, walls), origin="lower", cmap="Greys", vmin=0, vmax=1.2)
        plot_markers(ax, frame)
        robot = frame["robot"]
        expected = field[robot[1], robot[0]]
        ax.set_title(f"4. Radiation model: expected counts per reading\nrobot reads {frame['count']} "
                     f"(expected {expected:.1f})", fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="counts per reading (log)")

        # One legend for all panels
        for ax in axs.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        handles = {}
        for ax in axs.ravel():
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, handle)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=6, fontsize=7, frameon=False)
        fig.suptitle(f"{title}  step {step}", fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=70)
        plt.close(fig)
        buffer.seek(0)
        images.append(Image.open(buffer).convert("P"))
    images[0].save(filename, save_all=True, append_images=images[1:], duration=200, loop=0)
