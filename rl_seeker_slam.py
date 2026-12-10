'''
Source search in an unknown map (SLAM mode).

The robot starts without a map. A simulated 360 degree lidar reveals cells (free or wall) every step, like the
occupancy grid from slam_toolbox, everything else stays unknown. The source can be in any cell that is not a known
wall, unexplored cells included. Every unknown cell on the line of sight is treated as a wall with probability
wall_prior, so readings from behind unexplored areas are not trusted too much. Every map has a path from the start
to the source, so cells cut off from the robot by known walls are removed from the belief.

Maps:
    random   a new random 20x20 map (0.5 m cells) every episode (rooms with doorways and/or clutter). A map is only
             used if A* finds a path from the random start to the true source, otherwise a new one is generated
    small    small_maze.txt (or any map in MAPS) as a fixed test map, still unknown at the start

Baseline:
    astar_slam   A* on the map built so far (unknown cells assumed passable), replanned every step, to the belief
                 mode; the belief mean if the mode can't be used; the old path if neither can; else wait
'''

import heapq
import math

import numpy as np
from gymnasium import spaces

from rl_seeker_core import (ACTIONS, STAY, SENSOR_DEFAULTS, LEGACY_SENSOR, SourceSeekEnv, load_map)

UNKNOWN, FREE, WALL = -1, 0, 1
SQRT2 = math.sqrt(2.0)


# Grid helpers (work on any map)

def valid_moves(passable):
    ''' valid[y, x, action] is True if the move stays in the map, lands on a passable cell and does not cut a
    corner. '''
    height, width = passable.shape
    padded = np.zeros((height + 2, width + 2), dtype=bool)
    padded[1:-1, 1:-1] = passable
    valid = np.zeros((height, width, len(ACTIONS)), dtype=bool)
    for action, (dx, dy) in enumerate(ACTIONS):
        target = padded[1 + dy:height + 1 + dy, 1 + dx:width + 1 + dx]
        allowed = passable & target
        if dx and dy:
            # Diagonal moves need both side cells to be passable
            allowed &= padded[1:height + 1, 1 + dx:width + 1 + dx] & padded[1 + dy:height + 1 + dy, 1:width + 1]
        valid[:, :, action] = allowed
    return valid


def dijkstra(valid, goal):
    ''' Path cost (in cells, diagonals cost sqrt(2)) from every cell to the goal. Moves are symmetric. '''
    height, width = valid.shape[:2]
    dist = np.full((height, width), np.inf)
    goal_x, goal_y = goal
    dist[goal_y, goal_x] = 0.0
    open_list = [(0.0, goal_x, goal_y)]
    while open_list:
        cost, x, y = heapq.heappop(open_list)
        if cost > dist[y, x]:
            continue
        for action in range(8):
            if valid[y, x, action]:
                dx, dy = ACTIONS[action]
                new_cost = cost + (SQRT2 if dx and dy else 1.0)
                if new_cost < dist[y + dy, x + dx]:
                    dist[y + dy, x + dx] = new_cost
                    heapq.heappush(open_list, (new_cost, x + dx, y + dy))
    return dist


def descend(valid, dist, start):
    ''' Follow a cost-to-go field from the start to its goal. Returns the list of cells, or None if unreachable. '''
    x, y = start
    if not np.isfinite(dist[y, x]):
        return None
    path = [(x, y)]
    while dist[y, x] > 0:
        best_cell, best_cost = None, np.inf
        for action in range(8):
            if valid[y, x, action]:
                dx, dy = ACTIONS[action]
                cost = (SQRT2 if dx and dy else 1.0) + dist[y + dy, x + dx]
                if cost < best_cost:
                    best_cell, best_cost = (x + dx, y + dy), cost
        x, y = best_cell
        path.append(best_cell)
    return path


def astar_path_exists(free, start, goal):
    ''' A* search (8 moves, no corner cutting, octile heuristic). Returns True if the goal can be reached. '''
    valid = valid_moves(free)
    height, width = free.shape
    goal_x, goal_y = goal

    def heuristic(x, y):
        return max(abs(x - goal_x), abs(y - goal_y)) + (SQRT2 - 1) * min(abs(x - goal_x), abs(y - goal_y))

    g_cost = np.full((height, width), np.inf)
    start_x, start_y = start
    g_cost[start_y, start_x] = 0.0
    open_list = [(heuristic(start_x, start_y), start_x, start_y)]
    while open_list:
        _, x, y = heapq.heappop(open_list)
        if (x, y) == (goal_x, goal_y):
            return True
        for action in range(8):
            if valid[y, x, action]:
                dx, dy = ACTIONS[action]
                new_g = g_cost[y, x] + (SQRT2 if dx and dy else 1.0)
                if new_g < g_cost[y + dy, x + dx]:
                    g_cost[y + dy, x + dx] = new_g
                    heapq.heappush(open_list, (new_g + heuristic(x + dx, y + dy), x + dx, y + dy))
    return False


# Random map generator

def generate_map(rng, size=20, min_wall=0.08, max_wall=0.35):
    ''' Random indoor-like map: rooms split by walls with doorways, clutter (wall segments and blocks), or both. '''
    while True:
        grid = np.zeros((size, size), dtype=np.int8)
        style = rng.choice(["rooms", "clutter", "mixed"], p=[0.35, 0.3, 0.35])
        if style in ("rooms", "mixed"):
            _divide(grid, rng, 0, 0, size, size, depth=0, max_depth=int(rng.integers(2, 4)))
        if style in ("clutter", "mixed"):
            # Wall segments
            num_segments = int(rng.integers(3, 9) if style == "clutter" else rng.integers(1, 4))
            for _ in range(num_segments):
                x, y = int(rng.integers(0, size)), int(rng.integers(0, size))
                length = int(rng.integers(2, 8))
                if rng.random() < 0.5:
                    grid[y, x:min(size, x + length)] = 1
                else:
                    grid[y:min(size, y + length), x] = 1
            # 2x2 blocks
            for _ in range(int(rng.integers(0, 4))):
                x, y = int(rng.integers(0, size - 1)), int(rng.integers(0, size - 1))
                grid[y:y + 2, x:x + 2] = 1
        # Keep the map if the amount of wall is reasonable
        wall_fraction = grid.mean()
        if min_wall <= wall_fraction <= max_wall:
            return grid


def _divide(grid, rng, x0, y0, width, height, depth, max_depth):
    ''' Recursive division: split the area with a wall that has one or two doorways. '''
    if depth >= max_depth or width < 7 or height < 7:
        return
    if width >= height:
        # Vertical wall
        wall_x = int(rng.integers(x0 + 3, x0 + width - 3))
        grid[y0:y0 + height, wall_x] = 1
        for _ in range(int(rng.integers(1, 3))):
            door = int(rng.integers(y0, y0 + height - 1))
            grid[door:door + int(rng.integers(1, 3)), wall_x] = 0
        _divide(grid, rng, x0, y0, wall_x - x0, height, depth + 1, max_depth)
        _divide(grid, rng, wall_x + 1, y0, x0 + width - wall_x - 1, height, depth + 1, max_depth)
    else:
        # Horizontal wall
        wall_y = int(rng.integers(y0 + 3, y0 + height - 3))
        grid[wall_y, x0:x0 + width] = 1
        for _ in range(int(rng.integers(1, 3))):
            door = int(rng.integers(x0, x0 + width - 1))
            grid[wall_y, door:door + int(rng.integers(1, 3))] = 0
        _divide(grid, rng, x0, y0, width, wall_y - y0, depth + 1, max_depth)
        _divide(grid, rng, x0, wall_y + 1, width, y0 + height - wall_y - 1, depth + 1, max_depth)


# Environment

class SlamSeekEnv(SourceSeekEnv):
    ''' Same interface as SourceSeekEnv (so training, evaluation, GIFs and the policy work the same way),
    but the map is unknown and revealed by a simulated lidar. '''

    def __init__(self, map_name="random", downsample=None, max_steps=300, sensor=None, success_radius=0.2,
                 allow_stay=False, curriculum=1.0, crop_size=27, step_cost=0.1, info_weight=0.0,
                 success_bonus=10.0, revisit_penalty=0.0, approach_weight=0.0, true_distance_weight=1.0,
                 shaping_gamma=0.99, lidar_range_m=3.5, lidar_rays=90, wall_prior=0.2, map_size=20,
                 slam=True, **_ignored):
        if approach_weight:
            raise ValueError("The belief approach term needs a known map; use --true-distance-weight in SLAM mode")
        import gymnasium as gym
        gym.Env.__init__(self)

        # Map
        self.map_name = map_name
        self.random_maps = map_name == "random"
        if self.random_maps:
            self.res = 0.5
            self.H = self.W = map_size
            self.map_md5 = "random"
            self.maze_layout = np.zeros((map_size, map_size), dtype=np.int8)
        else:
            self.maze_layout, self.res, self.map_md5 = load_map(map_name, downsample)
            self.H, self.W = self.maze_layout.shape

        # Episode and reward settings
        self.max_steps = max_steps
        self.success_radius = success_radius
        self.allow_stay = allow_stay
        self.curriculum = curriculum
        self.step_cost = step_cost
        self.info_weight = info_weight
        self.success_bonus = success_bonus
        self.revisit_penalty = revisit_penalty
        self.approach_weight = 0.0
        self.true_distance_weight = true_distance_weight
        self.shaping_gamma = shaping_gamma

        # Lidar and sensor
        self.lidar_range = lidar_range_m / self.res          # in cells
        self.lidar_rays = lidar_rays
        self.wall_prior = wall_prior
        self.sensor = {**SENSOR_DEFAULTS, **(sensor or {})}
        if self.sensor["sensor_model"] == "legacy":
            raise ValueError("SLAM mode uses the gamma sensor model")
        self.slam_settings = {"slam": True, "lidar_range_m": lidar_range_m, "lidar_rays": lidar_rays,
                              "wall_prior": wall_prior, "map_size": map_size}

        # Every cell is a possible source location until it is seen to be a wall
        self.n_cand = self.H * self.W
        cell_y, cell_x = np.mgrid[0:self.H, 0:self.W]
        self.cand_cells = np.stack([cell_x.ravel(), cell_y.ravel()], axis=1).astype(np.int64)
        self.cand_xy = (self.cand_cells + 0.5) * self.res
        self.cand_index = np.arange(self.n_cand).reshape(self.H, self.W)
        self._n_samp = int(3 * max(self.H, self.W))

        # Lidar rays: the cell offsets each ray passes through, nearest first
        self._rays = []
        for k in range(lidar_rays):
            angle = 2 * math.pi * k / lidar_rays
            cells, seen = [], set()
            for dist in np.arange(0.25, self.lidar_range, 0.25):
                cell = (int(math.floor(0.5 + dist * math.cos(angle))), int(math.floor(0.5 + dist * math.sin(angle))))
                if cell != (0, 0) and cell not in seen:
                    seen.add(cell)
                    cells.append(cell)
            self._rays.append(cells)

        # Observation channels: known wall, unknown, belief, visited (local view), then the same four (coarse view)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.crop = crop_size
        self.pool = max(1, math.ceil((2 * max(self.H, self.W) - 1) / crop_size))
        self.R = (self.crop * self.pool) // 2 + 1
        self.observation_space = spaces.Box(0.0, 1.0, shape=(8, self.crop, self.crop), dtype=np.float32)
        self.rejected_maps = 0

    def sensor_config(self):
        return dict(self.sensor)

    def set_curriculum(self, value):
        self.curriculum = float(value)

    def _new_layout(self, rng, options):
        ''' Pick the map, source and start. A random map is only kept if A* finds a path from the start to the
        source. '''
        while True:
            if self.random_maps:
                self.maze_layout = generate_map(rng, self.H)
            free = self.maze_layout == 0

            # Source
            if options.get("source") is not None:
                source = tuple(int(v) for v in options["source"])
                if not free[source[1], source[0]]:
                    raise ValueError(f"Goal (source) {source} is inside an obstacle")
            else:
                free_y, free_x = np.nonzero(free)
                index = int(rng.integers(len(free_x)))
                source = (int(free_x[index]), int(free_y[index]))
            source_xy = (np.array(source) + 0.5) * self.res

            # Start
            if options.get("start") is not None:
                start = tuple(int(v) for v in options["start"])
                if not free[start[1], start[0]]:
                    raise ValueError(f"Start {start} is inside an obstacle")
            else:
                free_y, free_x = np.nonzero(free)
                dist = np.linalg.norm((np.stack([free_x, free_y], 1) + 0.5) * self.res - source_xy, axis=1)
                diagonal = math.hypot(self.W, self.H) * self.res
                min_dist = max(1.5, self.success_radius + self.res)
                allowed = np.nonzero((dist > min_dist) & (dist <= 1.5 + self.curriculum * diagonal))[0]
                if len(allowed) == 0:
                    # Curriculum range empty (early in training): any distance, as in the known-map environment
                    allowed = np.nonzero(dist > self.success_radius + self.res)[0]
                if len(allowed) == 0:
                    self.rejected_maps += 1
                    if not self.random_maps and options.get("source") is not None:
                        raise ValueError("No start position far enough from this goal")
                    continue
                index = int(rng.choice(allowed))
                start = (int(free_x[index]), int(free_y[index]))

            if astar_path_exists(free, start, source):
                return start, source
            self.rejected_maps += 1
            if options.get("start") is not None and options.get("source") is not None:
                raise ValueError(f"No path from start {start} to goal {source} on this map")

    def reset(self, seed=None, options=None):
        import gymnasium as gym
        gym.Env.reset(self, seed=seed)
        rng = self.np_random
        options = options or {}
        self.robot, self.source_cell = self._new_layout(rng, options)
        self.start_cell = self.robot
        self.source_xy = (np.array(self.source_cell) + 0.5) * self.res

        # True map (only for the reward, the statistics and the GIFs)
        self._true_free = self.maze_layout == 0
        self._true_valid = valid_moves(self._true_free)
        self._dist_to_source = dijkstra(self._true_valid, self.source_cell)    # true path distance in cells

        # What the robot knows
        self.known = np.full((self.H, self.W), UNKNOWN, dtype=np.int8)
        self.log_belief = np.zeros(self.n_cand)
        self.belief = np.full(self.n_cand, 1.0 / self.n_cand)
        self.visited = np.zeros((self.H, self.W), dtype=bool)
        self.visited[self.robot[1], self.robot[0]] = True
        self.path = [self.robot]
        self.counts = []
        self.steps = 0
        self.path_length = 0.0
        self.revisits = self.stays = self.turns = self.mean_blocked = 0
        self.localized_step = -1
        self._last_move = None

        # First lidar scan and reading at the start
        self._lidar()
        self._measure()
        self.prev_entropy = self.entropy()
        self.start_entropy = self.prev_entropy
        self.prev_potential = self.true_potential()
        self._update_stats()
        return self._obs(), self._info(False)

    # Lidar and map knowledge

    def _lidar(self):
        robot_x, robot_y = self.robot
        self.known[robot_y, robot_x] = FREE
        for ray in self._rays:
            for dx, dy in ray:
                x, y = robot_x + dx, robot_y + dy
                if not (0 <= x < self.W and 0 <= y < self.H):
                    break
                if self.maze_layout[y, x]:
                    self.known[y, x] = WALL
                    break
                self.known[y, x] = FREE

        # The source is never inside a wall
        walls = (self.known == WALL).ravel()
        self.log_belief[walls] = -np.inf

        # The source can always be reached, so cells cut off from the robot by known walls can't hold it.
        # Without this the belief can settle inside a solid block of wall the lidar never sees
        self.log_belief[~self._reachable().ravel()] = -np.inf

    def _reachable(self):
        ''' Cells connected to the robot through cells that are not known walls (4 directions). '''
        passable = self.known != WALL
        seen = np.zeros_like(passable)
        robot_x, robot_y = self.robot
        seen[robot_y, robot_x] = True
        stack = [(robot_x, robot_y)]
        while stack:
            x, y = stack.pop()
            for new_x, new_y in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= new_x < self.W and 0 <= new_y < self.H and passable[new_y, new_x] and not seen[new_y, new_x]:
                    seen[new_y, new_x] = True
                    stack.append((new_x, new_y))
        return seen

    # Radiation model on the partial map

    def _line_stats(self, i, grids):
        ''' For the straight lines from cell i to every cell: the length (cm) and, for each grid in grids, the
        fraction of the line inside cells where that grid is True (end cells not counted). '''
        t = (np.arange(self._n_samp) + 0.5) / self._n_samp
        line = self.cand_xy - self.cand_xy[i]
        sample_x = self.cand_xy[i, 0] + line[:, 0, None] * t[None, :]
        sample_y = self.cand_xy[i, 1] + line[:, 1, None] * t[None, :]
        col = np.clip((sample_x / self.res).astype(np.int64), 0, self.W - 1)
        row = np.clip((sample_y / self.res).astype(np.int64), 0, self.H - 1)
        cell = row * self.W + col
        inside = (cell != i) & (cell != np.arange(self.n_cand)[:, None])
        length_cm = np.linalg.norm(line, axis=1) * 100.0
        fractions = [(grid.ravel()[cell] & inside).mean(axis=1) for grid in grids]
        return length_cm, fractions

    def _signal(self, dist_sq_cm):
        ''' Source counts per reading without walls. '''
        sensor = self.sensor
        source_term = sensor["source_gps"] * sensor["efficiency"] * sensor["detector_area_cm2"] \
            * sensor["dwell_time_s"] / (4 * np.pi)
        return source_term / (dist_sq_cm + (sensor["detector_height_m"] * 100) ** 2)

    def radiation_field(self):
        ''' Expected counts per reading with the detector on each cell, for the true source and the true walls
        (only used for the GIFs). NaN on walls. '''
        sensor = self.sensor
        j = self.cand_index[self.source_cell[1], self.source_cell[0]]
        dist_sq = np.sum((self.cand_xy - self.source_xy) ** 2, axis=1) * 1e4
        length, (true_wall,) = self._line_stats(j, [self.maze_layout == 1])
        expected = self._signal(dist_sq) * np.exp(-sensor["wall_mu_per_cm"] * true_wall * length) \
            + sensor["background_cps"] * sensor["dwell_time_s"]
        field = expected.reshape(self.H, self.W)
        return np.where(self.maze_layout == 1, np.nan, field)

    def _measure(self):
        sensor = self.sensor
        i = self.cand_index[self.robot[1], self.robot[0]]
        j = self.cand_index[self.source_cell[1], self.source_cell[0]]
        dist_sq = np.sum((self.cand_xy - self.cand_xy[i]) ** 2, axis=1) * 1e4
        background = sensor["background_cps"] * sensor["dwell_time_s"]
        length, (known_wall, unknown, true_wall) = self._line_stats(
            i, [self.known == WALL, self.known == UNKNOWN, self.maze_layout == 1])

        # Reading: the real walls attenuate
        expected_true = self._signal(dist_sq[j]) * np.exp(-sensor["wall_mu_per_cm"] * true_wall[j] * length[j]) \
            + background
        count = int(self.np_random.poisson(expected_true))

        # Likelihood for every candidate cell: known walls attenuate, and each unknown cell on the line is a wall
        # with probability wall_prior, so the line is either clear or blocked
        expected_clear = self._signal(dist_sq) * np.exp(-sensor["wall_mu_per_cm"] * known_wall * length) + background
        n_unknown = unknown * length / (self.res * 100.0)
        log_clear_prob = n_unknown * math.log(1.0 - self.wall_prior)
        log_clear = count * np.log(expected_clear) - expected_clear
        log_blocked = count * math.log(background) - background
        with np.errstate(divide="ignore"):
            log_blocked_prob = np.log(-np.expm1(log_clear_prob))     # log(1 - p), -inf when the line is fully known
        log_likelihood = np.logaddexp(log_clear_prob + log_clear, log_blocked_prob + log_blocked)

        # Update the belief
        finite = np.isfinite(self.log_belief)
        self.log_belief[finite] += log_likelihood[finite]
        self.log_belief -= self.log_belief[finite].max()
        self.belief = np.where(finite, np.exp(self.log_belief), 0.0)
        self.belief /= self.belief.sum()
        self.last_count = count
        self.counts.append(count)

    # Observation

    def _obs(self):
        belief_map = self.belief.reshape(self.H, self.W).astype(np.float32)
        wall = (self.known == WALL).astype(np.float32)
        unknown = (self.known == UNKNOWN).astype(np.float32)
        wall_pad = np.pad(wall, self.R, constant_values=1.0)        # outside the map counts as wall
        unknown_pad = np.pad(unknown, self.R)
        belief_pad = np.pad(belief_map, self.R)
        visit_pad = np.pad(self.visited.astype(np.float32), self.R)
        crop, pool, big = self.crop, self.pool, self.crop * self.pool

        # Local view at full resolution
        local = [self._crop(wall_pad, crop), self._crop(unknown_pad, crop),
                 self._crop(belief_pad, crop) / max(belief_map.max(), 1e-12), self._crop(visit_pad, crop)]

        # Coarse view: pool x pool cells per pixel
        belief_coarse = self._crop(belief_pad, big).reshape(crop, pool, crop, pool).sum(axis=(1, 3))
        coarse = [self._crop(wall_pad, big).reshape(crop, pool, crop, pool).mean(axis=(1, 3)),
                  self._crop(unknown_pad, big).reshape(crop, pool, crop, pool).mean(axis=(1, 3)),
                  belief_coarse / max(belief_coarse.max(), 1e-12),
                  self._crop(visit_pad, big).reshape(crop, pool, crop, pool).max(axis=(1, 3))]
        return np.stack(local + coarse).astype(np.float32)

    def action_masks(self):
        ''' The robot can only move onto cells it knows are free. '''
        robot_x, robot_y = self.robot
        known_free = self.known == FREE
        mask = np.zeros(len(ACTIONS), dtype=bool)
        for action, (dx, dy) in enumerate(ACTIONS[:8]):
            new_x, new_y = robot_x + dx, robot_y + dy
            if not (0 <= new_x < self.W and 0 <= new_y < self.H) or not known_free[new_y, new_x] \
                    or not self._true_free[new_y, new_x]:
                continue
            if dx and dy and not (known_free[robot_y, new_x] and known_free[new_y, robot_x]):
                continue
            mask[action] = True
        mask[STAY] = self.allow_stay
        return mask

    # Distances on the true map (reward, evaluation and GIFs only, the policy never sees them)

    def true_potential(self):
        return -float(self._dist_to_source[self.robot[1], self.robot[0]]) * self.res

    def optimal_target(self):
        dist = dijkstra(self._true_valid, self.start_cell)
        near = np.linalg.norm(self.cand_xy - self.source_xy, axis=1) <= self.success_radius
        cells = self.cand_cells[near & self._true_free.ravel()]
        lengths = dist[cells[:, 1], cells[:, 0]]
        nearest = int(np.argmin(lengths))
        self._ideal_goal = tuple(int(v) for v in cells[nearest])
        return self._ideal_goal, float(lengths[nearest] * self.res)

    def ideal_path(self):
        goal, _ = self.optimal_target()
        return descend(self._true_valid, dijkstra(self._true_valid, goal), self.start_cell)

    def mean_is_blocked(self):
        mean_x, mean_y = self.estimate_mean()
        return not (0 <= mean_x < self.W and 0 <= mean_y < self.H and self.known[mean_y, mean_x] != WALL)

    def step(self, action):
        action = int(action)
        reward = 0.0
        if not self.action_masks()[action] and action != STAY:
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
        self.robot = (self.robot[0] + dx, self.robot[1] + dy)
        revisited = action != STAY and bool(self.visited[self.robot[1], self.robot[0]])
        if revisited:
            self.revisits += 1
        self.visited[self.robot[1], self.robot[0]] = True
        self.path.append(self.robot)
        self.path_length += step_cells * self.res
        self.steps += 1

        # Scan, take a reading and update the belief
        self._lidar()
        self._measure()
        self._update_stats()
        entropy = self.entropy()
        success = bool(np.linalg.norm(self.robot_xy() - self.source_xy) <= self.success_radius)

        # Reward
        reward += -self.step_cost * max(step_cells, 1.0)
        reward += self.info_weight * (self.prev_entropy - entropy)
        if success:
            reward += self.success_bonus
        if self.revisit_penalty and revisited:
            reward -= self.revisit_penalty
        if self.true_distance_weight:
            potential = 0.0 if success else self.true_potential()
            reward += self.true_distance_weight * (self.shaping_gamma * potential - self.prev_potential)
            self.prev_potential = potential
        self.prev_entropy = entropy
        return self._obs(), reward, success, self.steps >= self.max_steps, self._info(success)


# Baseline: A* + SLAM

class AStarSlam:
    ''' A* on the map built so far (unknown cells assumed passable), replanned every step, to the belief mode;
    to the belief mean if the mode can't be used; the old path if neither can; else wait and measure. '''
    name = "astar_slam"

    def reset(self, env):
        self.old_path = []
        self.plan = None                # current planned path (drawn in the GIFs)
        self.mean_fallback_steps = 0
        self.old_path_steps = 0

    def act(self, env):
        passable = env.known != WALL
        valid = valid_moves(passable)
        mask = env.action_masks()

        # Try the mode first, then the mean
        for goal, is_mean in ((env.estimate_mode(), False), (env.estimate_mean(), True)):
            goal_x, goal_y = goal
            if not (0 <= goal_x < env.W and 0 <= goal_y < env.H) or not passable[goal_y, goal_x] or goal == env.robot:
                continue
            dist = dijkstra(valid, goal)

            # Best allowed move = lowest move cost + cost to go
            best_action, best_cost = None, np.inf
            for action in range(8):
                if mask[action]:
                    dx, dy = ACTIONS[action]
                    cost = (SQRT2 if dx and dy else 1.0) + dist[env.robot[1] + dy, env.robot[0] + dx]
                    if cost < best_cost:
                        best_action, best_cost = action, cost
            if best_action is None or not np.isfinite(best_cost):
                continue
            if is_mean:
                self.mean_fallback_steps += 1
            dx, dy = ACTIONS[best_action]
            next_cell = (env.robot[0] + dx, env.robot[1] + dy)
            self.old_path = descend(valid, dist, next_cell) or []
            self.old_path = self.old_path[1:]
            self.plan = [env.robot, next_cell] + self.old_path
            return best_action

        # Neither goal can be used: follow the old path while its moves are still allowed, or wait
        self.old_path_steps += 1
        self.plan = [env.robot] + self.old_path if self.old_path else None
        while self.old_path:
            next_cell = self.old_path.pop(0)
            move = (next_cell[0] - env.robot[0], next_cell[1] - env.robot[1])
            if move in ACTIONS[:8] and mask[ACTIONS.index(move)]:
                return ACTIONS.index(move)
            self.old_path = []
        return STAY
