"""Four-orientation coarse-grid replay for the C2FPlace population search."""

import os
import random

import numpy as np
from numba import njit

from c2fplace_ea import (
    C2FPlaceEA, ValidationResult, _add_macro_to_net_bounds, _overlap_area,
)


@njit(cache=True)
def joint_minima(occupied, footprints, bounds, net_ids, offsets, weights, step):
    """Minimize over legal positions and angles, with one entry per tied position."""
    grid = occupied.shape[0]
    integral = np.zeros((grid + 1, grid + 1), dtype=np.int32)
    for x in range(grid):
        row_sum = 0
        for y in range(grid):
            row_sum += occupied[x, y]
            integral[x + 1, y + 1] = integral[x, y + 1] + row_sum

    sites = np.empty(grid * grid, dtype=np.int64)
    site_cost = np.full(grid * grid, np.inf)
    site_angle = np.empty(grid * grid, dtype=np.int8)
    cost_x = np.zeros(grid)
    cost_y = np.zeros(grid)
    best, count = np.inf, 0
    for angle, (w, h) in enumerate(footprints):
        nx, ny = grid - w + 1, grid - h + 1
        if nx <= 0 or ny <= 0:
            continue
        cost_x[:nx] = 0
        cost_y[:ny] = 0
        for k, net in enumerate(net_ids):
            lo_x, hi_x, lo_y, hi_y = bounds[net]
            if lo_x == np.inf:
                continue
            ox, oy = offsets[angle, k]
            weight = weights[net]
            for x in range(nx):
                px = x * step[0] + ox
                cost_x[x] += weight * max(lo_x - px, px - hi_x, 0.0)
            for y in range(ny):
                py = y * step[1] + oy
                cost_y[y] += weight * max(lo_y - py, py - hi_y, 0.0)
        min_y = cost_y[:ny].min()
        if cost_x[:nx].min() + min_y > best:
            continue
        for x in range(nx):
            if cost_x[x] + min_y > best:
                continue
            for y in range(ny):
                cost = cost_x[x] + cost_y[y]
                if cost > best:
                    continue
                area = (
                    integral[x + w, y + h] - integral[x, y + h]
                    - integral[x + w, y] + integral[x, y]
                )
                if area:
                    continue
                if cost < best:
                    best, count = cost, 0
                flat = x * grid + y
                if site_cost[flat] != best:
                    site_cost[flat] = best
                    site_angle[flat] = angle
                    sites[count] = flat
                    count += 1
    return np.sort(sites[:count]), site_angle


class FourOrientationC2FPlace(C2FPlaceEA):
    """Keep each macro's selected angle in the population and during partial replay."""

    def __init__(self, placedb, **kwargs):
        super().__init__(placedb, **kwargs)
        if not self.coarse_only or not self.hpwl_only or self.stage3_iters or self.ripup_strategy != "random":
            raise ValueError("Four orientations require coarse-only HPWL search, random rip-up, and zero Stage 3 passes")
        self.rotation_sizes = np.stack(
            [self.macro_dimensions, self.macro_dimensions[:, ::-1]] * 2)
        cell = np.array([self.global_cell_width, self.global_cell_height])
        self.physical_step = cell * self.fine_grids_per_coarse_cell
        fine_spans = np.ceil(self.rotation_sizes / cell)
        self.rotation_spans = np.ceil(fine_spans / self.fine_grids_per_coarse_cell).astype(np.int64)
        self.rotation_offsets = []
        for idx, (width, height) in enumerate(self.macro_dimensions):
            x, y = self.pin_offsets[idx].T
            self.rotation_offsets.append(np.stack([
                np.column_stack((x, y)),
                np.column_stack((height - y, x)),
                np.column_stack((width - x, height - y)),
                np.column_stack((y, width - x)),
            ]))

    def _genotype_to_phenotype(self, genotype):
        step = self.fine_grids_per_coarse_cell
        return [(genotype[i][0] * step, genotype[i][1] * step, genotype[i][2])
                for i in range(self.num_nodes)]

    def _record_macro(self, occupied, bounds, idx, placement):
        x, y, angle = placement
        w, h = self.rotation_spans[angle, idx]
        occupied[x:x + w, y:y + h] = True
        _add_macro_to_net_bounds(
            bounds, self.pin_nets[idx], self.rotation_offsets[idx][angle],
            x * self.physical_step[0], y * self.physical_step[1],
        )

    def _replay(self, solution, order, fixed):
        occupied = np.zeros((self.coarse_grid_size, self.coarse_grid_size), dtype=bool)
        bounds = self._new_net_bounds()
        for idx in fixed:
            self._record_macro(occupied, bounds, idx, solution[idx])
        for idx in order:
            sites, angles = joint_minima(
                occupied, self.rotation_spans[:, idx], bounds, self.pin_nets[idx],
                self.rotation_offsets[idx], self.net_weights, self.physical_step,
            )
            if not len(sites):
                return None, None
            flat = int(sites[random.randrange(len(sites))])
            x, y = divmod(flat, self.coarse_grid_size)
            solution[idx] = (x, y, int(angles[flat]))
            self._record_macro(occupied, bounds, idx, solution[idx])
        return solution, self._genotype_to_phenotype(solution)

    def _random_solution(self):
        for _ in range(50 if self.random_init_order else 1):
            order = list(range(self.num_nodes))
            if self.random_init_order:
                random.shuffle(order)
            solution, phenotype = self._replay({}, order, ())
            if solution is not None:
                return solution, phenotype
        return {}, []

    def _ripup_and_replace(self, solution, ripup_indices, preserve_order=False):
        removed = set(ripup_indices)
        fixed = (idx for idx in range(self.num_nodes) if idx not in removed)
        return self._replay(solution, self._replacement_indices(ripup_indices, preserve_order), fixed)

    def _rectangles(self, phenotype):
        values = np.asarray(phenotype, dtype=np.int64)
        pos = values[:, :2] * (self.global_cell_width, self.global_cell_height)
        dims = self.rotation_sizes[values[:, 2], np.arange(len(values))]
        return np.column_stack((pos, dims))

    def _evaluate_from_phenotype(self, phenotype):
        rectangles = self._rectangles(phenotype)
        bounds = self._new_net_bounds()
        for idx, (_, _, angle) in enumerate(phenotype):
            _add_macro_to_net_bounds(bounds, self.pin_nets[idx], self.rotation_offsets[idx][angle],
                                     rectangles[idx, 0], rectangles[idx, 1])
        hpwl = sum(((xh - xl) + (yh - yl)) * weight
                   for (xl, xh, yl, yh), weight in zip(bounds, self.net_weights) if xl != np.inf)
        overlap = _overlap_area(rectangles)
        return -(hpwl + self.lambda_overlap * overlap), hpwl, overlap, 0.0

    def validate_individual(self, individual, overlap_tolerance=0.0, *, evaluated_overlap=None):
        pos = individual.phenotype
        if (pos is None or len(pos) != self.num_nodes
                or any(p is None or len(p) != 3 or p[2] not in range(4) for p in pos)):
            return ValidationResult(False, ["Incomplete position or invalid orientation"], None)
        rects = self._rectangles(pos)
        end = rects[:, :2] + rects[:, 2:]
        extent = self.physical_step * self.coarse_grid_size
        errors = []
        if (rects[:, :2] < 0).any() or (end > extent).any():
            errors.append("Macro outside coarse search canvas")
        overlap = _overlap_area(rects) if evaluated_overlap is None else evaluated_overlap
        if overlap > overlap_tolerance:
            errors.append(f"Placement overlap {overlap:g} exceeds tolerance {overlap_tolerance:g}")
        return ValidationResult(not errors, errors, overlap)

    def _save_best_individual(self, individual, output_path, benchmark_name, include_hpwl=True):
        stem, ext = os.path.splitext(output_path)
        path = f"{stem}_{int(individual.hpwl)}{ext}" if include_hpwl else output_path
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w") as stream:
            stream.write(f"UCLA pl 1.0\n\n# {benchmark_name}, macro HPWL {individual.hpwl:g}\n\n")
            for name, (gx, gy, angle) in zip(self.node_id_to_name, individual.phenotype):
                orientation = ("N", "W", "S", "E")[angle]
                x = gx * self.global_cell_width
                y = gy * self.global_cell_height
                stream.write(f"{name}\t{x:g}\t{y:g}\t: {orientation}\n")
        return path
