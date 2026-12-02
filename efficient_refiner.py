"""HPWL-only terminal refinement inspired by EfficientRefiner.

Uses CPU Numba kernels, a log-sum-exp HPWL surrogate, a squared separation
penalty, and minimum-displacement legalization. Macro orientations are fixed.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import expit, logit

from place_db import read_net_file, read_node_file

ORIENTATIONS = ("N", "W", "S", "E")
GEOMETRY_TOLERANCE = 1e-7


@njit
def objective(xy, sizes, owners, starts, offsets, temperature, overlap_weight):
    gradient = np.zeros_like(xy)
    pins = xy[owners, :] + offsets
    value = 0.0
    for net in range(len(starts) - 1):
        begin, end = starts[net], starts[net + 1]
        for axis in range(2):
            lo = np.min(pins[begin:end, axis])
            hi = np.max(pins[begin:end, axis])
            positive = 0.0
            negative = 0.0
            for k in range(begin, end):
                positive += np.exp((pins[k, axis] - hi) / temperature)
                negative += np.exp((lo - pins[k, axis]) / temperature)
            value += hi - lo + temperature * (np.log(positive) + np.log(negative))
            for k in range(begin, end):
                upper = np.exp((pins[k, axis] - hi) / temperature) / positive
                lower = np.exp((lo - pins[k, axis]) / temperature) / negative
                gradient[owners[k], axis] += upper - lower

    centers = xy + sizes / 2
    for i in range(len(xy)):
        for j in range(i):
            dx = centers[i, 0] - centers[j, 0]
            dy = centers[i, 1] - centers[j, 1]
            px = (sizes[i, 0] + sizes[j, 0]) / 2 - abs(dx)
            py = (sizes[i, 1] + sizes[j, 1]) / 2 - abs(dy)
            if px > 0 and py > 0:
                axis = 0 if px <= py else 1
                depth = min(px, py)
                direction = 1.0 if centers[i, axis] >= centers[j, axis] else -1.0
                value += overlap_weight * depth * depth
                push = 2 * overlap_weight * depth * direction
                gradient[i, axis] -= push
                gradient[j, axis] += push
    return value, gradient


def pin_hpwl(xy, owners, starts, offsets):
    pins = xy[owners] + offsets
    hi = np.maximum.reduceat(pins, starts[:-1], axis=0)
    lo = np.minimum.reduceat(pins, starts[:-1], axis=0)
    return float((hi - lo).sum())


def overlaps(xy, sizes):
    i, j = np.triu_indices(len(xy), 1)
    depth = np.minimum(xy[i] + sizes[i], xy[j] + sizes[j]) - np.maximum(xy[i], xy[j])
    overlaps = depth[(depth > GEOMETRY_TOLERANCE).all(axis=1)]
    return len(overlaps), float(np.prod(overlaps, axis=1).sum())


def legalize_near(target, reference, sizes, canvas):
    """Minimize L1 movement for the separations chosen from the reference."""
    i, j = np.triu_indices(len(target), 1)
    forward_gap = reference[j] - (reference[i] + sizes[i])
    reverse_gap = reference[i] - (reference[j] + sizes[j])
    directions = np.column_stack((forward_gap, reverse_gap)).argmax(axis=1)
    first = np.where(directions < 2, i, j)
    second = np.where(directions < 2, j, i)
    result = np.empty_like(target)
    n = len(target)
    index = np.arange(n)
    for axis in range(2):
        chosen = directions % 2 == axis
        left, right = first[chosen], second[chosen]
        nr = len(left)
        sep = np.arange(nr)
        upper = nr + index
        lower = upper + n
        matrix = coo_matrix((
            np.repeat([1., -1., 1., -1., -1., -1.], [nr, nr, n, n, n, n]),
            (np.concatenate((sep, sep, upper, upper, lower, lower)),
             np.concatenate((left, right, index, n + index, index, n + index)))),
            shape=(nr + 2*n, 2*n)).tocsc()
        bounds = [(0., limit) for limit in canvas[axis] - sizes[:, axis]] + [(0., None)] * n
        rhs = np.concatenate((-sizes[left, axis], target[:, axis], -target[:, axis]))
        fit = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=matrix, b_ub=rhs,
                      bounds=bounds, method="highs")
        if not fit.success:
            if fit.status == 2:
                return None
            raise RuntimeError(f"Minimum-displacement legalization failed: {fit.message}")
        result[:, axis] = np.clip(fit.x[:n], 0, canvas[axis] - sizes[:, axis])
    return result


def refine(xy, sizes, owners, starts, offsets, canvas, *, steps=5000,
           learning_rate=.003, temperature=2., overlap_weight=1e5):
    if steps < 1 or not np.isfinite([learning_rate, temperature, overlap_weight]).all() or min(learning_rate, temperature, overlap_weight) <= 0:
        raise ValueError("Steps, learning rate, temperature and overlap weight must be positive.")
    if ((xy < 0) | (xy + sizes > canvas)).any() or overlaps(xy, sizes)[0]:
        raise ValueError("Refinement requires a legal initial layout inside the specified canvas.")
    scale = float(canvas.max())
    span = (canvas - sizes) / scale
    xy_scaled = xy / scale
    proportions = np.divide(xy_scaled, span, out=np.full_like(xy_scaled, .5), where=span > 0)
    z = logit(np.clip(proportions, 1e-6, 1 - 1e-6))
    first_moment = np.zeros_like(z)
    second_moment = np.zeros_like(z)
    args = sizes/scale, owners, starts, offsets/scale, temperature/scale, overlap_weight
    # Separate compilation time from the optimization loop.
    tick = perf_counter()
    objective(xy_scaled, *args)
    compile_seconds = perf_counter() - tick

    tick = perf_counter()
    for iteration in range(1, steps + 1):
        fraction = expit(z)
        _, gradient = objective(span*fraction, *args)
        gradient *= span * fraction * (1 - fraction)
        first_moment = .9 * first_moment + .1 * gradient
        second_moment = .999 * second_moment + .001 * gradient**2
        mean = first_moment / (1 - .9**iteration)
        rms = np.sqrt(second_moment / (1 - .999**iteration))
        rate = learning_rate * (.1 + .9 * (1 - iteration / steps))
        z -= rate * mean / (rms + 1e-8)
    target = (canvas - sizes) * expit(z)
    refine_seconds = perf_counter() - tick
    pairs, area = overlaps(target, sizes)

    tick = perf_counter()
    result = target
    method = "already_legal"
    if pairs:
        method = "refined_separations"
        result = legalize_near(target, target, sizes, canvas)
        if result is None or overlaps(result, sizes)[0]:
            method = "input_separations"
            result = legalize_near(target, xy, sizes, canvas)
        if result is None or overlaps(result, sizes)[0]:
            raise RuntimeError("Legalization failed the geometric overlap check.")
    before = pin_hpwl(xy, owners, starts, offsets)
    after = pin_hpwl(result, owners, starts, offsets)
    return result, dict(before_hpwl=before, after_hpwl=after,
        pre_legalization_hpwl=pin_hpwl(target, owners, starts, offsets),
        pre_legalization_overlap_pairs=pairs, pre_legalization_overlap_area=area,
        after_overlap_pairs=overlaps(result, sizes)[0], legalizer=method,
        compile_seconds=compile_seconds, refine_seconds=refine_seconds,
        legalization_seconds=perf_counter()-tick)


def read_layout(path):
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as stream:
            return [(r["macro"], float(r["x"]), float(r["y"]), int(r["orientation_degrees"]))
                    for r in csv.DictReader(stream)]
    rows = []
    with path.open() as stream:
        for line in stream:
            cols = line.split()
            if len(cols) >= 5 and cols[3] == ":" and not line.lstrip().startswith("#"):
                name, x, y, _, angle = cols[:5]
                rows.append((name, float(x), float(y), 90 * ORIENTATIONS.index(angle)))
    return rows


def load_problem(benchmark, layout):
    directory = Path(__file__).parent / "benchmark" / benchmark
    with (directory / f"{benchmark}.nodes").open() as stream:
        nodes, _ = read_node_file(stream, benchmark)
    with (directory / f"{benchmark}.nets").open() as stream:
        nets = read_net_file(stream, nodes)
    rows = read_layout(layout)
    names = [r[0] for r in rows]
    angles = np.array([r[3] for r in rows])
    if len(names) != len(set(names)) or set(names) != set(nodes) or not np.isin(angles, [0, 90, 180, 270]).all():
        raise ValueError("The layout must contain each benchmark macro once with a cardinal orientation.")
    xy = np.array([(r[1], r[2]) for r in rows], dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite input coordinate.")
    sizes = np.array([(nodes[n]["x"], nodes[n]["y"]) for n in names], dtype=float)
    turned = angles % 180 != 0
    sizes[turned] = sizes[turned, ::-1]
    indices = {name: i for i, name in enumerate(names)}
    owners, offsets, starts = [], [], [0]
    for net in nets.values():
        for name, pin in net["nodes"].items():
            k = indices[name]
            x, y = pin["x_offset"], pin["y_offset"]
            rotated = ((x, y), (-y, x), (-x, -y), (y, -x))[angles[k]//90]
            owners.append(k)
            offsets.append(sizes[k]/2 + rotated)
        starts.append(len(owners))
    return names, angles, xy, sizes, np.array(owners), np.array(starts), np.array(offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("adaptec1", "adaptec2"), required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--canvas", nargs=2, type=float, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    args = parser.parse_args()

    canvas = np.array(args.canvas)
    if not np.isfinite(canvas).all() or (canvas <= 0).any():
        parser.error("Canvas dimensions must be finite and positive.")
    names, angles, xy, sizes, owners, starts, offsets = load_problem(args.benchmark, args.layout)
    results, stats = refine(xy, sizes, owners, starts, offsets, canvas, steps=args.steps)
    stats.update(benchmark=args.benchmark, iterations=args.steps, macros=len(names), macro_nets=len(starts)-1,
                 canvas=args.canvas, source=str(args.layout.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"layout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["macro", "x", "y", "orientation_degrees"])
        writer.writerows((name, x, y, angle) for name, (x, y), angle in zip(names, results, angles, strict=True))
    report = json.dumps(stats, indent=2) + "\n"
    (args.output/"summary.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()

