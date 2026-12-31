"""Grid and resumable trial storage for 03. Reading saved data needs no PyTorch."""
from itertools import product
from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


# Raise this limit one stage at a time on the same log-spaced grid as 02.
MAX_DEPTH = 16
GRID = np.unique(np.rint(2 ** np.linspace(1, 16, 91)).astype(int))
DEPTHS = GRID[GRID <= MAX_DEPTH].tolist()
SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024)
EPOCHS = 10
RUNS = 512
ANGLES = 512
CELL = ["rule", "L", "n"]
KEY = CELL + ["rep"]


def width(L, rule):
    m = int(L) - 1
    return [2, 3 + isqrt(isqrt(m - 1)), 2 + m, 2 + m * m][rule]


def validate(trials):
    """Return the complete cells. Reject incompatible or partial data before merging."""
    settings = dict(seed=4344567, lr_scale=0.5, input_distribution="standard_normal",
                    activation="normalized_relu", angles=ANGLES, hidden_init="fan_in")
    for field, value in settings.items():
        if field not in trials or not trials[field].eq(value).all():
            raise ValueError(f"Incompatible ReLU trials: expected {field}={value}")
    if (trials.empty or not all(pd.api.types.is_integer_dtype(trials[k]) for k in KEY)
            or trials.duplicated(KEY).any() or not trials.rep.isin(range(RUNS)).all()
            or not trials.n.ge(1).all()):
        raise ValueError("Empty, duplicated or invalid trial keys")
    counts = trials.groupby(CELL).size()
    if not counts.eq(RUNS).all():
        raise ValueError(f"Expected {RUNS} replicates per (rule, L, n)")
    for rule, L, h in trials[["rule", "L", "h"]].drop_duplicates().itertuples(index=False):
        if rule not in range(4) or L < 2 or h != width(L, rule):
            raise ValueError(f"Invalid architecture: rule={rule}, L={L}, h={h}")
    budget = EPOCHS * trials.n
    if not (trials.status.isin([0, 2]).all() and trials.updates.between(1, budget).all()
            and ((trials.status == 2) | (trials.updates == budget)).all()
            and trials.risk_10.ge(0).all()
            and np.array_equal(np.isinf(trials.risk_10), trials.status == 2)):
        raise ValueError("Inconsistent update counts, divergence status or risk")
    return set(counts.index)


def write_csv(trials, path):
    # Keep the previous file intact until the entire replacement has been written.
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        trials.to_csv(tmp, index=False)
        tmp.replace(path)


def checkpoint_path(folder, rule, L, n):
    return folder / f"{rule}_{L}_{n}.csv"


def load_trials(path, depths=DEPTHS, sizes=SIZES, *, recompute=False):
    """Extend the saved grid, resuming completed cells from any interrupted run."""
    path = Path(path)
    requested = set(product(range(4), depths, sizes))
    if not requested:
        raise ValueError("Select at least one depth and sample size")
    frames = []
    saved = set()
    if not recompute and path.is_file():
        previous = pd.read_csv(path, float_precision="round_trip")
        saved = validate(previous)
        frames.append(previous)
        print(f"Reusing {len(saved & requested) * RUNS:,} trials from {path}")

    missing = requested - saved
    if missing:
        pending = path.with_name(f".{path.stem.removesuffix('_trials')}_pending")
        pending.mkdir(parents=True, exist_ok=True)
        files = {cell: checkpoint_path(pending, *cell) for cell in missing}
        ready = {cell for cell, file in files.items() if not recompute and file.is_file()}
        if ready:
            resumed = pd.concat([pd.read_csv(files[cell], float_precision="round_trip")
                                 for cell in sorted(ready)], ignore_index=True)
            if validate(resumed) != ready:
                raise ValueError("Checkpoint keys do not match their filenames")
            frames.append(resumed)
            print(f"Resuming {len(ready) * RUNS:,} completed trials")
        if missing - ready:
            from relu_training import run_cells
            print(f"Training {len(missing - ready) * RUNS:,} new trials")
            frames.append(run_cells(missing - ready, checkpoint_dir=pending))
        trials = pd.concat(frames, ignore_index=True).sort_values(KEY, ignore_index=True)
        if validate(trials) != saved | requested:
            raise ValueError("Completed trials do not match the requested grid")
        write_csv(trials, path)
        for file in files.values():
            file.unlink(missing_ok=True)
    else:
        trials = previous

    # A smaller analysis grid must not truncate the on-disk history.
    if saved - requested:
        trials = trials[trials.L.isin(depths) & trials.n.isin(sizes)].reset_index(drop=True)
    return trials
