"""Bias-free normalized ReLU networks for 03_relu_sgd.ipynb."""
from itertools import product
from math import sqrt
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from numba import config, njit, prange, set_num_threads

from sgd_training import (
    LR_SCALE, RUNS, SEED, SIZES, LinearNetwork,
    check_worker_memory, epoch_stream, learning_rate, small_initial, width,
)

from relu_trials import ANGLES, DEPTHS as EXPERIMENT_DEPTHS, checkpoint_path, write_csv

RELU_GAIN = sqrt(2.0)


def directions(count=ANGLES):
    """Unit circle quadrature. The Gaussian radial second moment is two."""
    theta = 2 * np.pi * np.arange(count) / count
    return np.stack([np.cos(theta), np.sin(theta)])


def normalized_relu(x):
    return x.relu_().mul_(RELU_GAIN)


class ReLUNetwork(LinearNetwork):
    """Use the same Gaussian weights as LinearNetwork and a linear output."""

    def step(self, x):
        y, d = self.activations, self.errors
        normalized_relu(torch.bmm(self.first, x, out=y[0]))
        for i, w in enumerate(self.layers):
            normalized_relu(torch.bmm(w, y[i], out=y[i + 1]))
        residual = torch.bmm(self.last, y[-1]) - x[:, :1]

        torch.bmm(self.last.mT, residual, out=d[-1])
        d[-1].masked_fill_(y[-1] <= 0, 0).mul_(RELU_GAIN)
        for i in reversed(range(len(self.layers))):
            torch.bmm(self.layers[i].mT, d[i + 1], out=d[i])
            d[i].masked_fill_(y[i] <= 0, 0).mul_(RELU_GAIN)

        self.first.addcmul_(d[0], x.mT, value=-self.rate)
        self.middle.addcmul_(self.delta[1:], self.y[:-1].mT, value=-self.rate)
        self.last.addcmul_(residual, self.y[-1].mT, value=-self.rate)
        return residual.flatten()

    def residual(self, x):
        y = normalized_relu(torch.bmm(self.first, x))
        for w in self.layers:
            y = normalized_relu(torch.bmm(w, y))
        return torch.bmm(self.last, y) - x[:, :1]

    def risk(self, count=ANGLES):
        grid = self.first.new_tensor(directions(count))
        total = self.first.new_zeros(len(self.first))
        for chunk in grid.split(128, dim=1):
            error = self.residual(chunk.expand(len(self.first), -1, -1))
            total += error.square().sum((1, 2))
        return total / count


def model_seed(L, h):
    return SEED + L * 198987 + h * 15354321


@torch.no_grad()
def train_batch(model, stream):
    """Each batch entry follows one independent single-example SGD path."""
    inputs = torch.as_tensor(stream.transpose(1, 0, 2).copy(), device=model.first.device)
    updates = torch.full((len(stream),), len(inputs), device=inputs.device, dtype=torch.long)
    for step, x in enumerate(inputs.unbind(), 1):
        residual = model.step(x.unsqueeze(-1))
        updates.masked_fill_((updates > step) & ~(residual.abs() <= 1e50), step)
    risk = model.risk()
    failed = (updates < len(inputs)) | ~(residual.abs() <= 1e50) | ~(risk <= 1e100)
    risk[failed] = torch.inf
    return updates.cpu().numpy(), risk.cpu().numpy()


def trials_table(rule, L, n, updates, risk):
    return pd.DataFrame(dict(
        rule=rule, L=L, h=width(L, rule), n=n, rep=np.arange(RUNS),
        updates=updates, status=np.where(np.isfinite(risk), 0, 2), risk_10=risk,
        seed=SEED, lr_scale=LR_SCALE, input_distribution="standard_normal",
        activation="normalized_relu", angles=ANGLES, hidden_init="fan_in",
    ))


def use_dense_batch(rule, L):
    return (rule == 3 and L >= 9) or (rule == 2 and L >= 25)


def batch_size(L, h, device):
    """Bound the memory for weights, backpropagation and angular evaluation."""
    elements = (L - 2) * h**2 + 3 * h + 2 * (L - 1) * h + 3 * 128 * h
    budget = 1024**3 if device == "cpu" else 8 * 1024**3
    count = min(RUNS, budget // (8 * elements))
    if count < 1:
        raise MemoryError(f"A single model at L={L}, h={h} exceeds the {device} budget.")
    return count


def record(frames, checkpoint_dir, rule, L, n, updates, risk):
    frame = trials_table(rule, L, n, updates, risk)
    if checkpoint_dir is not None:
        write_csv(frame, checkpoint_path(checkpoint_dir, rule, L, n))
    frames.append(frame)


def dense_trials(cells, device, checkpoint_dir):
    """Split large models into reproducible batches of independent trials."""
    torch.set_num_threads(1)
    start = perf_counter()
    frames = []
    for rule, L, n in sorted(cells):
        h = width(L, rule)
        batch = batch_size(L, h, device)
        stream = epoch_stream(n)
        updates, risk = np.empty(RUNS, dtype=int), np.empty(RUNS)
        for first in range(0, RUNS, batch):
            take = slice(first, min(first + batch, RUNS))
            model = ReLUNetwork(L, h, take.stop - first, device, model_seed(L, h) + first)
            updates[take], risk[take] = train_batch(model, stream[take])
            del model
        record(frames, checkpoint_dir, rule, L, n, updates, risk)
        print(f"{device} L={L} n={n} {perf_counter()-start:.1f} s{check_worker_memory()}", flush=True)
    return pd.concat(frames, ignore_index=True)


@njit
def predict(weights, x, activations):
    """Save hidden activations for backpropagation. The output layer is linear."""
    activations[0, :2] = x
    h = weights.shape[1]
    for layer in range(len(weights) - 1):
        size = 2 if layer == 0 else h
        active = False
        for i in range(h):
            value = 0.
            for j in range(size):
                value += weights[layer, i, j] * activations[layer, j]
            activations[layer + 1, i] = RELU_GAIN * max(value, 0.)
            active |= value > 0.
        if not active:
            # With no biases and ReLU'(0) = 0, every gradient is zero here.
            return 0., False
    output = 0.
    for j in range(h):
        output += weights[-1, 0, j] * activations[-1, j]
    return output, True


@njit
def update(weights, activations, delta, scaled_error):
    h = weights.shape[1]
    delta[-1, 0] = scaled_error
    for layer in range(len(weights) - 1, -1, -1):
        size = 2 if layer == 0 else h
        outputs = 1 if layer == len(weights) - 1 else h
        delta[layer, :size] = 0.
        for i in range(outputs):
            error = delta[layer + 1, i]
            if error == 0.:
                continue
            for j in range(size):
                # Propagate through the original weight before updating it.
                delta[layer, j] += weights[layer, i, j] * error
                weights[layer, i, j] -= error * activations[layer, j]
        if layer > 0:
            for j in range(size):
                delta[layer, j] = RELU_GAIN * delta[layer, j] if activations[layer, j] > 0. else 0.


@njit(parallel=True)
def train_small(initial, stream, rate, grid):
    batch, L, h, _ = initial.shape
    updates = np.full(batch, stream.shape[1])
    risks = np.full(batch, np.inf)
    for rep in prange(batch):
        weights = initial[rep].copy()
        y = np.empty((L, h))
        delta = np.empty((L + 1, h))
        failed = False
        for k in range(stream.shape[1]):
            x = stream[rep, k]
            output, active = predict(weights, x, y)
            error = output - x[0]
            if not np.isfinite(error) or abs(error) > 1e50:
                updates[rep] = k + 1
                failed = True
                break
            if active:
                update(weights, y, delta, rate * error)
        if not failed:
            total = 0.
            for x in grid:
                output, _ = predict(weights, x, y)
                total += (output - x[0])**2
            risk = total / len(grid)
            if risk <= 1e100:
                risks[rep] = risk
    return updates, risks


def cpu_trials(cells, device, workers, checkpoint_dir):
    """Reuse the initial weights and each training stream across the requested cells."""
    set_num_threads(min(workers, config.NUMBA_NUM_THREADS))
    grid = directions().T.copy()
    by_size = {}
    for rule, L, n in sorted(cells):
        by_size.setdefault(n, []).append((rule, L))
    architectures = {(rule, L) for rule, L, n in cells}
    initial = {(rule, L): small_initial(L, width(L, rule), device) for rule, L in architectures}
    frames = []
    start = perf_counter()
    for n in sorted(by_size):
        stream = epoch_stream(n)
        for rule, L in by_size[n]:
            rate = learning_rate(L, width(L, rule))
            values = train_small(initial[rule, L], stream, rate, grid)
            record(frames, checkpoint_dir, rule, L, n, *values)
        print(f"CPU n={n} {perf_counter()-start:.1f} s{check_worker_memory()}", flush=True)
    return pd.concat(frames, ignore_index=True)


def run_cells(cells, workers=10, checkpoint_dir=None):
    """Train only the specified (rule, depth, sample size) cells."""
    from joblib import Parallel, delayed, parallel_config

    cells = sorted(set(cells))
    workers = min(workers, config.NUMBA_NUM_THREADS)
    devices = [f"cuda:{i}" for i in range(min(2, torch.cuda.device_count()))] or ["cpu"]
    small, wide = [], []
    for rule, L, n in cells:
        group = wide if use_dense_batch(rule, L) else small
        group.append((rule, L, n))
    jobs = []
    if small:
        jobs.append(delayed(cpu_trials)(small, devices[0], workers, checkpoint_dir))

    # Split even a single new depth between GPUs. The evaluation adds a fixed
    # cost per cell, roughly four training samples at ten epochs.
    def cost(cell):
        rule, L, n = cell
        return (L - 2) * width(L, rule)**2 * (n + 4)

    groups = [[] for _ in devices]
    costs = [0] * len(devices)
    for cell in sorted(wide, key=cost, reverse=True):
        i = costs.index(min(costs))
        groups[i].append(cell)
        costs[i] += cost(cell)
    jobs.extend(delayed(dense_trials)(group, device, checkpoint_dir)
                for group, device in zip(groups, devices) if group)
    with parallel_config(backend="loky", inner_max_num_threads=workers):
        result = Parallel(n_jobs=len(jobs))(jobs)
    return pd.concat(result).sort_values(["rule", "L", "n", "rep"], ignore_index=True)


def run_trials(depths=EXPERIMENT_DEPTHS, sizes=SIZES, workers=10):
    """Train a fresh rectangular grid. Use relu_trials.load_trials to resume."""
    return run_cells(product(range(4), map(int, depths), map(int, sizes)), workers)
