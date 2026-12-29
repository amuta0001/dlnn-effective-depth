"""SGD training for 02_sgd.ipynb."""

from concurrent.futures import ThreadPoolExecutor
from math import isqrt, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from numba import njit, prange, set_num_threads

SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024)
SEED = 4344567
RUNS = 512
TOL = 1e-14
LR_SCALE = 0.5
EPOCHS = (1, 10)
ONE_PASS_GRID = np.unique(np.rint(2 ** np.linspace(1, 16, 91)).astype(int))
DEPTHS = tuple(ONE_PASS_GRID[ONE_PASS_GRID <= 64].tolist())


def width(L, rule):
    m = int(L) - 1
    return [2, 3 + isqrt(isqrt(m - 1)), 2 + m, 2 + m * m][rule]


def learning_rate(L, h):
    return LR_SCALE / (2 + (L - 1) * h)


class LinearNetwork:
    """One independent network per batch entry. All computations use float64."""

    def __init__(self, L, h, batch, device, seed):
        rng = torch.Generator(device=device).manual_seed(seed)

        def weights(*shape):
            w = torch.randn(*shape, device=device, dtype=torch.float64, generator=rng)
            return w.div_(sqrt(shape[-1]))

        self.rate = learning_rate(L, h)
        self.first = weights(batch, h, 2)
        self.middle = weights(L - 2, batch, h, h)
        self.last = weights(batch, 1, h)
        self.layers = list(self.middle.unbind())
        self.y = self.first.new_empty(L - 1, batch, h, 1)
        self.delta = torch.empty_like(self.y)
        self.activations = list(self.y.unbind())
        self.errors = list(self.delta.unbind())

    def residual(self, x):
        y = self.activations
        torch.bmm(self.first, x, out=y[0])
        for i, w in enumerate(self.layers):
            torch.bmm(w, y[i], out=y[i + 1])
        return torch.bmm(self.last, y[-1]) - 1

    def step(self, x):
        residual = self.residual(x)
        d = self.errors
        torch.bmm(self.last.mT, residual, out=d[-1])
        for i in reversed(range(len(self.layers))):
            torch.bmm(self.layers[i].mT, d[i + 1], out=d[i])

        # Update all weights only after backpropagation through the old weights.
        self.first.addcmul_(d[0], x.mT, value=-self.rate)
        self.middle.addcmul_(self.delta[1:], self.y[:-1].mT, value=-self.rate)
        self.last.addcmul_(residual, self.y[-1].mT, value=-self.rate)
        return residual.flatten()


def select_networks(model, ids):
    """Select paths or replicate a trial's initial weights across sample sizes."""
    take = torch.as_tensor(ids, device=model.first.device, dtype=torch.long)
    model.first = model.first.index_select(0, take)
    model.middle = model.middle.index_select(1, take)
    model.last = model.last.index_select(0, take)
    model.layers = list(model.middle.unbind())
    shape = (len(model.layers) + 1, len(ids), model.first.shape[1], 1)
    model.y = model.first.new_empty(shape)
    model.delta = torch.empty_like(model.y)
    model.activations = list(model.y.unbind())
    model.errors = list(model.delta.unbind())


def small_initial(L, h, device):
    model = LinearNetwork(L, h, RUNS, device, SEED + L * 198987 + h * 15354321)
    initial = np.zeros((RUNS, L, h, h))
    initial[:, 0, :, :2] = model.first.cpu().numpy()
    initial[:, 1:-1] = model.middle.transpose(0, 1).cpu().numpy()
    initial[:, -1, :1] = model.last.cpu().numpy()
    return initial


def epoch_stream(n, epochs=EPOCHS):
    """Data for one sample size, with rows indexed by replicate."""
    rng = np.random.default_rng([SEED, 1])
    first = rng.integers(0, 2, (n, RUNS), dtype=np.int8).T * 2 - 1
    stream = np.empty((RUNS, epochs[-1], n), dtype=np.int8)
    stream[:, 0] = first
    shuffle = np.random.default_rng([SEED, 3, n])
    for epoch in range(1, epochs[-1]):
        shuffle.permuted(first, axis=1, out=stream[:, epoch])
    return stream.reshape(RUNS, -1)


# Forward and backward passes for small and implicit linear networks.

@njit
def project_out(vector, basis, count, dim):
    for _ in range(2):
        for i in range(count):
            dot = 0.0
            for j in range(dim):
                dot += vector[j] * basis[i, j]
            for j in range(dim):
                vector[j] -= dot * basis[i, j]


@njit
def reveal(matrix, x, src, dst, direction, state, std, rng, match_one_pass=False):
    """Reveal a conditional Gaussian product, transposing for a backward query."""
    widths, dims, basis, used, q, g = state
    n, m = dims[src], dims[dst]
    known = used[direction, src]
    dual = used[1 - direction, dst]
    if known == widths[src] or dual == widths[dst]:
        return True

    for i in range(n):
        q[i] = x[i]
    project_out(q, basis[direction, src], known, n)
    norm = np.sqrt(q[:n] @ q[:n])
    if norm <= 1e-10 * np.sqrt(x[:n] @ x[:n]):
        return True
    # Returning normally lets Numba release all arrays before a larger retry.
    if known >= basis.shape[2] or (m < widths[dst] and m >= len(g)):
        return False
    for i in range(n):
        q[i] /= norm
        basis[direction, src, known, i] = q[i]
    used[direction, src] += 1

    for i in range(m):
        g[i] = rng.normal(0., std)
    project_out(g, basis[1 - direction, dst], dual, m)
    if m < widths[dst]:
        if match_one_pass:
            # The NumPy one-pass model replaces the last normal draw by a chi norm.
            rng.normal(0., std)
        g[m] = std * np.sqrt(rng.chisquare(widths[dst] - m))
        m += 1
        dims[dst] = m
    for i in range(m):
        for j in range(n):
            if direction == 0:
                matrix[i, j] += g[i] * q[j]
            else:
                matrix[j, i] += g[i] * q[j]
    return True


@njit
def forward(weights, y, sign, dims, state, rng, match_one_pass=False):
    y[0, 0], y[0, 1] = 1., sign
    for layer in range(len(weights)):
        matrix = weights[layer]
        if state is not None:
            std = 1. / np.sqrt(state[0][layer])
            if not reveal(matrix, y[layer], layer, layer + 1, 0, state, std, rng, match_one_pass):
                return None
        for i in range(dims[layer + 1]):
            value = 0.
            for j in range(dims[layer]):
                value += matrix[i, j] * y[layer, j]
            y[layer + 1, i] = value
    return y[-1, 0] - 1.


@njit
def backward(weights, y, delta, dims, state, rng, match_one_pass=False):
    for layer in range(len(weights) - 1, -1, -1):
        matrix = weights[layer]
        if state is not None and layer > 0:
            std = 1. / np.sqrt(state[0][layer])
            if not reveal(matrix, delta[layer + 1], layer + 1, layer, 1, state, std, rng, match_one_pass):
                return False
        n = dims[layer]
        for j in range(n):
            delta[layer, j] = 0.
        for i in range(dims[layer + 1]):
            error = delta[layer + 1, i]
            for j in range(n):
                delta[layer, j] += matrix[i, j] * error
                matrix[i, j] -= error * y[layer, j]
    return True


def basis_capacities(L, h):
    """Limit each worker's two bases and weights to 128 MiB per trial."""
    capacity = min(64, h)
    while (3 * L + 2) * capacity**2 * 8 <= 128 * 1024**2:
        yield capacity
        if capacity >= h:
            break
        capacity = min(h, 2 * capacity)
    raise MemoryError(f"Gaussian basis exceeded its allocation budget for L={L}, h={h}")


# Training and convergence checks.

@njit
def simulate_epochs(weights, dims, signs, rate, state, rng, epochs=EPOCHS):
    """Follow one trajectory. Only residuals on represented signs can stop training."""
    n = len(signs) // epochs[-1]
    plus = np.max(signs[:n]) == 1
    minus = np.min(signs[:n]) == -1
    y = np.zeros((len(dims), weights.shape[-1]))
    delta = np.zeros_like(y)
    result = np.full(2 + len(epochs), np.inf)  # updates, status, risk at each checkpoint
    checkpoint = 0
    for step in range(1, len(signs) + 1):
        error = forward(weights, y, signs[step-1], dims, state, rng, True)
        if error is None:
            return None
        if not np.isfinite(error) or abs(error) > 1e50:
            result[0], result[1] = step, 2
            return result
        delta[-1, 0] = rate * error
        if not backward(weights, y, delta, dims, state, rng, True):
            return None

        record = step == n * epochs[checkpoint]
        # Query both signs in the same order as the earlier implicit experiment.
        query = state is not None and step < n and step in ONE_PASS_GRID
        if record or query or (step > n and step % 16 == 0):
            a = forward(weights, y, 1, dims, state, rng, True)
            if a is None:
                return None
            b = forward(weights, y, -1, dims, state, rng, True)
            if b is None:
                return None
            a, b = a ** 2, b ** 2
            risk = (a + b) / 4
            if not np.isfinite(risk) or risk > 1e100:
                result[0], result[1] = step, 2
                return result
            if (not plus or a < TOL) and (not minus or b < TOL):
                result[0], result[1] = step, 1
                result[2 + checkpoint:] = risk
                return result
            if record:
                result[2 + checkpoint] = risk
                checkpoint += 1
    result[0], result[1] = len(signs), 0
    return result


@njit(parallel=True)
def small_epochs(initial, stream, rate, epochs=EPOCHS):
    L, h = initial.shape[1:3]
    dims = np.full(L + 1, h)
    dims[0], dims[-1] = 2, 1
    out = np.empty((len(stream), 2 + len(epochs)))
    for j in prange(len(stream)):
        out[j] = simulate_epochs(initial[j].copy(), dims, stream[j], rate, None, None, epochs)
    return out


@njit(nogil=True)
def implicit_epochs(L, h, signs, rate, capacity, rng, epochs=EPOCHS):
    widths = np.full(L + 1, h)
    widths[0], widths[-1] = 2, 1
    dims = np.zeros(L + 1, dtype=np.int64)
    dims[0], dims[-1] = 2, 1
    weights = np.zeros((L, capacity, capacity))
    basis = np.zeros((2, L + 1, capacity, capacity))
    used = np.zeros((2, L + 1), dtype=np.int64)
    state = widths, dims, basis, used, np.empty(capacity), np.empty(capacity)
    return simulate_epochs(weights, dims, signs, rate, state, rng, epochs)


def wide_epochs(L, h, stream, pool, epochs=EPOCHS, previous=None):
    def run(j):
        # A completed first pass on a shorter prefix is identical on a longer
        # one when both signs were present and that prefix is a query point.
        if previous is not None:
            n0, values = previous
            if (n0 < stream.shape[1] // epochs[-1] and n0 in ONE_PASS_GRID
                    and values[j, 1] != 0 and values[j, 0] <= n0
                    and np.any(stream[j, :n0] != stream[j, 0])):
                return values[j]
        for capacity in basis_capacities(L, h):
            rng = np.random.default_rng(SEED + L * 198987 + h * 15354321 + j)
            result = implicit_epochs(L, h, stream[j], learning_rate(L, h), capacity, rng, epochs)
            if result is not None:
                return result
    return np.asarray(list(pool.map(run, range(RUNS))))


def table(rule, L, n, values, epochs=EPOCHS):
    return pd.DataFrame(dict(
        rule=rule, L=L, h=width(L, rule), n=n, rep=np.arange(RUNS),
        updates=values[:, 0].astype(int), status=values[:, 1].astype(int),
        **{f"risk_{e}": values[:, i+2] for i, e in enumerate(epochs)},
        seed=SEED, lr_scale=LR_SCALE,
    ))


def check_worker_memory():
    """Stop this Linux worker well before a growing heap could fill the VM."""
    status = Path("/proc/self/status")
    if not status.exists():
        return ""
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            mib = int(line.split()[1]) / 1024
            if mib > 4096:
                raise MemoryError(f"SGD worker RSS reached {mib:.0f} MiB (limit 4096 MiB)")
            return f"  RSS {mib:.0f} MiB"
    return ""


def cpu_trials(depths, sizes, device, workers, epochs=EPOCHS):
    set_num_threads(workers)
    initial = {(r, L): small_initial(L, width(L, r), device)
               for L in depths for r in [0, 1]}
    start = perf_counter()
    frames = []
    previous = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n in sizes:
            stream = epoch_stream(n, epochs)
            for (r, L), weights in initial.items():
                out = small_epochs(weights, stream, learning_rate(L, width(L, r)), epochs)
                frames.append(table(r, L, n, out, epochs))
            for L in depths:
                if L >= 16:
                    out = wide_epochs(L, width(L, 3), stream, pool, epochs, previous.get(L))
                    check_worker_memory()
                    previous[L] = n, out
                    frames.append(table(3, L, n, out, epochs))
            print(f"CPU  n={n:4d}  {perf_counter()-start:.1f} s{check_worker_memory()}", flush=True)
    return pd.concat(frames, ignore_index=True)


def dense_epochs(L, h, stream, device, epochs=EPOCHS, previous=None):
    """Batched SGD, removing finished paths at each convergence check."""
    n = stream.shape[1] // epochs[-1]
    plus = stream[:, :n].max(axis=1) == 1
    minus = stream[:, :n].min(axis=1) == -1
    ids = np.arange(RUNS)
    out = np.full((RUNS, 2 + len(epochs)), np.inf)
    # The first n0 signs are shared. Only a stop at a regular 16-step
    # check with the same support is also a stop on the longer prefix.
    if previous is not None:
        n0, values = previous
        if n0 < n:
            both = (stream[:, :n0] != stream[:, :1]).any(axis=1)
            reuse = both & (values[:, 0] <= n0) & (values[:, 0] % 16 == 0) & (values[:, 1] != 0)
            out[reuse] = values[reuse]
            ids = ids[~reuse]
            if not len(ids):
                return out
    model = LinearNetwork(L, h, RUNS, device, SEED + L * 198987 + h * 15354321)
    if len(ids) < RUNS:
        select_networks(model, ids)
    signs = torch.as_tensor(stream[ids].T.copy(), device=device)
    x = model.first.new_ones(len(ids), 2, 1)
    failed = torch.zeros(len(ids), device=device, dtype=torch.bool)
    start = checkpoint = 0
    targets = np.array(epochs) * n
    for end in np.union1d(np.arange(16, targets[-1], 16), targets):
        for i in range(start, end):
            x[:, 1, 0].copy_(signs[i])
            e = model.step(x)
            failed.logical_or_(~(e.abs() <= 1e50))
        x[:, 1] = 1
        a = model.residual(x).flatten().square()
        x[:, 1] = -1
        b = model.residual(x).flatten().square()
        a, b, bad = torch.stack([a, b, failed]).cpu().numpy()
        risk = (a + b) / 4
        bad = (bad != 0) | ~np.isfinite(risk) | (risk > 1e100)
        done = (~plus[ids] | (a < TOL)) & (~minus[ids] | (b < TOL))
        stop = bad | done | (end == targets[-1])
        risk[bad] = np.inf
        if end == targets[checkpoint]:
            out[ids, 2 + checkpoint] = risk
            checkpoint += 1
        if stop.any():
            finished = ids[stop]
            out[finished, 0] = end
            out[finished, 1] = np.where(bad, 2, done)[stop]
            out[finished, 2 + checkpoint:] = risk[stop, None]
            if stop.all():
                break
            keep = np.flatnonzero(~stop)
            ids = ids[keep]
            select_networks(model, keep)
            take = torch.as_tensor(keep, device=device)
            signs = signs.index_select(1, take)
            x = x.index_select(0, take)
            failed = failed.index_select(0, take)
        start = end
    return out


def dense_trials(depths, sizes, device, epochs=EPOCHS):
    torch.set_num_threads(1)
    start = perf_counter()
    frames = []
    previous = {}
    with torch.no_grad():
        for n in sizes:
            stream = epoch_stream(n, epochs)
            for L in depths:
                for r in ([2, 3] if L < 16 else [2]):
                    out = dense_epochs(L, width(L, r), stream, device, epochs, previous.get((r, L)))
                    check_worker_memory()
                    previous[r, L] = n, out
                    frames.append(table(r, L, n, out, epochs))
            print(f"{device}  n={n:4d}  {perf_counter()-start:.1f} s{check_worker_memory()}", flush=True)
    return pd.concat(frames, ignore_index=True)


def run_trials(depths=DEPTHS, sizes=SIZES, workers=10, epochs=EPOCHS):
    """Use both GPUs if available, with CPU fallback for PyTorch."""
    from joblib import Parallel, delayed, parallel_config
    from numba import config
    workers = min(workers, config.NUMBA_NUM_THREADS)
    devices = [f"cuda:{i}" for i in range(min(2, torch.cuda.device_count()))] or ["cpu"]
    if epochs[0] != 1 or tuple(sorted(set(epochs))) != epochs:
        raise ValueError("Use increasing epoch checkpoints starting at 1")
    # Spread the expensive layers across the available devices.
    groups = [sorted(depths, reverse=True)[i::len(devices)] for i in range(len(devices))]
    jobs = [delayed(cpu_trials)(depths, sizes, devices[0], workers, epochs)]
    jobs.extend(delayed(dense_trials)(group, sizes, device, epochs)
                for group, device in zip(groups, devices) if group)
    with parallel_config(backend="loky", inner_max_num_threads=workers):
        parts = Parallel(n_jobs=len(jobs))(jobs)
    return pd.concat(parts).sort_values(["rule", "L", "n", "rep"], ignore_index=True)
