"""The few picture filters this needs, in plain NumPy."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def _pad(a, n, axis):
    p = [(0, 0), (0, 0)]
    p[axis] = (n // 2, n - 1 - n // 2)
    return np.pad(a, p, mode="edge")


def shift(a, n):
    return a[np.clip(np.arange(len(a)) - n, 0, len(a) - 1)]


def uniform_filter1d(a, n, axis):
    c = np.cumsum(np.insert(_pad(a.astype(float), n, axis), 0, 0, axis=axis), axis=axis)
    return (
        np.take(c, range(n, c.shape[axis]), axis) - np.take(c, range(0, c.shape[axis] - n), axis)
    ) / n


def maximum_filter1d(a, n, axis):
    return win(_pad(a, n, axis), n, axis=axis).max(-1)


def close1d(a, n):
    """Fills gaps up to n - 1 along the columns."""
    b = np.pad(a, ((0, 0), (n, n)))
    b = maximum_filter1d(b, 2 * (n // 2) + 1, 1)
    return ~maximum_filter1d(~b, 2 * (n // 2) + 1, 1)[:, n:-n]


def pieces(a):
    """Connected pieces, touching at corners too: runs in each row, joined with those of the row before."""
    runs, parent, last = [], [], []

    def top(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for r in range(len(a)):
        d = np.flatnonzero(np.diff(np.concatenate([[0], a[r].astype(np.int8), [0]])))
        now = []
        for u, v in zip(d[::2], d[1::2]):
            i = len(runs)
            runs.append((r, u, v))
            parent.append(i)
            now.append(i)
            for j in last:
                if runs[j][1] <= v and runs[j][2] >= u:
                    parent[top(i)] = top(j)
        last = now
    groups = {}
    for i, run in enumerate(runs):
        groups.setdefault(top(i), []).append(run)
    for g in groups.values():
        g = np.array(g)
        r0, c0 = g[:, 0].min(), g[:, 1].min()
        k = np.zeros((g[:, 0].max() + 1 - r0, g[:, 2].max() - c0), bool)
        for r, u, v in g:
            k[r - r0, u - c0 : v - c0] = True
        yield slice(r0, r0 + k.shape[0]), slice(c0, c0 + k.shape[1]), k
