"""Paired isotropic problems; target information never enters the training step."""
import numpy as np
from scipy.special import ndtri

D, WIDTH, STEPS = 16, 512, 100000
SIZES = {"train": 16384, "validation": 16384, "test": 65536}
SPLIT_TAGS = {"train": 10, "validation": 11, "test": 12}
RS, KAPPAS, SEEDS = (1, 2, 4), (.5, 1., 2.), (0, 1)
LATE_AGES = tuple(range(98200, STEPS + 1, 200))
REFIT_AGES = (0, 100, 1000, 5000, *range(10000, STEPS + 1, 10000))


def rng(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def inputs(seed, split, count=None):
    return rng(seed, SPLIT_TAGS[split]).standard_normal((SIZES[split] if count is None else count, D))


def teacher(seed):
    q, triangular = np.linalg.qr(rng(seed, 20).standard_normal((D, 4)))
    return q * np.sign(np.diag(triangular))[None, :]


def normalization(kappa):
    frequencies = kappa * np.array([1., 2., 4.])
    a, b = frequencies[:, None], frequencies[None, :]
    return np.sqrt(.5 * np.sum(np.exp(-.5 * (a-b)**2) - np.exp(-.5 * (a+b)**2)))


def profile(z, kappa):
    return np.sin(np.asarray(z)[..., None] * (kappa * np.array([1., 2., 4.]))).sum(axis=-1) / normalization(kappa)


def target(x, seed, r, kappa):
    return profile(x @ teacher(seed)[:, :r], kappa).sum(axis=1) / np.sqrt(r)


def initial_params(seed, r, direction, width=WIDTH):
    if direction not in ("learned", "oracle") or width % r:
        raise ValueError("Directions must be learned/oracle with balanced oracle allocation")
    u = rng(seed, 33).standard_normal((width, D))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if direction == "oracle":
        u = teacher(seed)[:, np.arange(width) % r].T.copy()
    return dict(c=rng(seed, 30).standard_normal(width) / np.sqrt(width),
                gamma=.1 * rng(seed, 31).standard_normal(width),
                centers=ndtri((rng(seed, 32).permutation(width) + .5) / width),
                u=u, b=np.array(0.))


def setup(seed, r, kappa, direction, width=WIDTH, counts=None):
    counts = {} if counts is None else counts
    x = inputs(seed, "train", counts.get("train"))
    xv = inputs(seed, "validation", counts.get("validation"))
    return initial_params(seed, r, direction, width), x, target(x, seed, r, kappa), xv, target(xv, seed, r, kappa)


def target_basis(x, seed, r, kappa):
    """Analysis-only columns: constant, then sine/cosine for each ridge/frequency."""
    z = x @ teacher(seed)[:, :r]
    phases = z[:, :, None] * (kappa * np.array([1., 2., 4.]))
    return np.column_stack((np.ones(len(x)), np.sin(phases).reshape(len(x), -1),
                            np.cos(phases).reshape(len(x), -1)))
