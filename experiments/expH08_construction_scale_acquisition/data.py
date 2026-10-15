"""Fixed construction references and paired problems; no target-aware learned start."""
import math

import numpy as np

from experiments.expD06_fixed_center_scales import core, function_sweep_100k as functions
from experiments.expH07_scale_acquisition import data as previous

D, STEPS, BASE, INPUT_SCALE = 16, 100000, .001, 4.
SEEDS, RS, KAPPAS = (0, 1), (1, 2, 4), (.5, 1., 2.)
SIZES = previous.SIZES
SPLIT_TAGS = {"train": 10, "validation": 11, "test": 112}
EARLY = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500)
LATE_AGES = tuple(range(98200, STEPS+1, 200))
SNAPSHOT_AGES = tuple(sorted(set(EARLY + tuple(range(1000, STEPS+1, 1000)) + LATE_AGES)))
REFIT_AGES = (0, 10, 100, 500, 1000, 5000, *range(10000, STEPS+1, 10000))
CORES = {128: 105, 256: 225, 512: 467, 1024: 961}
rng, teacher = previous.rng, previous.teacher


def local_gaps(centers):
    gaps = np.diff(centers)
    return np.r_[gaps[0], .5*(gaps[:-1]+gaps[1:]), gaps[-1]]


def geometry(width, bundles=4, mesh="uniform"):
    """H02 half-Gaussian map with the D06 halo count and allowance extension."""
    if mesh not in ("uniform", "halfgauss") or width % bundles:
        raise ValueError("Invalid mesh or bundle allocation")
    g = core.geometry(CORES[width//bundles])
    centers, h = g.centers.copy(), np.full(g.width, g.h)
    if mesh == "halfgauss":
        grid = np.linspace(-1., 1., 20001)
        density = np.exp(-.5*(.75*(grid-1))**2)
        cdf = np.r_[0., np.cumsum(.5*(density[1:]+density[:-1])*np.diff(grid))]
        interior = np.interp(np.arange(g.n+1)/g.n, cdf/cdf[-1], grid)
        left, right = interior[1]-interior[0], interior[-1]-interior[-2]
        centers = np.r_[interior[0]-left*np.arange(g.radius,0,-1), interior,
                        interior[-1]+right*np.arange(1,g.radius+1)]
        h = local_gaps(centers)
    alpha = np.tile(g.alpha[1:]*(h/g.h), bundles)
    return dict(centers=np.tile(centers, bundles), h_ref=np.tile(h, bundles),
        alpha=alpha, alpha_bias=np.array(1+alpha.sum()), h_grid=np.array(g.h),
        bundle_id=np.repeat(np.arange(bundles), g.width), core=np.tile(g.core,bundles),
        corrected_halo=np.tile(g.corrected_halo,bundles),
        core_intervals=np.array(g.n), halo_radius=np.array(g.radius))


def initial(row):
    width, seed = row["width"], row["seed"]
    reproduction = row["stage"] == "reproduction"
    geo = geometry(width, 1 if reproduction else 4, row["mesh"])
    if reproduction:
        g = core.geometry(CORES[width])
        c, gamma = core.initial_physical(g, seed, "xavier_a_reference")
        z, xi = np.random.default_rng(seed).standard_normal((2,width))
        u = np.zeros((width,D)); u[:,0] = 1.
        params = dict(c=c[1:], gamma=gamma, centers=geo["centers"].copy(), u=u, b=c[0])
    else:
        z, xi = rng(seed,31).standard_normal(width), rng(seed,30).standard_normal(width)
        vectors = rng(seed,33).standard_normal((4,D))
        vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
        if row["direction"] == "oracle":
            vectors = teacher(seed)[:,np.arange(4)%row["r"]].T.copy()
        scale = math.sqrt(2/(width+1))
        params = dict(c=np.sqrt(geo["alpha"])*scale*xi*np.sign(z),
            gamma=(5/3)*scale*abs(z), centers=geo["centers"].copy(),
            u=vectors[geo["bundle_id"]].copy(), b=np.array(0.))
    geo.update(slope_draw=z, readout_draw=xi, input_scale=np.array(row["input_scale"]))
    return params, geo


def rates(row, geo):
    h = geo["h_ref"] if row["h_policy"] == "local" else np.full(row["width"],geo["h_grid"])
    setting = row["setting"]
    power = 1. if setting == "h_inv_h" else .5
    c = BASE*h**power
    gamma = (np.zeros_like(h) if setting == "frozen" else c.copy() if setting == "equal"
             else BASE/h)
    return dict(c=c, gamma=gamma, centers=BASE*np.sqrt(h),
                b=np.array(BASE*float(geo["h_grid"])**power),
                u=np.array(BASE if row["direction"] == "learned" else 0.))


def samples(row, split, count=None):
    if row["stage"] == "reproduction":
        count = count or (16*CORES[row["width"]]+1 if split == "train" else 32768)
        z = np.linspace(-1.,1.,count) if split == "train" else -1+(np.arange(count)+.5)*2/count
        x = np.zeros((count,D)); x[:,0] = z
        return x, functions.target(z,row["target"],np)
    x = rng(row["seed"],SPLIT_TAGS[split]).standard_normal((count or SIZES[split],D))
    y = previous.target(x,row["seed"],row["r"],row["kappa"])
    return x/row["input_scale"], y


def setup(row, counts=None):
    counts = counts or {}
    params, geo = initial(row)
    x,y = samples(row,"train",counts.get("train"))
    xv,yv = samples(row,"validation",counts.get("validation"))
    return params,geo,x,y,xv,yv
