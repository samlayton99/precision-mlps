"""Small FP64 residual models for the width-512 boosting pilot."""
import jax
import jax.numpy as jnp
import numpy as np

from .run import predict
from .stable_pairs import paired_predict


VARIANTS = {
    "michaud-tanh": dict(parent_width=256, stages=1, kind="tanh", width=256),
    "repeated-tanh": dict(parent_width=128, stages=3, kind="tanh", width=128),
    "wang-lai-sine": dict(parent_width=128, stages=3, kind="sine", width=16),
    "deepmind-fourier": dict(parent_width=128, stages=3, kind="fourier", width=16),
    "spectrum-l10": dict(parent_width=128, stages=3, kind="spectral", width=16),
}


def normalize_residual(residual):
    """Use training data only; return an explicit terminal flag at exact zero."""
    r = np.asarray(residual, dtype=np.float64)
    maximum = float(np.max(np.abs(r)))
    if not np.isfinite(maximum):
        raise ValueError("Nonfinite frozen-model residual")
    scale = maximum*np.sqrt(np.mean((r/maximum)**2)) if maximum else 0.
    return scale, r/scale if scale else np.zeros_like(r)


def spectrum(residual, grid, count=16):
    """FFT on [-1,1), dropping the duplicate periodic endpoint.

    The phase shift maps FFT coordinates x+1 back to physical coordinates x.
    This supplies initialization only; it does not fit any readout weights.
    """
    x, r = np.asarray(grid), np.asarray(residual)
    if x.size != r.size or not np.allclose(x, np.linspace(-1., 1., len(x)), rtol=0, atol=1e-14):
        raise ValueError("Expected the endpoint-inclusive uniform training grid")
    n = len(x)-1
    coefficients = np.fft.rfft(r[:-1]-np.mean(r[:-1]))
    modes = np.arange(1, len(coefficients))
    # Stable tie handling makes the DC-only fallback deterministic.
    order = np.argsort(-np.abs(coefficients[1:]), kind="stable")
    chosen = modes[order[:count]]
    if len(chosen) != count:
        raise ValueError("Too few training samples for the requested Fourier modes")
    amplitudes = 2*np.abs(coefficients[chosen])/n
    if n % 2 == 0:
        amplitudes[chosen == n//2] *= .5
    dominant = int(chosen[0]) if np.abs(coefficients[chosen[0]]) > 0 else 0
    return dict(frequency=np.pi*chosen, phase=np.angle(coefficients[chosen])+np.pi*chosen,
                amplitudes=amplitudes, modes=chosen, dominant_mode=dominant,
                frequency_std=max(1., np.pi*dominant))


def spectral_diagnostics(residual):
    """Training-residual coverage, including DC energy and the endpoint jump."""
    r = np.asarray(residual, dtype=np.float64)
    coefficients = np.fft.rfft(r[:-1])
    energy = np.abs(coefficients)**2
    energy[1:] *= 2
    if (len(r)-1) % 2 == 0:energy[-1] *= .5
    ordered = np.sort(energy[1:])[::-1]
    total, ac = float(energy.sum()), float(energy[1:].sum())
    result = dict(normalized_mean=float(np.mean(r[:-1])),
                  normalized_endpoint_jump=float(r[-1]-r[0]),
                  dc_energy_fraction=float(energy[0]/total) if total else 0.)
    for count in (16,32):
        captured = float(ordered[:count].sum())
        result[f"energy_fraction_{count}"] = captured/total if total else 0.
        result[f"nonconstant_energy_fraction_{count}"] = captured/ac if ac else 0.
    return result


def parameter_count(kind, width, hidden_width=None):
    if kind == "tanh":return 3*width+1
    hidden = width if hidden_width is None else hidden_width
    return (width//2 if kind == "fourier" else 2*width)+width*hidden+2*hidden+1


def initialize(kind, width, residual, grid, seed, stage, hidden_width=None):
    key = jax.random.fold_in(jax.random.key(seed), stage)
    keys = jax.random.split(key, 4)
    zero = lambda n: jnp.zeros(n, dtype=jnp.float64)
    fixed = dict(amplitudes=zero(0))
    if kind == "tanh":
        init = jax.nn.initializers.lecun_normal()
        p = jnp.concatenate((init(keys[0], (1,width), jnp.float64).ravel(), zero(width),
                             init(keys[2], (width,1), jnp.float64).ravel(), zero(1)))
        return p, fixed, dict(initialization="lecun_normal", seed=seed, stage=stage)
    hidden = width if hidden_width is None else hidden_width
    if width < 1 or hidden < 1 or (kind == "fourier" and width % 2):
        raise ValueError("Invalid feature/hidden dimensions")
    spec = spectrum(residual, grid, width)
    if kind == "spectral":
        first = [jnp.asarray(spec["frequency"]), jnp.asarray(spec["phase"])]
        fixed = dict(amplitudes=jnp.asarray(spec["amplitudes"]))
    elif kind in ("sine", "fourier"):
        count = width if kind == "sine" else width//2
        first = [spec["frequency_std"]*jax.random.normal(keys[0], (count,), dtype=jnp.float64)]
        if kind == "sine":
            first.append(jax.random.uniform(keys[1], (width,), dtype=jnp.float64,
                                            minval=-jnp.pi, maxval=jnp.pi))
    else:
        raise ValueError(kind)
    init = jax.nn.initializers.glorot_normal()
    p = jnp.concatenate((*first, init(keys[2], (width,hidden), jnp.float64).ravel(), zero(hidden),
                         init(keys[3], (hidden,1), jnp.float64).ravel(), zero(1)))
    metadata = {k:np.asarray(v).tolist() for k,v in spec.items()}
    return p, fixed, dict(metadata, initialization=kind, seed=seed, stage=stage)


def correction(kind, p, x, fixed, pairing=None, width=16, hidden_width=None):
    if kind == "tanh":
        return predict(p,x) if pairing is None else paired_predict(p,x,pairing)
    hidden_width = width if hidden_width is None else hidden_width
    if kind == "fourier":
        angles = x[:,None]*p[:width//2]
        features = jnp.concatenate((jnp.sin(angles),jnp.cos(angles)), axis=1)
        offset = width//2
    elif kind in ("sine", "spectral"):
        angles = x[:,None]*p[:width]+p[width:2*width]
        features = jnp.sin(angles) if kind == "sine" else jnp.cos(angles)*fixed["amplitudes"]
        offset = 2*width
    else:
        raise ValueError(kind)
    hidden = jnp.tanh(features @ p[offset:offset+width*hidden_width].reshape(width,hidden_width)
                      +p[offset+width*hidden_width:offset+width*hidden_width+hidden_width])
    return hidden @ p[-hidden_width-1:-1]+p[-1]


def merge_tanh(parent, stages):
    """Ordinary FP64 shallow network, with each residual scale in its readout."""
    width = (parent.size-1)//3
    weights, biases, readouts, bias = [parent[:width]], [parent[width:2*width]], [parent[2*width:3*width]], parent[-1]
    for stage in stages:
        p, scale = stage["parameters"], stage["scale"]
        width = (p.size-1)//3
        weights.append(p[:width]); biases.append(p[width:2*width]); readouts.append(scale*p[2*width:3*width])
        bias = bias+scale*p[-1]
    return jnp.concatenate((*weights,*biases,*readouts,jnp.reshape(bias,(1,))))


def ensemble(parent, stages, kind, x, staged=False, width=16, hidden_width=None):
    if kind == "tanh" and not staged:
        return predict(merge_tanh(parent,stages),x)
    value = predict(parent,x)
    for stage in stages:
        value = value+stage["scale"]*correction(kind,stage["parameters"],x,stage["fixed"],
                                                width=width,hidden_width=hidden_width)
    return value


def squared_norm(error, power=2):
    """Squared normalized Lp norm, avoiding tenth-power overflow/underflow."""
    if power == 2:
        return jnp.mean(error**2)
    maximum = jax.lax.stop_gradient(jnp.max(jnp.abs(error)))
    return jax.lax.cond(maximum > 0,
        lambda m:m*m*jnp.mean((jnp.abs(error)/m)**power)**(2./power),
        lambda _:jnp.asarray(0.,dtype=error.dtype), maximum)
