"""Local response to multiplying slopes by 1+t. All inner products use sample means."""
import csv
from pathlib import Path

import numpy as np


EPS = np.finfo(float).eps
PULSES = (1e-4, 5e-5)
OUTPUT = Path("output/diagnostics/gd_fourier_slope_signs")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rms(x):
    return np.sqrt(np.mean(x*x))


def sech2(z):
    e = np.exp(-2*np.abs(z))
    return 4*e/(1+e)**2


def sign_if_resolved(value, check1, check2, scale):
    # A sign must clear both independent finite-difference discrepancies
    # and the scale of double-precision cancellation. Preserve the raw values.
    error = np.maximum(abs(value-check1), abs(value-check2))
    return np.where(abs(value) > 4*error + 128*EPS*scale, np.sign(value), 0)


def spectral_scores(q, v, y, pulses, gamma_rms, dx):
    """A Fourier pair is one wavenumber. The DC contribution is kept separately."""
    n = len(q)
    freq = 2*np.pi*np.fft.rfftfreq(n, d=dx)
    u = np.abs(freq)*np.pi/(2*gamma_rms)
    gain = np.zeros_like(u)
    gain[1:] = u[1:]/np.tanh(u[1:])-1
    multiplicity = np.full(len(freq), 2.)
    multiplicity[0] = 1.
    if n % 2 == 0:
        multiplicity[-1] = 1.

    def fft(a):
        return np.fft.rfft(a, norm="forward")

    qk, vk, yk = fft(q), fft(v), fft(y)
    def force(pred, tangent):
        return multiplicity*np.real(np.conj(yk-pred)*tangent)

    observed = force(qk, vk)
    np.testing.assert_allclose(observed.sum(), np.mean((y-q)*v), atol=3e-13, rtol=2e-12)
    predicted = gain*force(qk, qk)
    fd = [force(fft(mid[:, 0]), fft(deriv[:, 0])) for mid, deriv in pulses]
    scale = rms(y-q)*rms(v)
    signs = sign_if_resolved(observed, fd[0], fd[1], scale)[1:]
    mass = abs(observed[1:])
    valid = signs != 0
    agreed = valid & (signs == np.sign(predicted[1:]))
    mass_resolved = mass[valid].sum()
    ref_tangent = np.fft.irfft(gain*qk, n=n, norm="forward")
    return dict(predicted_net=predicted.sum(),
                unweighted_ac_net=force(qk, qk)[1:].sum(),
                actual_dc=observed[0], actual_ac=observed[1:].sum(),
                resolved_ac_force_fraction=mass_resolved/mass.sum() if mass.sum() else np.nan,
                ac_force_weighted_agreement=mass[agreed].sum()/mass_resolved if mass_resolved else np.nan,
                resolved_pairs=int(valid.sum()), agreeing_pairs=int(agreed.sum()),
                transfer_relative_error=rms(v-ref_tangent)/rms(v) if rms(v) else np.nan)


def probe(phi, dphi, coefficients, y, features_at, *, sine_cos=None, spectrum=None):
    """phi includes a final constant column. dphi is its directional derivative at t=0."""
    coefficients = np.asarray(coefficients)
    weights = coefficients[:, None]
    if sine_cos is not None:
        # Remove both phases from the prediction by the smallest Euclidean change
        # of the readout, including its bias. Keep these weights fixed in the pulse.
        waves = np.stack([y/rms(y), sine_cos/rms(sine_cos)])
        mode_map = waves @ phi / len(y)
        _, sv, right = np.linalg.svd(mode_map, full_matrices=False)
        span = right[sv > sv[0]*max(mode_map.shape)*EPS]
        null = coefficients - span.T @ (span @ coefficients)
        null -= span.T @ (span @ null)
        weights = np.column_stack([coefficients, null])
    base = phi @ weights
    response = dphi @ weights
    q, v = base[:, 0], response[:, 0]
    pulses = []
    for t in PULSES:
        plus = features_at(t) @ weights
        minus = features_at(-t) @ weights
        pulses.append(((plus+minus)/2, (plus-minus)/(2*t)))

    measured = np.mean((y-q)*v)
    observed_fd = [np.mean((y-mid[:, 0])*dv[:, 0]) for mid, dv in pulses]
    scale = rms(q-y)*rms(v)
    tangent_errors = [rms(dv[:, 0]-v) for _, dv in pulses]
    row = dict(measured_net=measured, net_fd_coarse=observed_fd[0], net_fd_fine=observed_fd[1],
               net_sign=int(sign_if_resolved(measured, *observed_fd, scale)),
               tangent_rms=rms(v), tangent_fd_error=tangent_errors[1])
    if spectrum is not None:
        row.update(spectral_scores(q, v, y, pulses, *spectrum))
    if sine_cos is None:
        return row

    ynorm = rms(y)
    def components(pred, deriv):
        b = np.mean(pred*y)/ynorm**2
        db = np.mean(deriv*y)/ynorm**2
        return b, db, (1-b)*db*ynorm**2, -np.mean((pred-b*y)*deriv)

    b, db, fs, fr = components(q, v)
    cfd = [components(mid[:, 0], dv[:, 0]) for mid, dv in pulses]
    np.testing.assert_allclose(fs+fr, measured, atol=5e-13, rtol=1e-11)
    null_amplitude = np.linalg.norm(waves @ base[:, 1]/len(y))/ynorm
    null_vec = waves @ response[:, 1]/len(y)/ynorm
    null_fd_err = max(np.linalg.norm(null_vec-waves @ dv[:, 1]/len(y)/ynorm) for _, dv in pulses)
    null_speed = np.linalg.norm(null_vec)
    plus_one = features_at(.01) @ null
    recovered = np.linalg.norm(waves @ (plus_one-base[:, 1])/len(y))/ynorm
    sine_sign = int(sign_if_resolved(fs, cfd[0][2], cfd[1][2], scale))
    rest_sign = int(sign_if_resolved(fr, cfd[0][3], cfd[1][3], scale))
    row.update(amplitude=b, amplitude_derivative=db, sine_force=fs, rest_force=fr,
               predicted_sine_sign=int(np.sign(b*(1-b))), sine_sign=sine_sign, rest_sign=rest_sign,
               sine_fd_fine=cfd[1][2], rest_fd_fine=cfd[1][3],
               null_amplitude=null_amplitude, null_speed=null_speed, null_fd_error=null_fd_err,
               null_generated=bool(null_speed > 4*null_fd_err + 128*EPS*(1+np.abs(null).sum())/ynorm),
               recovered_at_one_percent=recovered,
               removed_readout_fraction=np.linalg.norm(coefficients-null)/np.linalg.norm(coefficients))
    return row
