"""Measure a local waveform change, its sine projection, and the next finite step."""
from pathlib import Path

import numpy as np

from .probe import EPS, PULSES, rms, sech2, sign_if_resolved


OUTPUT = Path("output/diagnostics/adam_fourier_slope_signs")


class Waveform:
    """The last two rows of z are the actual responses at x=-1 and x=1."""

    def __init__(self, x, y, modes, target_mode, z, readout, intercept):
        self.y, self.z = y, z
        self.a, self.intercept = readout, intercept
        self.phi, self.derivative = np.tanh(z), sech2(z)
        self.q = self.phi @ readout + intercept
        self.modes = modes
        waves = np.sqrt(2)*np.sin(np.pi*np.outer(modes, x))
        self.project = waves / np.sum(waves**2, axis=1)[:, None]
        self.chord = self.project @ np.column_stack(((1-x)/2, (1+x)/2))
        self.target_index = modes.index(target_mode) if target_mode is not None else None
        if target_mode is not None:
            np.testing.assert_allclose(waves[self.target_index], y, atol=2e-14, rtol=0)

    def components(self, prediction, tangent):
        q, v = prediction[:-2], tangent[:-2]
        total = np.mean((self.y-q)*v)
        if self.target_index is None:
            return np.array([total])
        b = self.project[self.target_index] @ q
        sine = (1-b)*np.mean(self.y*v)
        rest = -np.mean((q-b*self.y)*v)
        return np.array([total, sine, rest])

    def measure(self, dz, da, dc, archived_descent, *, finite_step):
        """dz, da, dc are displacements, with the sign of actual motion."""
        def predict(t):
            return np.tanh(self.z+t*dz) @ (self.a+t*da) + (self.intercept+t*dc)

        v = (self.derivative*dz) @ self.a + self.phi @ da + dc
        forces = self.components(self.q, v)
        observed = self.project @ v[:-2]
        line = self.chord @ v[-2:]
        scale = rms(v[:-2])
        force_scale = rms(self.y-self.q[:-2])*scale
        check_forces, check_modes, check_lines = [], [], []
        # Scale the FD increments in physical coordinates. A direction equal
        # to one small Adam update needs a larger multiplier than a unit stretch.
        speed = max(np.max(abs(dz)), np.max(abs(da)), abs(dc))
        for pulse in PULSES:
            t = pulse/speed if speed else pulse
            plus, minus = predict(t), predict(-t)
            difference = (plus-minus)/(2*t)
            check_forces.append(self.components((plus+minus)/2, difference))
            check_modes.append(self.project @ difference[:-2])
            check_lines.append(self.chord @ difference[-2:])

        signs = sign_if_resolved(forces, *check_forces, force_scale)
        initial_net_sign = int(signs[0])
        refined = bool(np.any((signs == 0) & (forces != 0)) and speed)
        if refined:
            finer = []
            for pulse in PULSES:
                t = pulse/(4*speed)
                plus, minus = predict(t), predict(-t)
                finer.append(self.components((plus+minus)/2, (plus-minus)/(2*t)))
            fine_signs = sign_if_resolved(forces, *finer, force_scale)
            signs = np.where(signs == 0, fine_signs, signs)
            check_forces = finer
        mode_sign = sign_if_resolved(observed, *check_modes, scale)
        line_sign = sign_if_resolved(line, *check_lines, max(abs(v[-2:])))
        np.testing.assert_allclose(forces[0], archived_descent, atol=4e-12, rtol=2e-9)
        state = dict(net=forces[0], net_sign=int(signs[0]), initial_net_sign=initial_net_sign,
                     refined_fd=refined, finest_net_fd=check_forces[-1][0], archived_descent=archived_descent,
                     force_check_error=abs(forces[0]-archived_descent), tangent_rms=scale)
        modes = [dict(mode=k, db=a, chord_db=b, interior_db=a-b,
                      db_sign=int(s), chord_sign=int(ls), fine_fd_db=fd)
                 for k, a, b, s, ls, fd in zip(self.modes, observed, line, mode_sign,
                                                line_sign, check_modes[-1], strict=True)]
        if self.target_index is not None:
            b = self.project[self.target_index] @ self.q[:-2]
            np.testing.assert_allclose(forces[1]+forces[2], forces[0], atol=1e-13, rtol=1e-10)
            state.update(amplitude=b, sine=forces[1], rest=forces[2],
                         sine_sign=int(signs[1]), rest_sign=int(signs[2]))
        if finite_step:
            direct = predict(1.) - self.q
            # Addition formula for tanh. This also resolves small changes in
            # large predictions; direct subtraction provides an independent check.
            shift = np.tanh(dz)
            feature_change = self.derivative*shift/(1+self.phi*shift)
            change = feature_change @ self.a + np.tanh(self.z+dz) @ da + dc
            np.testing.assert_allclose(change, direct, rtol=3e-9,
                                       atol=32*EPS*(1+np.sum(abs(self.a))+abs(self.intercept)))
            def finite_sign(value, check, scale):
                return np.where(abs(value)>4*abs(value-check)+128*EPS*scale, np.sign(value), 0)
            coeff, ends = self.project @ change[:-2], self.chord @ change[-2:]
            coeff_sign = finite_sign(coeff, self.project @ direct[:-2], rms(change[:-2]))
            ends_sign = finite_sign(ends, self.chord @ direct[-2:], max(abs(change[-2:])))
            for i, row in enumerate(modes):
                row.update(finite_db=coeff[i], finite_chord_db=ends[i],
                           finite_db_sign=int(coeff_sign[i]), finite_chord_sign=int(ends_sign[i]))
            state["finite_loss_decrease"] = np.mean(change[:-2]*(self.y-self.q[:-2]-change[:-2]/2))
            if self.target_index is not None:
                db = coeff[self.target_index]
                state["finite_sine_decrease"] = ((1-b)-db/2)*db*np.mean(self.y**2)
        return state, modes


def radial_motion(gamma, delta):
    """Projection of the physical slope step and the exact finite RMS change."""
    radial = gamma @ delta
    current, following = rms(gamma), rms(gamma+delta)
    change = (2*radial+delta@delta)/(len(gamma)*(following+current))
    np.testing.assert_allclose(change, following-current, atol=8*np.spacing(current), rtol=1e-11)
    return dict(rms_slope=current, rms_change=change, radial=radial,
                radial_fraction=radial/(gamma@gamma))
