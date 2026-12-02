"""Disentangle endpoint tilt and individual unwanted harmonics on the pure-sine grid."""
import numpy as np

from .probe import PULSES, rms, sech2, sign_if_resolved


def transfer_to_other_targets(x, probe_sines, z, dz, gamma, bias, readout, direction):
    """Compare the two-endpoint prediction with full-grid sine sensitivities."""
    v = (sech2(z)*dz) @ readout
    gx = np.array([-1., 1.])[:, None]*gamma
    end_z = gx+bias
    end_dz = end_z if direction == "center_fixed" else gx
    vends = (sech2(end_z)*end_dz) @ readout
    chord = np.interp(x, [-1., 1.], vends)
    observed = probe_sines @ v / len(x)
    predicted = probe_sines @ chord / len(x)
    fd = []
    for h in PULSES:
        plus = np.tanh(z+h*dz) @ readout
        minus = np.tanh(z-h*dz) @ readout
        fd.append(probe_sines @ (plus-minus)/(2*h*len(x)))
    signs = sign_if_resolved(observed, *fd, rms(v))
    return [dict(db=a, chord_db=b, sign=int(s), fine_fd_db=d)
            for a, b, s, d in zip(observed, predicted, signs, fd[1], strict=True)]


def sine_followup(x, y, k, gamma, bias, readout, intercept, direction):
    def values(points, t=None):
        gx = points[:, None]*gamma
        z = gx+bias
        dz = z if direction == "center_fixed" else gx
        if t is None:
            return (sech2(z)*dz) @ readout
        return np.tanh(z+t*dz) @ readout+intercept

    q, v = values(x, 0.), values(x)
    ends = np.array([-1., 1.])
    qends, vends = values(ends, 0.), values(ends)
    def amplitude(wave):
        return np.mean(wave*y)/np.mean(y*y)

    qline = np.interp(x, ends, qends)
    vline = np.interp(x, ends, vends)
    db = amplitude(v)
    db_line = amplitude(vline)
    db_remainder = amplitude(v-vline)
    np.testing.assert_allclose(db, db_line+db_remainder, atol=2e-14)

    # For pure sine, the target coefficient at every other nonzero
    # wavenumber is zero. Each score includes both real phases.
    mult = np.full(len(x)//2+1, 2.)
    mult[[0, -1]] = 1.
    def force_at_absent_bins(pred, change):
        qk = np.fft.rfft(pred, norm="forward")
        vk = np.fft.rfft(change, norm="forward")
        return -mult*np.real(np.conj(qk)*vk)

    actual = force_at_absent_bins(q, v)
    fd = []
    for h in PULSES:
        plus, minus = values(x, h), values(x, -h)
        fd.append(force_at_absent_bins((plus+minus)/2, (plus-minus)/(2*h)))
    signs = sign_if_resolved(actual, *fd, rms(q-y)*rms(v))
    absent = (np.arange(len(signs)) != k) & (np.arange(len(signs)) > 0)
    inward = absent & (signs < 0)
    outward = absent & (signs > 0)
    resolved = inward | outward
    strongest = int(np.argmax(np.where(outward, actual, -np.inf))) if outward.any() else None
    return dict(amplitude=amplitude(q), chord_amplitude=amplitude(qline), db=db, chord_db=db_line,
                zero_endpoint_db=db_remainder, q_left=qends[0], q_right=qends[1],
                v_left=vends[0], v_right=vends[1],
                absent_inward_bins=int(inward.sum()), absent_outward_bins=int(outward.sum()),
                absent_unresolved_bins=int((absent & ~resolved).sum()),
                absent_inward_mass_fraction=abs(actual[inward]).sum()/abs(actual[resolved]).sum(),
                absent_resolved_mass_fraction=abs(actual[resolved]).sum()/abs(actual[absent]).sum(),
                strongest_outward_bin=strongest,
                strongest_outward_force=actual[strongest] if strongest is not None else None,
                strongest_outward_fd=fd[1][strongest] if strongest is not None else None)
