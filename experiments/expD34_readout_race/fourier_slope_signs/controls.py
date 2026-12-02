"""Cross periodic/finite boundaries with equal/unequal tanh slopes at matched states."""
import numpy as np

from .probe import OUTPUT, probe, rms, sech2, write_rows


def run():
    n = 1024
    x = -1 + 2*(np.arange(n)+.5)/n
    y = np.sqrt(2)*np.sin(2*np.pi*x)
    rows = []
    for seed in range(4):
        rng = np.random.default_rng(20261201+seed)
        left = rng.uniform(-.95, .6, 12)
        right = left+rng.uniform(.08, .45, 12)
        coefficients = rng.normal(size=13)
        ratios = rng.permutation(2**np.linspace(-2, 2, 12))
        for steepness in (2., 8.):
            for spread in ("equal", "unequal"):
                gamma = np.full(12, steepness) if spread == "equal" else steepness*ratios
                for boundary in ("periodic", "finite"):
                    # Each box is a difference of two tanh jumps. Its image sum
                    # converges absolutely; omitted tails have |z| > 22.
                    extent = int(np.ceil(22/(2*min(gamma))))+2 if boundary == "periodic" else 0
                    shifts = range(-extent, extent+1)
                    def boxes(t, derivative=False):
                        result = np.zeros((n, len(gamma)+1))
                        for j in shifts:
                            zl = (x[:, None]-left-2*j)*gamma
                            zr = (x[:, None]-right-2*j)*gamma
                            if derivative:
                                result[:, :-1] += zl*sech2(zl)-zr*sech2(zr)
                            else:
                                result[:, :-1] += np.tanh((1+t)*zl)-np.tanh((1+t)*zr)
                        result[:, -1] = 0. if derivative else 1.
                        return result

                    row = probe(boxes(0), boxes(0, derivative=True), coefficients, y, boxes,
                                sine_cos=np.cos(2*np.pi*x), spectrum=(rms(gamma), 2/n))
                    row.update(seed=seed, base_gamma=steepness, slopes=spread, boundary=boundary)
                    if boundary == "periodic" and spread == "equal":
                        assert row["transfer_relative_error"] < 1e-10
                        assert row["net_sign"] == np.sign(row["predicted_net"])
                        assert not row["null_generated"] and row["recovered_at_one_percent"] < 1e-12
                    rows.append(row)
    write_rows(OUTPUT/"controls.csv", rows)
    print(f"{len(rows)} matched controls, all common-periodic identities verified")


if __name__ == "__main__":
    run()
