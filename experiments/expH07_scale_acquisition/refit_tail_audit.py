"""Post-hoc check of unstable oracle refits on the one-direction high-frequency target."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import analysis, data, kernel, run, study


def main():
    root = study.ROOT
    analysis.ready_manifest(root)
    records, sources = [], {}
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharex="row")
    for seed in data.SEEDS:
        group = f"transfer_r1_k2_s{seed}_oracle_c1e-02"
        folder = root/study.RUN/group
        saved = json.loads((root/"analysis"/(group+".json")).read_text())
        sources[group] = run.sha(root/"analysis"/(group+".npz"))
        with np.load(folder/"initial.npz") as initial:
            v = initial["u"][0]
        with np.load(folder/"data.npz") as training:
            ztrain = training["train_x"] @ v
        xe = data.inputs(seed, "test"); ze = xe @ v; ye = data.profile(ze, 2.)
        low, high = float(ztrain.min()), float(ztrain.max())
        outside = (ze < low) | (ze > high)
        z = np.linspace(min(low, ze.min()), max(high, ze.max()), 4001)
        with np.load(root/"analysis"/(group+".npz")) as archive:
            for column, rate in enumerate((.01, .1)):
                endpoint = next(r for r in saved["endpoints"] if r["rate_gamma"] == rate)
                rid = endpoint["run_id"]; prefix = rid+"_t100000_"
                p = {key:archive[prefix+key] for key in kernel.GROUPS}
                np.testing.assert_array_equal(p["u"], np.broadcast_to(v, p["u"].shape))
                fitted = archive[prefix+"refit_c"]
                error = (analysis.features(xe, p) @ fitted-ye)**2
                checkpoint = next(r for r in saved["checkpoints"] if r["run_id"] == rid and r["step"] == 100000)
                np.testing.assert_allclose(error.mean(), checkpoint["refits"][1]["test_mse"], rtol=1e-7, atol=1e-12)
                worst = int(np.argmax(error))
                records.append(dict(run_id=rid,seed=seed,rate_gamma=rate,cutoff=1e-12,
                    train_projection_range=[low,high],test_projection_range=[float(ze.min()),float(ze.max())],
                    outside_test_count=int(outside.sum()),test_count=len(ze),
                    test_mse=float(error.mean()),inside_test_mse=float(error[~outside].mean()),
                    outside_error_fraction=float(error[outside].sum()/error.sum()),
                    worst_projection=float(ze[worst]),worst_point_error_fraction=float(error[worst]/error.sum()),
                    refit_coefficient_l2=float(np.linalg.norm(fitted)),
                    executed_test_mse=checkpoint["executed_test_mse"]))
                phi = np.column_stack((np.ones(len(z)), np.tanh((z[:,None]-p["centers"])*p["gamma"])))
                truth = data.profile(z, 2.)
                ax = axs[seed,column]
                ax.axvspan(low, high, color="#aaaaaa", alpha=.15, label="Training projection range")
                ax.plot(z, np.maximum(abs(phi @ analysis.coefficients(p)-truth),1e-14), color="black", lw=1, label="Executed model")
                ax.plot(z, np.maximum(abs(phi @ fitted-truth),1e-14), color="#a23b72", lw=1, label="Detached refit, cutoff 1e-12")
                ax.set(yscale="log", xlabel="Target projection z (input standard deviations)", ylabel="Absolute prediction error",
                       title=f"Oracle directions · seed {seed} · slope rate {rate:g}")
                ax.grid(alpha=.2)
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    (root/"figures").mkdir(exist_ok=True)
    fig.savefig(root/"figures"/"refit_tail_audit.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    run.io.write_json(root/"analysis"/"refit_tail_audit.json", dict(posthoc=True,
        source_sha256=run.sha(__file__),parameter_archive_sha256=sources,cases=records,
        figure="figures/refit_tail_audit.png",figure_error_floor=1e-14))
    print(json.dumps(records,indent=2), flush=True)


if __name__ == "__main__":
    main()
