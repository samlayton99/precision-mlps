from collections import Counter

from experiments.adam_ssbroyden_baselines.boosting import parameter_count
from experiments.adam_ssbroyden_baselines.boosting_run import configuration
from experiments.adam_ssbroyden_baselines.spectrum_diagnostic import manifest, statistics


def test_matrix_has_three_paired_seeds_and_counts_fixed_inference_values(tmp_path):
    tasks=manifest(tmp_path)
    assert len(tasks)==24 and len({t["run_name"] for t in tasks})==24
    assert set(Counter(t["family"] for t in tasks).values())=={3}
    assert Counter(t["seed"] for t in tasks)=={20:8,21:8,22:8}
    assert tasks[0]["family"]=="spectrum-f16-h16-p10" and tasks[0]["seed"]==20
    for task in tasks:
        cfg=configuration(task)
        assert cfg["parent_width"]==128 and cfg["stages"]==3
        assert cfg["samples"]==4096 and cfg["validation_samples"]==8192
        assert cfg["warmup_updates"]==10000 and cfg["cap"]==30000
        assert cfg["loss_power"]==task["loss_power"]
        if cfg["kind"]=="tanh":
            count=3*(128+3*cfg["width"])+1
            assert count=={113:1402,214:2311}[cfg["width"]]
        else:
            count=385+3*(parameter_count(cfg["kind"],cfg["width"],16)+1+(cfg["width"] if cfg["kind"]=="spectral" else 0))
            assert count==(1351 if cfg["kind"]=="sine" else {16:1399,32:2311}[cfg["width"]])


def test_recommendation_requires_three_pairs_and_supporting_report_grid():
    rows=[]
    for seed,spectral in zip((20,21,22),(0.5,0.6,2.)):
        rows.extend([dict(family="spectrum-f16-h16-p2",seed=seed,validation_l2re=spectral,report_l2re=spectral),
                     dict(family="tanh-w113-p2",seed=seed,validation_l2re=1.,report_l2re=1.)])
    spectral=lambda rs:next(r for r in statistics(rs) if r["family"].startswith("spectrum"))
    assert spectral(rows)["recommend_width_sweep"]
    assert "recommend_width_sweep" not in spectral(rows[:-2])
    rows[0]["report_l2re"]=3.
    assert not spectral(rows)["recommend_width_sweep"]
