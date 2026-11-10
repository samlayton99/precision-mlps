import pytest

from experiments.adam_ssbroyden_baselines.campaign_plots import aggregate,collect


def test_missing_sweep_is_unstarted_and_partial_seeds_are_explicit(tmp_path):
    rows,cells=collect(tmp_path)
    assert rows == [] and len(cells) == 225 and {c["status"] for c in cells} == {"unstarted"}
    rows=[dict(method="adam",target="sine",width=128,seed=2,**{"standard/report_l2re":.03}),
          dict(method="adam",target="sine",width=128,seed=3,**{"standard/report_l2re":.01})]
    _,stat=aggregate(rows,"adam","sine",128,"standard")
    assert stat == dict(n=2,median=.02,minimum=.01,maximum=.03)
    with pytest.raises(ValueError,match="Duplicate"):
        aggregate(rows+rows[:1],"adam","sine",128,"standard")
