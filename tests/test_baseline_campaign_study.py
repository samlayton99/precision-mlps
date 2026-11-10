from collections import Counter
import json

import pytest

from experiments.adam_ssbroyden_baselines.campaign_study import first_screen,confirmation,manifest


def test_screen_and_confirmation_are_disjoint_complete_matrices(tmp_path):
    specs=first_screen()
    assert len(specs) == 144
    assert {s["seed"] for s in specs} == {0}
    assert Counter(s["method"] for s in specs) == dict(ssbroyden=36,lbfgs=18,adam=30,muon=30,soap=30)
    recipes={method:next(s for s in specs if s["method"] == method) for method in ("ssbroyden","lbfgs","soap","muon","adam")}
    cases=confirmation(recipes,dict(runge=8192))
    assert len(cases) == len({(s["method"],s["target"],s["width"],s["seed"]) for s in cases}) == 225
    assert Counter(s["method"] for s in cases) == dict.fromkeys(recipes,45)
    assert [s["seed"] for s in cases] == [2]*75+[3]*75+[4]*75
    assert {s["samples"] for s in cases if s["target"] == "runge"} == {8192}
    path=manifest(specs[:2],tmp_path,"small")
    assert len(json.loads(path.read_text())["tasks"]) == 2
    with pytest.raises(FileExistsError):manifest(specs[:2],tmp_path,"small")
