"""Runner stores physical rates/references and resumes its own unchanged state."""
import json

import jax
import numpy as np
import pytest

from experiments.expH08_construction_scale_acquisition import data,run,study


def test_disk_resume_and_reference_provenance(tmp_path):
    rows = study.groups(study.manifest("local"))[0]
    counts = dict(train=24,validation=16)
    run.run_group(rows,tmp_path/"resumed",stop=10,counts=counts)
    run.run_group(rows,tmp_path/"resumed",stop=20,counts=counts)
    run.run_group(rows,tmp_path/"whole",stop=20,counts=counts)
    a,b = [run.read(tmp_path/k/rows[0]["group"]/"latest.pkl") for k in ("resumed","whole")]
    for x,y in zip(jax.tree.leaves(a["state"]),jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(np.concatenate(a["histories"]),np.concatenate(b["histories"]))
    folder = tmp_path/"resumed"/rows[0]["group"]
    configuration = json.loads((folder/"configuration.json").read_text())
    assert configuration["test_access"] is False
    assert configuration["input_scale"] == 4.
    assert [v["step"] for v in a["validation"]] == [0,1,2,5,10,20]
    with np.load(folder/"reference.npz") as geo, np.load(folder/"rates.npz") as rates:
        assert rates["c"].shape == (4,512)
        for i,row in enumerate(rows):
            expected = data.rates(row,geo)
            for key in expected:
                np.testing.assert_array_equal(rates[key][i],expected[key])
        np.testing.assert_array_equal(rates["gamma_raw"],rates["gamma"]/4)
        np.testing.assert_array_equal(rates["centers_raw"],rates["centers"]*4)
    with pytest.raises(ValueError,match="configuration changed"):
        run.run_group(rows,tmp_path/"resumed",stop=21,counts=dict(train=32,validation=16))
