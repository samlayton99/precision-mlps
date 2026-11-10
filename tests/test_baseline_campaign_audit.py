import gzip
import json

import pytest

from experiments.adam_ssbroyden_baselines.campaign_audit import audit_history


def test_raw_history_audit_accepts_handoff_and_rejects_gaps(tmp_path):
    def row(step,phase,optimizer):
        return dict(total_updates=step,accepted_updates=step,phase=phase,optimizer_updates=optimizer,
            train_mse=1.,validation_mse=1.,best_validation_mse=1.,train_l2re=1.,validation_l2re=1.,best_validation_l2re=1.)
    rows=[row(1,"adam-warmup",0),row(2,"adam-warmup",0),row(2,"optimizer",0),row(3,"optimizer",1)]
    path=tmp_path/"history.jsonl.gz"
    def save(rows):
        with gzip.open(path,"wt") as stream:
            for r in rows:stream.write(json.dumps(r)+"\n")
    cfg=dict(cap=30000,warmup_updates=2)
    summary=dict(warmup_updates=2,total_updates=3,optimizer_updates=1)
    save(rows)
    assert audit_history(path,cfg,summary)["raw_rows"] == 4
    save(rows[:1]+rows[2:])
    with pytest.raises(ValueError):audit_history(path,cfg,summary)
    save(rows+[rows[-1]])
    with pytest.raises(ValueError,match="Duplicate"):audit_history(path,cfg,summary)
