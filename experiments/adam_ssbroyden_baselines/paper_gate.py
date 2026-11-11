"""Allocated-GPU FP64 shape and checkpoint checks at the sweep endpoints."""
import argparse
from pathlib import Path
import tempfile

import jax
import numpy as np

from .campaign_run import configuration, components
from .paper_study import METHODS, recipes, spec
from .run import problem, save_tree, load_tree, source_record, write_json
from .stable_pairs import make_pairing


def run(root):
    jax.config.update("jax_enable_x64",True)
    assert len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu"
    checks=[]
    with tempfile.TemporaryDirectory() as tmp:
        for width in (8,1024):
            for method in METHODS:
                recipe=next(r for r in recipes() if r["method"]==method)
                cfg=configuration(dict(spec(recipe,"sine",width,10,"gate"),warmup_updates=0))
                p,_,x,_=problem("sine",width,10,4096,"lecun_normal")
                assert p.dtype == np.float64 and p.size == 3*width+1
                bundle,step,evaluate,decode,*_=components(p,cfg,make_pairing(p,x))
                first,_=step(bundle,3)
                save_tree(Path(tmp)/"state.npz",first)
                restored=load_tree(Path(tmp)/"state.npz",bundle)
                actual=step(restored,2);expected=step(first,2)
                for a,b in zip(jax.tree.leaves(actual),jax.tree.leaves(expected)):
                    np.testing.assert_array_equal(a,b)
                final=actual[0]
                assert int(final[0]["steps"]) > 0
                metrics={k:float(v) for k,v in evaluate(decode(final[2]["best_x"])).items()}
                assert all(np.isfinite(v) for v in metrics.values())
                checks.append(dict(width=width,method=method,updates=int(final[0]["steps"]),metrics=metrics))
                print(method,width,"verified",flush=True)
                jax.clear_caches()
    write_json(root/"gate.json",dict(verified=True,device=jax.devices()[0].device_kind,
        source=source_record(),checks=checks,scope="Software verification, not training evidence"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,required=True)
    run(parser.parse_args().root)
