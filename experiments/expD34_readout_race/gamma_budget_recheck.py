"""Independent CPU checks at saved GD states; no production interval is relabeled."""
import json
from pathlib import Path

import numpy as np

from .gamma_budget_analysis import case_key


def value_gradient(p, x, y):
    gamma, beta, w = p[:-1].reshape(3, -1)
    phi = np.tanh(x[:, None]*gamma+beta)
    residual = phi@w+p[-1]-y
    z = residual[:, None]*(1-phi*phi)*w
    g = np.r_[np.mean(z*x[:, None], axis=0), np.mean(z, axis=0),
              phi.T@residual/len(x), residual.mean()]
    return np.mean(residual*residual)/2, g


def local_step(p, x, y, eta, dtype):
    p, x, y, eta = (np.asarray(v, dtype=dtype) for v in (p, x, y, eta))
    loss, g = value_gradient(p, x, y)
    next_loss, _ = value_gradient(p-eta*g, x, y)
    g2 = g@g
    width = (len(p)-1)//3
    k = np.sqrt(2*loss)*max(-p[:width]@g[:width], 0)/g2 if g2 else 0.
    slack = loss-next_loss-eta*g2/2
    tolerance = 64*np.finfo(dtype).eps*max(loss, next_loss, eta*g2)
    return dict(K=float(k), loss=float(loss), gradient2=float(g2),
                decrease=float(loss-next_loss), slack=float(slack), tolerance=float(tolerance),
                resolved_positive=bool(slack > tolerance))


def select(rows):
    rows = [r for r in rows if r['optimizer'] == 'gd' and r['step'] == 200000 and r['restart'] == 30000]
    selected = [dict(row=r, kind='unknown') for r in rows if r['status'] == 'unresolved']
    for width, family in sorted({(r['width'], r['initialization']) for r in rows}):
        group = [r for r in rows if r['width'] == width and r['initialization'] == family and r['bound_valid']]
        if group:
            selected.append(dict(row=max(group, key=lambda r: r['ceiling_ratio']), kind='peak'))
    return selected


def recheck(root, requests):
    records = []
    for request in requests:
        row, kind = request['row'], request['kind']
        folder = Path(root)/f"W{int(row['width'])}_s{int(row['seed'])}"
        manifest = json.loads((folder/'manifest.json').read_text())
        index = next(i for i, c in enumerate(manifest['cases']) if case_key(c) == case_key(row))
        batch_size = manifest['batch_size']
        offset, local = index//batch_size*batch_size, index % batch_size
        with np.load(folder/f'batch_{offset:04d}'/'latest.npz') as f:
            state_key, step_key = ('unknown_p', 'first_unknown') if kind == 'unknown' else ('worst_p', 'k_step')
            p = f['state_'+state_key][local, 1]
            step = int(f['state_'+step_key][local, 1])
        if step < 0:
            continue
        with np.load(folder/'inputs.npz') as f:
            x, y = f['x'], f['y'][int(row['target_index'])]
        record = {k: row[k] for k in ('target', 'width', 'seed', 'initialization', 'eta')}
        record.update(kind=kind, state_step=step, production_status=row['status'],
                      production_interval_K=row['K'], longdouble_mantissa_bits=np.finfo(np.longdouble).nmant)
        for dtype, label in ((np.float64, 'float64'), (np.longdouble, 'extended')):
            record.update({label+'_'+k: v for k, v in local_step(p, x, y, row['eta'], dtype).items()})
        if kind == 'peak':
            record['relative_K_difference'] = abs(record['extended_K']-row['K'])/max(1., abs(row['K']))
        records.append(record)
    return records
