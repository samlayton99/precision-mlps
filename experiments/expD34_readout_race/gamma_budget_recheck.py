"""Independent CPU checks at saved states; no production interval is relabeled."""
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


def adam_energy_step(state, x, y, eta, dtype=np.float64):
    """One actual Adam step with the proposed lagged-metric kinetic energy.

    Saved count n means m/v are the buffers after n updates. The next update
    uses bias-correction age n+1. This is a local checkpoint diagnostic only.
    """
    p, previous_m, previous_v, g = (np.asarray(state[k], dtype=dtype) for k in ('p', 'm', 'v', 'g'))
    x, y, eta = (np.asarray(z, dtype=dtype) for z in (x, y, eta))
    n = int(state['count'])
    beta, beta2, epsilon = dtype(.9), dtype(.999), dtype(1e-8)
    loss, reference_g = value_gradient(p, x, y)
    m = beta*previous_m+dtype(.1)*g
    v = beta2*previous_v+dtype(.001)*g*g
    denominator = np.sqrt(v/(1-beta2**(n+1)))+epsilon
    diagonal = 1/((1-beta**(n+1))*denominator)
    direction = (m/(1-beta**(n+1)))/denominator
    previous_diagonal = (1/((1-beta**n)*(np.sqrt(previous_v/(1-beta2**n))+epsilon))
                         if n else np.ones_like(p))
    # D_{-1} is immaterial when the native initial momentum is zero.
    if n == 0 and np.any(previous_m != 0):
        raise ValueError('A nonzero initial buffer requires an explicit previous preconditioner')
    next_p = p-eta*direction
    width = (len(p)-1)//3
    gamma, bias, weights = next_p[:-1].reshape(3, -1)
    residual = np.tanh(x[:, None]*gamma+bias)@weights+next_p[-1]-y
    next_loss = np.mean(residual*residual)/2
    a = beta*eta/(2*(1-beta))
    kinetic = a*np.sum(previous_diagonal*previous_m**2)
    next_kinetic = a*np.sum(diagonal*m*m)
    energy, next_energy = loss+kinetic, next_loss+next_kinetic
    dissipation = eta*np.sum(diagonal*m*m)
    momentum_change = a*np.sum(diagonal*(m-previous_m)**2)
    remainder = next_loss-loss+eta*(g@direction)
    metric_change = a*np.sum((diagonal-previous_diagonal)*previous_m**2)
    decrease = energy-next_energy
    balance = dissipation+momentum_change-remainder-metric_change
    q = direction@direction
    radial = max(-(p[:width]@direction[:width]), dtype(0))
    scale = max(energy, next_energy, eta*q, abs(dissipation)+abs(momentum_change)+abs(remainder)+abs(metric_change))
    tolerance = 64*np.finfo(dtype).eps*scale
    stationary = not np.any(direction != 0)
    status = ('stationary' if stationary else 'unresolved' if q == 0 else
              'negative' if decrease < -tolerance else 'positive' if decrease > tolerance else 'unresolved')
    inner = g@direction
    loss_tolerance = 64*np.finfo(dtype).eps*max(loss, next_loss, eta*abs(inner))
    old_premise_failed = not stationary and (inner <= 0 or loss-next_loss-.5*eta*inner < -loss_tolerance)
    return dict(step=n, precision=np.dtype(dtype).name, energy_status=status,
        loss=float(loss), next_loss=float(next_loss), kinetic=float(kinetic), next_kinetic=float(next_kinetic),
        H=float(energy), next_H=float(next_energy), decrease=float(decrease), tolerance=float(tolerance),
        direction2=float(q), c_H=float(decrease/(eta*q)) if q else None,
        k_H=float(np.sqrt(2*energy)*radial/q) if q else None,
        dissipation=float(dissipation), momentum_change=float(momentum_change),
        loss_remainder=float(remainder), preconditioner_change=float(metric_change),
        identity_error=float(abs(decrease-balance)),
        relative_identity_error=float(abs(decrease-balance)/scale) if scale else 0.,
        relative_gradient_error=float(np.linalg.norm(g-reference_g)/max(dtype(1), np.linalg.norm(reference_g))),
        old_loss_premise_failed=bool(old_premise_failed))


def adam_energy_recheck(root, width, steps=(30000, 50000, 100000)):
    """Screen all seeds/targets/initializations at three saved interior steps."""
    records = []
    for path in sorted(Path(root).glob(f'W{width}_s*/manifest.json')):
        manifest = json.loads(path.read_text())
        with np.load(path.parent/'inputs.npz') as f:
            x, yy = f['x'], f['y']
        batch_size = manifest['batch_size']
        for offset in range(0, len(manifest['cases']), batch_size):
            cases = manifest['cases'][offset:offset+batch_size]
            for step in steps:
                checkpoint = path.parent/f'batch_{offset:04d}'/f'step_{step:07d}.npz'
                with np.load(checkpoint, allow_pickle=False) as f:
                    state = {k: f['state_'+k] for k in ('p', 'm', 'v', 'g', 'count')}
                for i, case in enumerate(cases):
                    local = {k: v[i] for k, v in state.items()}
                    if int(local['count']) != step:
                        raise ValueError('Checkpoint optimizer age does not match the requested step')
                    record = dict(**case, **adam_energy_step(local, x, yy[case['target_index']], case['eta']))
                    records.append(record)
            print(json.dumps(dict(energy_check=path.parent.name, batch=offset, states=len(records))), flush=True)
    # Independently increase arithmetic precision at the most negative and
    # smallest-positive sampled c_H of each initialization/learning-rate group.
    chosen = []
    for family, eta in sorted({(r['initialization'], r['eta']) for r in records}):
        group = [r for r in records if r['initialization'] == family and r['eta'] == eta and r['c_H'] is not None]
        for eligible in ([r for r in group if r['energy_status'] == 'negative'],
                         [r for r in group if r['energy_status'] == 'positive']):
            if not eligible:
                continue
            row = min(eligible, key=lambda r: r['c_H'])
            folder = Path(root)/f"W{width}_s{row['seed']}"
            manifest = json.loads((folder/'manifest.json').read_text())
            index = next(i for i, c in enumerate(manifest['cases']) if case_key(c) == case_key(row))
            batch = index//batch_size*batch_size
            with np.load(folder/f'batch_{batch:04d}'/f"step_{row['step']:07d}.npz") as f:
                state = {k: f['state_'+k][index-batch] for k in ('p', 'm', 'v', 'g', 'count')}
            with np.load(folder/'inputs.npz') as f:
                x, y = f['x'], f['y'][row['target_index']]
            chosen.append(dict(**{k: row[k] for k in ('target', 'initialization', 'seed', 'width', 'eta')},
                float64_status=row['energy_status'], mantissa_bits=np.finfo(np.longdouble).nmant,
                **adam_energy_step(state, x, y, eta, np.longdouble)))
    return dict(records=records, extended_rechecks=chosen)
