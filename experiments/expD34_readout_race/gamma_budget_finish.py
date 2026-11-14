"""Materialize final numerical artifacts; never generate scientific report prose."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from . import gamma_budget_analysis as analysis
from .gamma_budget_run import atomic_json


def finish(root, expected):
    root = Path(root)
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    summary = dict(created_unix=time.time(), sections={},
        analysis_sha256=hashlib.sha256(Path(analysis.__file__).read_bytes()).hexdigest())
    evidence = {}
    for section, count in expected.items():
        rows, progress = analysis.collect(root/section)
        evidence[section] = rows
        folder = output/section
        folder.mkdir(exist_ok=True)
        analysis.write_csv(folder/'intervals.csv', rows)
        analysis.write_csv(folder/'group_summary.csv', analysis.statistics(rows))
        atomic_json(folder/'progress.json', progress)
        horizon = 1000000 if section.startswith('long_') else 200000
        analysis.plot(rows, folder, horizon=horizon)
        horizons = {}
        for step in sorted({r['step'] for r in rows}):
            for restart in (0, 30000):
                selected = [r for r in rows if r['step'] == step and r['restart'] == restart]
                valid = [r for r in selected if r['bound_valid']]
                item = dict(available=len(selected), expected=count,
                    statuses=dict(Counter(r['status'] for r in selected)),
                    valid_constant_below_quill=sum(r['ceiling_ratio'] < 1 for r in valid),
                    valid_loss_budget_below_quill=sum(r['loss_budget_ratio'] < 1 for r in valid))
                for field in ('ceiling_ratio', 'loss_budget_ratio', 'K', 'C'):
                    item[field+'_quantiles'] = np.quantile([r[field] for r in valid], [0, .5, .9, 1]).tolist() if valid else None
                item['observed_max_gamma_ratio'] = max((r['max_gamma_ratio'] for r in selected), default=None)
                item['largest_maximum_minus_loss_bound'] = max((r['max_gamma']-r['endpoint_bound'] for r in valid), default=None)
                horizons[f'{restart}_{step}'] = item
        summary['sections'][section] = dict(expected_cases=count, requested_horizon=horizon, intervals=horizons)
    for prefix in ('', 'long_'):
        horizon = 1000000 if prefix else 200000
        analysis.paired_comparison(evidence[prefix+'adam'], evidence[prefix+'gd'],
            output/(prefix+'adam'), horizon=horizon)
    for optimizer in ('gd', 'adam'):
        analysis.paired_comparison(evidence['grid_'+optimizer], evidence[optimizer],
            output/('grid_'+optimizer), grid=True)
    summary['ledgers'] = {name: json.loads((root/f'ledger_{name}.json').read_text())
                          for name in ('gd', 'adam', 'extensions') if (root/f'ledger_{name}.json').exists()}
    atomic_json(output/'summary.json', summary)
    archive = root/'numerical_artifacts.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
        for file in sorted(output.rglob('*')):
            if file.is_file():
                zipped.write(file, file.relative_to(output))
    return summary, archive
