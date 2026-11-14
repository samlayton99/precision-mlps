"""Freeze disjoint assignments and estimate both actual study milestones."""
import argparse
import json
from pathlib import Path

import numpy as np

from .prepare import atomic_json


def schedule_seconds(task_count, workers, seconds_per_update, horizon, final=400000):
    availability = [0.] * workers
    milestones, finishes = [], []
    for _ in range(task_count):
        worker = min(range(workers), key=lambda i: availability[i])
        start = availability[worker]
        milestones.append(start+horizon*seconds_per_update)
        availability[worker] = start+final*seconds_per_update
        finishes.append(availability[worker])
    return max(milestones, default=0.), max(finishes, default=0.)


def assign(root):
    root = Path(root)
    validation = json.loads((root/'validation.json').read_text())
    assert validation['passed']
    manifest = json.loads((root/'manifest.json').read_text())
    assert len(manifest['runs']) == 288 and manifest['config']['seed'] == 0
    pilots = {b: json.loads((root/'pilots'/b/'pilot.json').read_text()) for b in ('modal', 'slurm')}
    workers = dict(modal=8, slurm=3)
    # Two full 16-run batches per group. Giving one to each backend covers every
    # rate/scale on both. Rotating target parity gives every target both backends
    # across its nine configurations. Compare this split to all 18-batch splits.
    rates = {b: p['median_seconds_per_case_update']*16 for b, p in pilots.items()}
    candidates = []
    for modal_count in range(1, 18):
        makespan = max(schedule_seconds(modal_count, 8, rates['modal'], 400000)[1],
                       schedule_seconds(18-modal_count, 3, rates['slurm'], 400000)[1])
        candidates.append(dict(modal_batches=modal_count, slurm_batches=18-modal_count,
                               estimated_seconds=makespan))
    chosen_makespan = next(r['estimated_seconds'] for r in candidates if r['modal_batches'] == 9)
    fastest = min(r['estimated_seconds'] for r in candidates)
    # For this measured deployment the balanced group split must be fastest;
    # do not silently turn a future different machine into a stale allocation.
    if chosen_makespan > fastest*(1+1e-12):
        raise RuntimeError('Measured throughput changed: rebalance complete configurations before launch')
    tasks = []
    for group in range(9):
        for backend in ('modal', 'slurm'):
            parity = 0 if backend == 'modal' else 1
            indices = [32*group+j for j in range(32) if (j+group) % 2 == parity]
            task_id = f'g{group}_{backend}'
            tasks.append(dict(task_id=task_id, task_index=len(tasks), backend=backend,
                              role='scientific', group=group, indices=indices))
            for index in indices:
                manifest['runs'][index].update(backend=backend, task_id=task_id, status='assigned')
    all_indices = [i for t in tasks for i in t['indices']]
    assert sorted(all_indices) == list(range(288)) and len(set(all_indices)) == 288
    predictions = {}
    for horizon in (200000, 400000):
        by_backend = {}
        for backend in workers:
            ready, finished = schedule_seconds(9, workers[backend], rates[backend], horizon)
            by_backend[backend] = dict(configurations=144, workers=workers[backend],
                                      aggregate_compute_seconds=9*horizon*rates[backend],
                                      all_snapshots_ready_seconds=ready,
                                      full_study_finished_seconds=finished)
        predictions[str(horizon)] = dict(backends=by_backend,
            all_snapshots_ready_seconds=max(v['all_snapshots_ready_seconds'] for v in by_backend.values()))
    result = dict(expected_unique_runs=288, seed=0, tasks=tasks, concurrency=workers,
                  measurement='Three 20k-update windows after 30k, actual audited runner including checkpoint I/O',
                  pilots=pilots, candidate_batch_splits=candidates, predicted_horizons=predictions,
                  limitations='Warm throughput projections; provisioning, queue delay, and growing checkpoint cost are additional.')
    atomic_json(root/'assignment.json', result)
    atomic_json(root/'manifest.json', manifest)
    atomic_json(root/'runtime_estimates.json', {k: v for k, v in result.items() if k != 'tasks'})
    print(json.dumps(dict(counts={b: 144 for b in workers}, predictions=predictions)), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    assign(args.root)
