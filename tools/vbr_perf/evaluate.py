#!/usr/bin/env python3
"""Compare OKVIS trajectories on the same official VBR epochs. Requires numpy and scipy."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def nearest(t, query):
    right = np.clip(np.searchsorted(t, query), 1, len(t) - 1)
    return right - (np.abs(t[right - 1] - query) <= np.abs(t[right] - query))


def stats(x):
    return dict(mean=float(np.mean(x)), p95=float(np.percentile(x, 95)), count=len(x))


def resources(folder):
    cpu = defaultdict(list)
    rss, cpu_by_epoch = [], defaultdict(dict)
    pid = (folder / 'node.pid').read_text().strip()
    for line in (folder / 'cpu.log').read_text().splitlines():
        row = line.split()
        if len(row) >= 15 and row[0].isdigit():
            cpu[row[2]].append(float(row[7]))
            cpu_by_epoch[row[0]][row[2]] = float(row[7])
            if pid == row[2]:
                rss.append(float(row[12]) / 1024.)
    player = (folder / 'player.pid').read_text().strip()
    gpu = np.loadtxt(folder / 'gpu.csv', delimiter=',', usecols=(1, 2, 3), ndmin=2)
    timings, status = defaultdict(list), Counter()
    lidar, callbacks, submaps = {}, {}, {}
    lost = 0
    features = set()
    root = dict(fallbacks=0, marginalization_seen=False, realtime_log_samples=0,
                max_gpu_observations=0, global_solves=[])
    with (folder / 'node.log').open(errors='replace') as log:
        for line in log:
            if 'Root BA fallback' in line:
                root['fallbacks'] += 1
            if 'Root marginalization:' in line:
                root['marginalization_seen'] = True
            if 'Root BA' in line and 'gpu_obs=' in line:
                match = re.search(r'gpu_obs=(\d+)', line)
                if match:
                    root['max_gpu_observations'] = max(root['max_gpu_observations'], int(match[1]))
                if 'Realtime' in line:
                    # The backend samples a diagnostic every 50 calls.
                    root['realtime_log_samples'] += 1
                if 'Global Root BA' in line or 'Root BA global' in line:
                    root['global_solves'].append(line.split('] ', 1)[-1].strip())
            if '3d2d tracking lost' in line:
                lost += 1
            if 'LiDAR callback' in line:
                m = re.search(r'received (\d+), processed (\d+), dropped scans (\d+)', line)
                if m:
                    callbacks = dict(received=int(m[1]), processed=int(m[2]), dropped=int(m[3]),
                                     final='callback final' in line)
            if 'LiDAR mapping input' in line:
                lidar = dict(re.findall(r'(\w+)=(\d+)\b', line))
            if line.startswith('9.'):
                # Cumulative wall timers are printed on submap transitions.
                m = re.match(r'(9\.[\d.]+ .+?)\s+(\d+)\s+(\d+):(\d+):([\d.]+)', line)
                if m:
                    submaps[m[1]] = dict(count=int(m[2]), seconds=3600*int(m[3])+60*int(m[4])+float(m[5]))
            if '[FrameTiming]' not in line:
                continue
            fields = dict(w.split('=', 1) for w in line.split() if '=' in w)
            phase = fields.get('phase')
            if phase == 'features':
                features.add(fields['timestamp_ns'])
            if phase in ('frontend', 'backend'):
                status[phase + '_' + fields.get('status', 'unknown')] += 1
            if phase != 'total':
                for key, value in fields.items():
                    if key.endswith('_ms'):
                        timings[key].append(float(value))
    combined = [row[pid] + row[player] for row in cpu_by_epoch.values() if pid in row and player in row]
    frame_ms = np.asarray(timings['total_ms'])
    return dict(root_ba=root, peak_cpu=max(cpu[pid]), combined_cpu=stats(combined), lost_warnings=lost,
                frame_over_50ms_pct=100*np.mean(frame_ms > 50.) if frame_ms.size else None,
                last_submap_timers=submaps,
                camera_stamps=len(features), lidar_callbacks=callbacks, cpu=stats(cpu[pid]), player=stats(cpu[player]), rss_max_mib=max(rss),
                over150_pct=100 * np.mean(np.array(cpu[pid]) > 150), gpu=stats(gpu[:, 0]),
                gpu_mem_max_mib=float(gpu[:, 1].max()), gpu_watts=stats(gpu[:, 2]),
                timing={k: stats(v) for k, v in sorted(timings.items())}, status=status,
                thread_cpu_pct={k[:-7]: sum(v) / (10 * len(rss)) for k, v in timings.items()
                                if k.endswith('_cpu_ms')}, last_lidar_sample=lidar)


def poses(data, extrinsic):
    r = Rotation.from_quat(data[:, 4:8])
    return (data[:, 1:4] + r.apply(extrinsic[:3, 3]),
            r * Rotation.from_matrix(extrinsic[:3, :3]))


def errors(t, ref, est):
    target, q = ref
    source, r = est
    a, b = source - source.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    ate = np.linalg.norm(a @ rot - b, axis=1)
    j = nearest(t, t + 1.)
    i = np.flatnonzero(np.abs(t[j] - t - 1.) < .005)
    j = j[i]
    if not len(i):
        raise ValueError('no valid one-second RPE intervals')
    pred = r[i].inv().apply(source[j] - source[i])
    gt = q[i].inv().apply(target[j] - target[i])
    err_rot = (q[i].inv() * q[j]).inv() * (r[i].inv() * r[j])
    return dict(matches=len(t), start_s=t[0], end_s=t[-1],
                max_gap_s=np.max(np.diff(t)), ate_rmse_m=np.sqrt(np.mean(ate**2)),
                ate_p95_m=np.percentile(ate, 95), intervals=len(i),
                rpe_1s_rmse_m=np.sqrt(np.mean(np.sum((pred - gt)**2, axis=1))),
                rpe_1s_rmse_deg=np.degrees(np.sqrt(np.mean(err_rot.magnitude()**2))),
                distance_m=np.linalg.norm(np.diff(source, axis=0), axis=1).sum(),
                ref_distance_m=np.linalg.norm(np.diff(target, axis=0), axis=1).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unverified-exit", action="store_true")
    parser.add_argument('truth', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--calibration', type=Path, default=Path(__file__).resolve().parents[2]
                        / 'config/vbr/okvis2-lidar-driving.yaml')
    args = parser.parse_args()
    sl = re.search(r'T_SL:\s*\[([^\]]+)\]', args.calibration.read_text()).group(1)
    extrinsic = np.fromstring(sl, sep=',').reshape((4, 4))
    truth = np.loadtxt(args.truth)
    t = truth[:, 0]
    if not np.all(np.diff(t) > 0):
        raise ValueError('non-monotonic ground truth')
    output, trajectories = {}, {}
    common = np.ones(len(t), dtype=bool)
    for folder in args.runs:
        log = (folder / 'run.txt').read_text()
        if 'playback finished' not in log or ('node failed' in log and not args.allow_unverified_exit):
            raise ValueError(f'incomplete run {folder}')
        data = np.loadtxt(folder / 'okvis2-final_trajectory.csv', delimiter=',',
                          skiprows=1, usecols=range(8))
        if data.ndim != 2 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) < 0):
            raise ValueError(f'invalid trajectory {folder}')
        # Keep the final state for each repeated sensor timestamp.
        unique = data[np.r_[np.diff(data[:, 0]) > 0, True]]
        stamps = unique[:, 0] * 1e-9
        idx = nearest(stamps, t)
        valid = np.abs(stamps[idx] - t) <= 1.e-6
        common &= valid
        trajectories[folder] = unique[idx]
        output[folder.name] = dict(exit_verified='node failed' not in log, rows=len(data), unique=len(unique), truth=len(t),
            matched=errors(t[valid], poses(truth[valid], np.eye(4)), poses(unique[idx[valid]], extrinsic)),
            **resources(folder))
    for folder, trajectory in trajectories.items():
        output[folder.name]['common'] = errors(t[common], poses(truth[common], np.eye(4)),
                                                poses(trajectory[common], extrinsic))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
