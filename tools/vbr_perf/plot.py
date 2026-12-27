#!/usr/bin/env python3
"""Draw CPU samples and rigid-aligned trajectories for selected VBR runs."""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
sys.dont_write_bytecode = True
from evaluate import nearest, poses


def cpu(run):
    pid = (run / 'node.pid').read_text().strip()
    return np.array([float(row[7]) for line in (run / 'cpu.log').read_text().splitlines()
                     if len(row := line.split()) >= 15 and row[2] == pid])


def aligned(truth, run, transform):
    data = np.loadtxt(run / 'okvis2-final_trajectory.csv', delimiter=',',
                      skiprows=1, usecols=range(8))
    data = data[np.r_[np.diff(data[:, 0]) > 0, True]]
    stamps = data[:, 0] / 1.e9
    idx = nearest(stamps, truth[:, 0])
    valid = np.abs(stamps[idx] - truth[:, 0]) <= 1.e-6
    source = poses(data[idx[valid]], transform)[0]
    target = truth[valid, 1:4]
    a, b = source - source.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return a @ r + target.mean(0), np.linalg.norm(a @ r - b, axis=1), truth[valid, 0] - truth[0, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--vio', default='vio_exact')
    parser.add_argument('--fusion', default='fusion_graph')
    args = parser.parse_args()
    root = args.folder
    calibration = Path(__file__).resolve().parents[2] / 'config/vbr/okvis2-lidar-driving.yaml'
    sl = re.search(r'T_SL:\s*\[([^\]]+)\]', calibration.read_text()).group(1)
    transform = np.fromstring(sl, sep=',').reshape(4, 4)
    truth = np.loadtxt(root / 'campus_train0_gt.txt')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Noto Sans CJK JP',
                          'DejaVu Sans'], 'axes.spines.top': False, 'axes.spines.right': False,
                          'axes.edgecolor': '#a9b5c2', 'text.color': '#1b3050',
                          'axes.labelcolor': '#1b3050', 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    fig.suptitle('VBR campus_train0   /   1× ROS 2 回放', x=.025, ha='left', size=18, weight='bold')
    path, err = axes[1]
    path.plot(*truth[:, 1:3].T, color='#22334b', label='VBR 真值', lw=2.3)
    for ax, name, title, baseline, color in zip(
            axes[0], [args.vio, args.fusion], ['单目 VIO', 'LiDAR 完整图融合' if args.fusion == 'fusion_graph' else '单目 VIO + LiDAR'],
            ['ref_vio', 'ref_fusion'], ['#007a80', '#ce5b23']):
        reference = '紧耦合（发散）' if baseline == 'ref_fusion' and args.fusion == 'fusion_graph' else '原配置'
        for r, label, c in [(baseline, reference, '#8392a6'), (name, '优化配置', color)]:
            if r == baseline and not (root / r).is_dir():
                continue
            samples = cpu(root / r)
            ax.plot(samples, color=c, label=f'{label}  {samples.mean():.1f}%', lw=1.)
        ax.axhline(150, ls='--', color='#a0213c', lw=1.2, label='150% 上限')
        ax.set(title=title + '   /   节点 CPU', ylabel='CPU (%)', xlabel='采样时间 (s)',
               xlim=(0, max(608, len(samples))), ylim=(0, max(290, 1.22*ax.dataLim.ymax)))
        ax.legend(loc='upper left', ncol=3, fontsize=9, frameon=False)
        xyz, error, seconds = aligned(truth, root / name, transform)
        if np.max(error) < 100:
            path.plot(*xyz[:, :2].T, color=color, label=title, lw=1., alpha=.92)
            err.plot(seconds, error, color=color, lw=1.1, label=title)
        else:
            print('Trajectory diverged, excluded from path and error panels:', name)
    path.set_aspect('equal', adjustable='datalim')
    path.set(title='优化轨迹   /   刚体对齐，固定尺度', xlabel='X (m)', ylabel='Y (m)')
    err.set(title='优化轨迹   /   三维位置误差', xlabel='数据时间 (s)', ylabel='位置误差 (m)')
    for ax in axes[1]:
        ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.grid(color='#d8e1e9', alpha=.55, lw=.6)
    fig.savefig(root / 'campus.png', dpi=165)


if __name__ == '__main__':
    main()
