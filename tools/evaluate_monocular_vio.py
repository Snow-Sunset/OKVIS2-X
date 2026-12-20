#!/usr/bin/env python3
"""Compare OKVIS CSV trajectories at common times against a TUM reference, without scale fitting."""
import argparse
from pathlib import Path

import numpy as np


def trajectory(path, reference_origin=None):
    columns = range(4 if reference_origin is None else 8)
    rows = np.loadtxt(path, delimiter=",", skiprows=1, usecols=columns, ndmin=2)
    rows[:, 0] *= 1e-9
    if len(rows) < 3 or not np.isfinite(rows).all() or (np.diff(rows[:, 0]) <= 0).any():
        raise ValueError(f"Invalid, duplicate or unsorted OKVIS samples in {path}")
    if reference_origin is not None:
        from scipy.spatial.transform import Rotation
        # The CSV contains T_WS. VBR ground truth tracks the LiDAR origin.
        rows[:, 1:4] += Rotation.from_quat(rows[:, 4:8]).apply(reference_origin)
    return rows[:, :4]


def align_se3(points, reference):
    """Least squares rigid alignment. Disallow reflections and do not rescale."""
    p = points - points.mean(axis=0)
    q = reference - reference.mean(axis=0)
    u, _, vt = np.linalg.svd(p.T @ q)
    u[:, -1] *= np.linalg.det(u @ vt)
    return p @ u @ vt - q


def displacement_intervals(stamps, duration=1.):
    """Find fixed-duration pairs without bridging holes in the matched samples."""
    starts = np.arange(len(stamps))
    ends = np.searchsorted(stamps, stamps + duration)
    ends = np.minimum(ends, len(stamps) - 1)
    earlier = np.maximum(ends - 1, 0)
    ends = np.where(np.abs(stamps[earlier] - stamps - duration) < np.abs(stamps[ends] - stamps - duration),
                    earlier, ends)
    segment = np.r_[0, np.cumsum(np.diff(stamps) > .25)]
    valid = (np.abs(stamps[ends] - stamps - duration) <= .05) & (segment[ends] == segment)
    return starts[valid], ends[valid]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="TUM file (seconds, x, y, z, ...)")
    parser.add_argument("trajectories", type=Path, nargs="+", help="OKVIS CSVs (nanosecond timestamps)")
    parser.add_argument("--tolerance", type=float, default=.02, help="Nearest reference tolerance in seconds")
    parser.add_argument("--vbr-calibration", type=Path,
                        help="Original VBR OKVIS YAML with lidar.T_SL, for LiDAR-frame truth only")
    parser.add_argument("--seconds", type=float, help="Only analyse the initial N seconds")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Group consecutive CSVs into equal-sized batches for median/range")
    args = parser.parse_args()
    if args.repeats < 1 or len(args.trajectories) % args.repeats:
        parser.error("Provide a multiple of --repeats CSVs, grouped by configuration")
    ref = np.loadtxt(args.reference, usecols=(0, 1, 2, 3), ndmin=2)
    ref = ref[np.isfinite(ref).all(axis=1)]
    if len(ref) < 3:
        parser.error("Insufficient valid reference samples")
    ref = ref[np.argsort(ref[:, 0])]
    reference_origin = None
    if args.vbr_calibration:
        import yaml
        content = args.vbr_calibration.read_text()
        if content.startswith("%YAML:"):
            content = content.partition("\n")[2]
        calibration = yaml.safe_load(content)
        transform = np.asarray(calibration.get("lidar", {}).get("T_SL", []), dtype=float)
        if transform.size != 16 or not np.isfinite(transform).all():
            parser.error("Expected a 4x4 lidar.T_SL in the original multi-sensor configuration")
        reference_origin = transform.reshape(4, 4)[:3, 3]
    runs = [trajectory(path, reference_origin) for path in args.trajectories]
    times = runs[0][:, 0]
    for run in runs[1:]:
        times = np.intersect1d(times, run[:, 0])
    if args.seconds and times.size:
        times = times[times - times[0] <= args.seconds]
    pos = np.clip(np.searchsorted(ref[:, 0], times), 1, len(ref) - 1)
    pos -= np.abs(times - ref[pos - 1, 0]) < np.abs(times - ref[pos, 0])
    valid = np.abs(ref[pos, 0] - times) <= args.tolerance
    if valid.sum() < 3:
        parser.error("Fewer than three shared, time-matched samples")
    target = ref[pos[valid], 1:4]
    starts, ends = displacement_intervals(times[valid])
    ref_dist = np.linalg.norm(target[ends] - target[starts], axis=1)
    # A short-baseline ratio becomes unstable near a stop. Measure scale on
    # longer, moving segments only. Keep the same subset for all trajectories.
    a, b = displacement_intervals(times[valid], 10.)
    reference_length = np.linalg.norm(target[b] - target[a], axis=1)
    moving = reference_length >= 10.
    a, b, reference_length = a[moving], b[moving], reference_length[moving]
    print(f"Common frames {len(times)}, matched {len(target)}, "
          f"largest reference gap {np.diff(ref[:, 0]).max():.2f} s, "
          f"1 s intervals {len(starts)}, moving 10 s intervals {len(a)}")
    group = []
    for path, run in zip(args.trajectories, runs):
        xyz = run[np.searchsorted(run[:, 0], times), 1:4]
        error = align_se3(xyz[valid], target)
        rmse = np.sqrt(np.mean(np.sum(error ** 2, axis=1)))
        length = np.linalg.norm(np.diff(xyz[valid], axis=0), axis=1).sum()
        row = [rmse]
        extra = ""
        if len(starts):
            matched = xyz[valid]
            dist = np.linalg.norm(matched[ends] - matched[starts], axis=1)
            row.append(np.median(np.abs(dist - ref_dist)))
            extra = f"    median 1 s displacement magnitude error {row[1]:.3f} m"
        if len(a):
            matched = xyz[valid]
            ratios = np.linalg.norm(matched[b] - matched[a], axis=1) / reference_length
            ratio_error = 100. * np.median(np.abs(ratios - 1.))
            row.append(ratio_error)
            extra += f"    median absolute 10 s displacement ratio error {ratio_error:.2f}%"
        print(f"{path}    position RMSE {rmse:.2f} m    shared trajectory length {length:.2f} m{extra}")
        group.append(row)
        if len(group) == args.repeats:
            if args.repeats > 1:
                labels = [("position RMSE", "m")]
                if len(starts):
                    labels.append(("1 s error", "m"))
                if len(a):
                    labels.append(("10 s ratio error", "%"))
                for (label, unit), values in zip(labels, np.array(group).T):
                    print(f"  {label} median {np.median(values):.3f} {unit} "
                          f"[{values.min():.3f}, {values.max():.3f}]")
            group.clear()


if __name__ == "__main__":
    main()
