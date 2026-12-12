#!/usr/bin/env python3
"""X10 layer-2 check: compare FireSim/dpvo_runner trajectories against the spread of
repeated Python DPVO runs on the same 16-frame EuRoC window.

The Python DPVO golden is not bit-reproducible on GPU (custom CUDA kernels in
correlation and BA accumulate with atomicAdd, and the error grows through the
initialization iterations and keyframe decisions). Instead of one golden, run the
Python tracker N times on identical inputs and treat the N trajectories as the
reference distribution. An actual run passes when it is no further from the
Python runs than the Python runs are from each other, and its ATE lies inside
the Python ATE range.

Numpy only (scipy not needed), so it runs on the FireSim host without torch.

Inputs
  --python-runs DIR...    golden directories (golden/manifest.txt format:
                          "name dtype dims...", data in <name>.bin)
  --actual DIR...         dpvo_runner validation dumps (manifest.txt format:
                          "name dtype data_file offset_bytes byte_count dims...")
  --actual-golden DIR...  actual runs given in the golden format (e.g. a Python run,
                          to test the comparison path)
  --metadata FILE         metadata.json of the reference run; source_frame_names
                          gives the ns timestamp of every input frame
  --groundtruth FILE      EuRoC GT: timestamp[ns] x y z qw qx qy qz
  --out FILE              JSON report

Conventions
  Poses are DPVO's terminate() output: camera-to-world, one row per input frame,
  [tx ty tz qx qy qz qw].
  ATE: GT positions are linearly interpolated at the image timestamps (GT is
  200 Hz, images 20 Hz), then the estimated positions are aligned to GT with a
  Sim(3) Umeyama fit (rotation, translation and scale, as DPVO is monocular),
  and the RMSE of the residual positions is reported in metres. The EuRoC GT is
  the body (IMU) frame; the camera-IMU lever arm is not applied (as in the usual
  evo-based EuRoC evaluation).
  Direct (unaligned) difference between two trajectories: the largest per-frame
  translation distance (m) and the largest absolute quaternion component
  difference, with q and -q treated as the same rotation.
  Points: golden_points rows are compared index by index, which is only
  meaningful when both runs kept the same keyframes; pairs with different
  keyframe sets (golden_active_tstamps) or point counts are skipped and counted.
  Only point pairs with both |p| < --near-thresh (default 100) enter the
  distance statistics; the rest are reported as far points.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

POSE_NAMES = ("poses", "golden_poses")
POINT_NAMES = ("points", "golden_points")
TSTAMP_NAMES = ("active_tstamps", "golden_active_tstamps")


# --------------------------------------------------------------------------- readers

def read_golden_dir(path: Path) -> dict[str, np.ndarray]:
    """golden/manifest.txt: name dtype dims... ; data in <name>.bin."""
    path = Path(path)
    tensors = {}
    for line in (path / "manifest.txt").read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#") or len(fields) < 2:
            continue
        name, dtype, dims = fields[0], fields[1], [int(v) for v in fields[2:]]
        data = np.fromfile(path / f"{name}.bin", dtype=np.dtype(dtype))
        tensors[name] = data.reshape(dims) if dims else data
    return tensors


def read_actual_dir(path: Path) -> dict[str, np.ndarray]:
    """manifest.txt: name dtype data_file offset_bytes byte_count dims..."""
    path = Path(path)
    tensors = {}
    blobs: dict[str, bytes] = {}
    for line in (path / "manifest.txt").read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) < 5:
            raise ValueError(f"{path}/manifest.txt: malformed line {line!r}")
        name, dtype, data_file = fields[0], np.dtype(fields[1]), fields[2]
        offset, nbytes = int(fields[3]), int(fields[4])
        dims = [int(v) for v in fields[5:]]
        if data_file not in blobs:
            blobs[data_file] = (path / data_file).read_bytes()
        blob = blobs[data_file]
        if offset + nbytes > len(blob):
            raise ValueError(f"{path}: {name} [{offset}, {offset + nbytes}) exceeds {data_file} ({len(blob)} bytes)")
        data = np.frombuffer(blob, dtype=dtype, count=nbytes // dtype.itemsize, offset=offset).copy()
        expected = int(np.prod(dims)) if dims else data.size
        if data.size != expected:
            raise ValueError(f"{path}: {name} has {data.size} elements, dims {dims} need {expected}")
        tensors[name] = data.reshape(dims) if dims else data
    return tensors


def pick(tensors: dict[str, np.ndarray], names: tuple[str, ...], required: bool = True) -> np.ndarray | None:
    for name in names:
        if name in tensors:
            return tensors[name]
    if required:
        raise KeyError(f"none of {names} found (have: {sorted(tensors)})")
    return None


class Run:
    def __init__(self, label: str, tensors: dict[str, np.ndarray]) -> None:
        self.label = label
        self.poses = np.asarray(pick(tensors, POSE_NAMES), dtype=np.float64).reshape(-1, 7)
        points = pick(tensors, POINT_NAMES, required=False)
        self.points = None if points is None else np.asarray(points, dtype=np.float64).reshape(-1, 3)
        tst = pick(tensors, TSTAMP_NAMES, required=False)
        self.active_tstamps = None if tst is None else [int(v) for v in np.asarray(tst).reshape(-1)]


# --------------------------------------------------------------------------- geometry

def load_groundtruth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, comments="#", delimiter=None, dtype=np.float64)
    tstamps = np.array([int(round(v)) for v in data[:, 0]], dtype=np.int64)
    return tstamps, data[:, 1:4]


def interpolate_positions(gt_t: np.ndarray, gt_p: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    if query_t.min() < gt_t[0] or query_t.max() > gt_t[-1]:
        raise ValueError("image timestamps fall outside the ground-truth time range")
    # Interpolate in float seconds relative to the first GT sample (ns values exceed float64 precision).
    t0 = gt_t[0]
    gx = (gt_t - t0).astype(np.float64) * 1e-9
    qx = (query_t - t0).astype(np.float64) * 1e-9
    return np.stack([np.interp(qx, gx, gt_p[:, k]) for k in range(3)], axis=1)


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (s, R, t) minimising ||dst - (s R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def ate(est_xyz: np.ndarray, gt_xyz: np.ndarray) -> dict[str, float]:
    s, R, t = umeyama_sim3(est_xyz, gt_xyz)
    aligned = (s * (R @ est_xyz.T)).T + t
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    return {"ate_rmse_m": float(np.sqrt((err ** 2).mean())), "ate_max_m": float(err.max()), "sim3_scale": s}


def pose_diff(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.shape != b.shape:
        raise ValueError(f"pose shapes differ: {a.shape} vs {b.shape}")
    trans = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    qa, qb = a[:, 3:], b[:, 3:]
    qd = np.minimum(np.abs(qa - qb).max(axis=1), np.abs(qa + qb).max(axis=1))
    return {"max_trans_m": float(trans.max()), "max_quat_abs": float(qd.max())}


def point_diff(a: Run, b: Run, near: float) -> dict[str, Any] | None:
    """Per-point distances between index-matched points, or None when not comparable."""
    if a.points is None or b.points is None or a.points.shape != b.points.shape:
        return None
    if a.active_tstamps is not None and b.active_tstamps is not None and a.active_tstamps != b.active_tstamps:
        return None
    na, nb = np.linalg.norm(a.points, axis=1), np.linalg.norm(b.points, axis=1)
    near_mask = (na < near) & (nb < near)
    dist = np.linalg.norm(a.points - b.points, axis=1)[near_mask]
    return {
        "points": int(len(na)),
        "near_pairs": int(near_mask.sum()),
        "far_pairs": int((~near_mask).sum()),
        "near_dist_median_m": float(np.median(dist)) if dist.size else None,
        "near_dist_max_m": float(dist.max()) if dist.size else None,
        "near_dist_all": dist,
    }


def summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0}


def point_summary(diffs: list[dict[str, Any] | None]) -> dict[str, Any]:
    usable = [d for d in diffs if d is not None]
    all_d = np.concatenate([d["near_dist_all"] for d in usable]) if usable else np.zeros(0)
    return {
        "pairs_compared": len(usable),
        "pairs_skipped_different_keyframes_or_counts": len(diffs) - len(usable),
        "near_point_distance_m": summary(all_d.tolist()),
        "per_pair_max_near_distance_m": summary([d["near_dist_max_m"] for d in usable if d["near_dist_max_m"] is not None]),
        "far_pairs_per_comparison": summary([float(d["far_pairs"]) for d in usable]),
    }


# --------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--python-runs", nargs="+", type=Path, required=True)
    p.add_argument("--actual", nargs="*", type=Path, default=[])
    p.add_argument("--actual-golden", nargs="*", type=Path, default=[])
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--groundtruth", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--near-thresh", type=float, default=100.0,
                   help="Points with |p| >= this (in either run) are counted as far points, not compared.")
    return p.parse_args()


def run_label(path: Path) -> str:
    parts = [x for x in Path(path).resolve().parts if x not in ("golden",)]
    return "/".join(parts[-2:])


def main() -> int:
    args = parse_args()
    if len(args.python_runs) < 2:
        print("[ERROR] need at least two --python-runs", file=sys.stderr)
        return 2

    meta = json.loads(args.metadata.read_text())
    frame_t = np.array([int(Path(n).stem) for n in meta["source_frame_names"]], dtype=np.int64)
    gt_t, gt_p = load_groundtruth(args.groundtruth)
    gt_xyz = interpolate_positions(gt_t, gt_p, frame_t)

    py = [Run(run_label(d), read_golden_dir(d)) for d in args.python_runs]
    actual = [Run(run_label(d), read_actual_dir(d)) for d in args.actual]
    actual += [Run(run_label(d), read_golden_dir(d)) for d in args.actual_golden]

    for r in py + actual:
        if len(r.poses) != len(frame_t):
            raise ValueError(f"{r.label}: {len(r.poses)} poses but metadata lists {len(frame_t)} frames")

    def run_ate(r: Run) -> dict[str, float]:
        return ate(r.poses[:, :3], gt_xyz)

    py_ate = {r.label: run_ate(r) for r in py}
    pairs = list(itertools.combinations(range(len(py)), 2))
    pair_pose = [pose_diff(py[i].poses, py[j].poses) for i, j in pairs]
    pair_pts = [point_diff(py[i], py[j], args.near_thresh) for i, j in pairs]
    keyframe_sets: dict[str, list[str]] = {}
    for r in py:
        keyframe_sets.setdefault(str(r.active_tstamps), []).append(r.label)

    ate_vals = [v["ate_rmse_m"] for v in py_ate.values()]
    ate_sum = summary(ate_vals)
    trans_max = max(d["max_trans_m"] for d in pair_pose)
    quat_max = max(d["max_quat_abs"] for d in pair_pose)

    report: dict[str, Any] = {
        "conventions": {
            "poses": "camera-to-world [tx ty tz qx qy qz qw], one row per input frame",
            "ate": "GT positions linearly interpolated at image timestamps; Sim(3) Umeyama alignment; RMSE (m); "
                   "no camera-IMU lever arm",
            "direct_diff": "unaligned; max per-frame translation distance (m) and max |quat component| "
                           "difference with q ~ -q",
            "points": f"index-matched, only when keyframe sets and counts match; |p| < {args.near_thresh} in both runs",
        },
        "frames": len(frame_t),
        "python": {
            "runs": [r.label for r in py],
            "keyframe_sets": [{"active_tstamps": k, "runs": v} for k, v in keyframe_sets.items()],
            "pairs": len(pairs),
            "pairwise_max_trans_m": summary([d["max_trans_m"] for d in pair_pose]),
            "pairwise_max_quat_abs": summary([d["max_quat_abs"] for d in pair_pose]),
            "ate_rmse_m": ate_sum,
            "ate_per_run": py_ate,
            "points": point_summary(pair_pts),
            "far_points_per_run": {r.label: int((np.linalg.norm(r.points, axis=1) >= args.near_thresh).sum())
                                   for r in py if r.points is not None},
        },
        "actual": [],
    }

    for a in actual:
        diffs = [pose_diff(a.poses, r.poses) for r in py]
        pts = [point_diff(a, r, args.near_thresh) for r in py]
        a_ate = run_ate(a)
        med_t = float(np.median([d["max_trans_m"] for d in diffs]))
        med_q = float(np.median([d["max_quat_abs"] for d in diffs]))
        lo3, hi3 = ate_sum["mean"] - 3 * ate_sum["std"], ate_sum["mean"] + 3 * ate_sum["std"]
        checks = {
            "median_trans_diff_le_python_pairwise_max": med_t <= trans_max,
            "median_quat_diff_le_python_pairwise_max": med_q <= quat_max,
            "ate_within_python_min_max": ate_sum["min"] <= a_ate["ate_rmse_m"] <= ate_sum["max"],
            "ate_within_python_mean_3std": lo3 <= a_ate["ate_rmse_m"] <= hi3,
        }
        report["actual"].append({
            "label": a.label,
            "keyframes": a.active_tstamps,
            "vs_python_max_trans_m": summary([d["max_trans_m"] for d in diffs]),
            "vs_python_max_quat_abs": summary([d["max_quat_abs"] for d in diffs]),
            "ate": a_ate,
            "points": point_summary(pts),
            "far_points": None if a.points is None else int((np.linalg.norm(a.points, axis=1) >= args.near_thresh).sum()),
            "thresholds": {"python_pairwise_max_trans_m": trans_max, "python_pairwise_max_quat_abs": quat_max,
                           "python_ate_min_max": [ate_sum["min"], ate_sum["max"]], "python_ate_mean_3std": [lo3, hi3]},
            "checks": checks,
            # Pass = direct differences within the Python spread and ATE inside the Python [min, max].
            "pass": bool(checks["median_trans_diff_le_python_pairwise_max"]
                         and checks["median_quat_diff_le_python_pairwise_max"]
                         and checks["ate_within_python_min_max"]),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    p = report["python"]
    print(f"python runs={len(py)} pairs={len(pairs)} keyframe_sets={len(keyframe_sets)}")
    print("  pairwise max trans (m): min %.4g median %.4g max %.4g" % tuple(p["pairwise_max_trans_m"][k] for k in ("min", "median", "max")))
    print("  pairwise max quat     : min %.4g median %.4g max %.4g" % tuple(p["pairwise_max_quat_abs"][k] for k in ("min", "median", "max")))
    print("  ATE RMSE (m): mean %.4g std %.4g min %.4g max %.4g" % tuple(ate_sum[k] for k in ("mean", "std", "min", "max")))
    ps = p["points"]
    nd = ps["near_point_distance_m"]
    print(f"  points: compared pairs {ps['pairs_compared']}, skipped {ps['pairs_skipped_different_keyframes_or_counts']}"
          + ("" if nd is None else ", near-point distance median %.4g max %.4g (n=%d)" % (nd["median"], nd["max"], nd["n"])))
    for a in report["actual"]:
        t, q = a["vs_python_max_trans_m"], a["vs_python_max_quat_abs"]
        print(f"actual {a['label']}: pass={a['pass']} ATE {a['ate']['ate_rmse_m']:.4g} m; "
              f"vs python trans min/median/max {t['min']:.4g}/{t['median']:.4g}/{t['max']:.4g}; "
              f"quat {q['min']:.4g}/{q['median']:.4g}/{q['max']:.4g}; checks {a['checks']}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
