#!/usr/bin/env python3
"""Pick the 16-frame start window of every EuRoC sequence for the FireSim E2E runs (X9).

Rule (user decision Q1): each window starts at the frame where the camera starts
moving. For every sequence the script

1. finds the motion onset from the ground truth: the first ground-truth sample whose
   translation from the first sample exceeds --trans-thresh metres or whose rotation
   exceeds --rot-thresh-deg degrees;
2. maps the onset to the first cam0 image whose timestamp is >= the onset (the
   candidate start, 1-based index into the sorted cam0 images);
3. runs the Python DPVO tracker on 16 frames from the candidate with the same input
   and tracker settings as the FireSim E2E run (raw 752x480 pixels without
   undistortion, fx fy cx cy only, fast.yaml with PATCHES_PER_FRAME 16), once per
   seed in --seeds. The window passes when, for every seed, the motion probe
   (probe < 2.0) defers at most --max-deferred frames (default 1) and DPVO
   initializes, i.e. on input frame 7 or 8. Several seeds stand in for the
   different random patch draws of the C++ runner;
4. if the window fails, moves the start forward by --shift-step frames and retries,
   up to --max-shift frames.

User decision 2026-11-14: at most one deferred frame per 16-frame window, the
same as the MH_01_easy headline run (C++ deferred frame 1 and initialized on
frame 8). Sequences given with --fixed-start keep that start; the script only
checks it (default: MH_01_easy=1, the existing headline run).

The Python check is only a pre-filter: the C++ runner draws patches with a different
RNG, so the FireSim run must still be checked (profile.csv: a frame with
motion_probe but no append_factors was deferred; the frame with 13 updates is
the initialization frame).

Outputs under --out-dir: start_frames.json (everything, including every probe value),
start_frames.tsv (one line per sequence) and start_frames.md (a table to paste into
experiments_details.md).

Requires CUDA (the Python DPVO tracker runs on GPU) unless --gt-only is given.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

EUROC_SEQUENCES = [
    "MH_01_easy",
    "MH_02_easy",
    "MH_03_medium",
    "MH_04_difficult",
    "MH_05_difficult",
    "V1_01_easy",
    "V1_02_medium",
    "V1_03_difficult",
    "V2_01_easy",
    "V2_02_medium",
    "V2_03_difficult",
]

# FireSim E2E tracker settings: dpvo_runner config/fast.yaml with PATCHES_PER_FRAME
# rewritten to 16 by dpvo-mh01-first16-firesim/host-init.sh; C++ defaults for the rest.
E2E_TRACKER = dict(
    patches_per_frame=16,
    removal_window=16,
    optimization_window=7,
    patch_lifetime=11,
    keyframe_index=4,
    keyframe_thresh=15.0,
    motion_model="DAMPED_LINEAR",
    motion_damping=0.5,
    centroid_sel_strat="RANDOM",
    mixed_precision=False,
    buffer_size=40,
)
E2E_WIDTH = 752
E2E_HEIGHT = 480


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--euroc-root", type=Path, default=REPO_ROOT / "datasets" / "EUROC",
                        help="Directory holding <seq>/mav0/cam0/data/*.png.")
    parser.add_argument("--groundtruth-dir", type=Path, default=REPO_ROOT / "datasets" / "euroc_groundtruth",
                        help="Directory holding <seq>.txt (timestamp[ns] x y z qw qx qy qz).")
    parser.add_argument("--sequences", nargs="+", default=EUROC_SEQUENCES)
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "dpvo.pth")
    parser.add_argument("--calib", type=Path, default=REPO_ROOT / "calib" / "euroc.txt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frame-count", type=int, default=16)
    parser.add_argument("--trans-thresh", type=float, default=0.05,
                        help="Onset when the translation from the first GT sample exceeds this (m).")
    parser.add_argument("--rot-thresh-deg", type=float, default=3.0,
                        help="Onset when the rotation from the first GT sample exceeds this (deg).")
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5,6,7,8",
                        help="Comma-separated seeds; every seed must pass.")
    parser.add_argument("--max-shift", type=int, default=100,
                        help="Largest forward shift (frames) tried after the candidate start.")
    parser.add_argument("--shift-step", type=int, default=1)
    parser.add_argument("--fixed-start", action="append", default=None, metavar="SEQ=N",
                        help="Keep this 1-based start for SEQ and only check it. Default: MH_01_easy=1.")
    parser.add_argument("--max-deferred", type=int, default=1,
                        help="Largest number of motion-probe deferred frames a window may have.")
    parser.add_argument("--gt-only", action="store_true",
                        help="Only compute the ground-truth onset and candidate start (no GPU).")
    args = parser.parse_args()
    if args.fixed_start is None:
        args.fixed_start = ["MH_01_easy=1"]
    fixed: dict[str, int] = {}
    for item in args.fixed_start:
        seq, _, value = item.partition("=")
        if not value:
            parser.error(f"--fixed-start expects SEQ=N, got {item!r}")
        fixed[seq] = int(value)
    args.fixed = fixed
    args.seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not args.seed_list:
        parser.error("--seeds is empty")
    return args


# --------------------------------------------------------------------------- ground truth

def load_groundtruth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (timestamps_ns int64, positions [N,3], quaternions wxyz [N,4])."""
    data = np.loadtxt(path, comments="#", dtype=np.float64)
    tstamps = np.array([int(round(v)) for v in data[:, 0]], dtype=np.int64)
    return tstamps, data[:, 1:4], data[:, 4:8]


def quat_angle_deg(q0: np.ndarray, q: np.ndarray) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    dots = np.clip(np.abs(q @ q0), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def motion_onset(tstamps: np.ndarray, pos: np.ndarray, quat: np.ndarray,
                 trans_thresh: float, rot_thresh_deg: float) -> dict[str, Any]:
    trans = np.linalg.norm(pos - pos[0], axis=1)
    rot = quat_angle_deg(quat[0], quat)
    moving = (trans > trans_thresh) | (rot > rot_thresh_deg)
    if not moving.any():
        raise RuntimeError("ground truth never exceeds the motion thresholds")
    idx = int(np.argmax(moving))
    return {
        "gt_first_timestamp_ns": int(tstamps[0]),
        "onset_timestamp_ns": int(tstamps[idx]),
        "onset_gt_index": idx,
        "onset_seconds_after_gt_start": (int(tstamps[idx]) - int(tstamps[0])) * 1e-9,
        "onset_trigger": "translation" if trans[idx] > trans_thresh else "rotation",
    }


def window_motion(tstamps: np.ndarray, pos: np.ndarray, quat: np.ndarray,
                  t_first: int, t_last: int) -> dict[str, Any]:
    """Ground-truth motion inside [t_first, t_last] (nearest samples)."""
    i0 = int(np.clip(np.searchsorted(tstamps, t_first), 0, len(tstamps) - 1))
    i1 = int(np.clip(np.searchsorted(tstamps, t_last), 0, len(tstamps) - 1))
    covered = bool(t_first >= tstamps[0] and t_last <= tstamps[-1])
    seg = pos[i0:i1 + 1]
    path = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
    rot = float(quat_angle_deg(quat[i0], quat[i1:i1 + 1])[0])
    return {
        "gt_covers_window": covered,
        "gt_path_length_m": path,
        "gt_net_translation_m": float(np.linalg.norm(pos[i1] - pos[i0])),
        "gt_net_rotation_deg": rot,
    }


# --------------------------------------------------------------------------- images

def list_cam0_images(euroc_root: Path, seq: str) -> list[Path]:
    image_dir = euroc_root / seq / "mav0" / "cam0" / "data"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"missing {image_dir}")
    # dpvo-*-firesim/host-init.sh sorts the file names; EuRoC names are fixed-width ns
    # timestamps, so lexical order equals time order.
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() == ".png")


def image_timestamp(path: Path) -> int:
    return int(path.stem)


# --------------------------------------------------------------------------- tracker check

class TrackerCheck:
    def __init__(self, weights: Path, calib: Path, frame_count: int, max_deferred: int) -> None:
        import generate_dpvo_python_testdata as gen

        self.gen = gen
        self.weights = weights
        self.frame_count = frame_count
        self.max_deferred = max_deferred
        intrinsics, distortion = gen.load_calibration(calib)
        self.source_intrinsics = intrinsics
        self.calib_distortion = distortion  # recorded only; E2E does not undistort
        cfg_args = argparse.Namespace(frame_count=frame_count, **E2E_TRACKER)
        self.tracker_cfg = gen.build_tracker_config(cfg_args)

    def run(self, image_paths: list[Path], seed: int) -> dict[str, Any]:
        gen = self.gen
        np.random.seed(seed)
        gen.configure_determinism(seed)
        with tempfile.TemporaryDirectory(prefix="euroc_start_") as tmp:
            frames, _, intrinsics, src_w, src_h, dst_w, dst_h = gen.preprocess_frames(
                image_paths=image_paths,
                source_intrinsics=self.source_intrinsics,
                distortion=None,
                output_root=Path(tmp),
                width_override=E2E_WIDTH,
                height_override=E2E_HEIGHT,
                max_long_edge=0,
            )
        if (src_w, src_h) != (E2E_WIDTH, E2E_HEIGHT):
            raise RuntimeError(f"unexpected EuRoC image size {src_w}x{src_h}")
        trace: dict[str, Any] = {}
        gen.run_tracker(
            self.weights,
            frames,
            intrinsics,
            self.tracker_cfg,
            0,
            None,  # disable BA debug capture
            nn_reference=None,
            tracker_trace=trace,
        )
        trace["passed"] = bool(trace["initialized"] and len(trace["deferred_input_frames"]) <= self.max_deferred)
        trace["seed"] = seed
        return trace


def check_window(checker: TrackerCheck, image_paths: list[Path], seeds: list[int]) -> dict[str, Any]:
    per_seed = []
    for seed in seeds:
        result = checker.run(image_paths, seed)
        per_seed.append(result)
        if not result["passed"]:
            break  # one failing seed rejects the window; skip the rest
    probes = [r["min_motion_probe"] for r in per_seed if r["min_motion_probe"] is not None]
    return {
        "passed": all(r["passed"] for r in per_seed) and len(per_seed) == len(seeds),
        "seeds_run": [r["seed"] for r in per_seed],
        "min_motion_probe_over_seeds": min(probes) if probes else None,
        "per_seed": [
            {
                "seed": r["seed"],
                "passed": r["passed"],
                "init_input_frame": r["init_input_frame"],
                "deferred_input_frames": r["deferred_input_frames"],
                "min_motion_probe": r["min_motion_probe"],
                "motion_probe": [p["motion_probe"] for p in r["motion_probe"]],
                "keyframes_kept": r["keyframes_kept"],
            }
            for r in per_seed
        ],
    }


# --------------------------------------------------------------------------- main

def process_sequence(seq: str, args: argparse.Namespace, checker: TrackerCheck | None) -> dict[str, Any]:
    images = list_cam0_images(args.euroc_root, seq)
    gt_t, gt_p, gt_q = load_groundtruth(args.groundtruth_dir / f"{seq}.txt")
    onset = motion_onset(gt_t, gt_p, gt_q, args.trans_thresh, args.rot_thresh_deg)
    img_t = np.array([image_timestamp(p) for p in images], dtype=np.int64)
    cand0 = int(np.searchsorted(img_t, onset["onset_timestamp_ns"]))  # 0-based
    record: dict[str, Any] = {
        "sequence": seq,
        "num_cam0_images": len(images),
        "first_image": images[0].name,
        **onset,
        "candidate_start": cand0 + 1,
        "candidate_image": images[cand0].name if cand0 < len(images) else None,
        "fixed_start": seq in args.fixed,
        "attempts": [],
    }

    if seq in args.fixed:
        starts = [args.fixed[seq]]
    else:
        starts = list(range(cand0 + 1, cand0 + 1 + args.max_shift + 1, args.shift_step))

    chosen = None
    for start in starts:
        s0 = start - 1
        window = images[s0:s0 + args.frame_count]
        if len(window) < args.frame_count:
            record["error"] = f"not enough images after start {start} (have {len(images)})"
            break
        attempt: dict[str, Any] = {
            "start": start,
            "first_image": window[0].name,
            "last_image": window[-1].name,
            **window_motion(gt_t, gt_p, gt_q, image_timestamp(window[0]), image_timestamp(window[-1])),
        }
        if checker is None:
            record["attempts"].append(attempt)
            chosen = attempt
            break
        attempt.update(check_window(checker, window, args.seed_list))
        record["attempts"].append(attempt)
        status = "PASS" if attempt["passed"] else "fail"
        print(f"  {seq} start={start} ({window[0].name}) {status} "
              f"min_probe={attempt['min_motion_probe_over_seeds']}", flush=True)
        if attempt["passed"] or seq in args.fixed:
            chosen = attempt  # a fixed start is reported even when it fails (status FIXED_FAILS)
            break

    record["chosen"] = chosen
    record["shift_from_candidate"] = None if chosen is None else chosen["start"] - record["candidate_start"]
    return record


def write_outputs(out_dir: Path, records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "rule": "start at GT motion onset; shift forward until every seed initializes with at most max_deferred deferred frames",
        "max_deferred": args.max_deferred,
        "trans_thresh_m": args.trans_thresh,
        "rot_thresh_deg": args.rot_thresh_deg,
        "seeds": args.seed_list,
        "frame_count": args.frame_count,
        "input": f"raw {E2E_WIDTH}x{E2E_HEIGHT} cam0 PNG, no undistortion, intrinsics = first 4 values of {args.calib}",
        "tracker": E2E_TRACKER,
        "gt_only": bool(args.gt_only),
        "weights": str(args.weights),
    }
    (out_dir / "start_frames.json").write_text(json.dumps({"meta": meta, "sequences": records}, indent=2) + "\n",
                                               encoding="utf-8")

    cols = ["sequence", "status", "start", "first_image", "last_image", "candidate_start", "shift",
            "onset_s_after_gt_start", "onset_trigger", "min_probe", "gt_path_m", "gt_rot_deg", "gt_covers"]
    rows = []
    for r in records:
        c = r.get("chosen") or {}
        status = "fixed" if r["fixed_start"] else ("gt-only" if args.gt_only else "ok")
        if not c:
            status = "NOT_FOUND"
        elif not args.gt_only and not c.get("passed", False):
            status = "FIXED_FAILS"
        rows.append({
            "sequence": r["sequence"],
            "status": status,
            "start": c.get("start", ""),
            "first_image": c.get("first_image", ""),
            "last_image": c.get("last_image", ""),
            "candidate_start": r["candidate_start"],
            "shift": "" if r["shift_from_candidate"] is None else r["shift_from_candidate"],
            "onset_s_after_gt_start": f"{r['onset_seconds_after_gt_start']:.2f}",
            "onset_trigger": r["onset_trigger"],
            "min_probe": "" if c.get("min_motion_probe_over_seeds") is None else f"{c['min_motion_probe_over_seeds']:.3f}",
            "gt_path_m": f"{c['gt_path_length_m']:.3f}" if c else "",
            "gt_rot_deg": f"{c['gt_net_rotation_deg']:.2f}" if c else "",
            "gt_covers": c.get("gt_covers_window", ""),
        })
    with (out_dir / "start_frames.tsv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(row[c]) for c in cols) + " |" for row in rows]
    md.append("")
    md.append(f"Thresholds: translation > {args.trans_thresh} m or rotation > {args.rot_thresh_deg} deg from the "
              f"first GT sample; seeds {args.seeds}; window {args.frame_count} frames; "
              f"pass = DPVO initializes with at most {args.max_deferred} motion-probe deferred frame(s) for every seed.")
    (out_dir / "start_frames.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    checker = None
    if not args.gt_only:
        if not args.weights.is_file():
            raise FileNotFoundError(f"missing DPVO weights {args.weights}")
        checker = TrackerCheck(args.weights, args.calib, args.frame_count, args.max_deferred)
    records = []
    for seq in args.sequences:
        print(f"[{seq}]", flush=True)
        try:
            records.append(process_sequence(seq, args, checker))
        except Exception as exc:  # keep going; the summary marks the sequence
            print(f"  {seq}: ERROR {exc}", flush=True)
            records.append({"sequence": seq, "error": str(exc), "fixed_start": seq in args.fixed,
                            "candidate_start": "", "onset_seconds_after_gt_start": math.nan,
                            "onset_trigger": "", "shift_from_candidate": None, "chosen": None, "attempts": []})
        write_outputs(args.out_dir, records, args)  # rewrite after every sequence
    failed = [r["sequence"] for r in records if not r.get("chosen") or
              (not args.gt_only and not r["chosen"].get("passed", False))]
    print(f"Wrote {args.out_dir}/start_frames.{{json,tsv,md}}")
    if failed:
        print(f"[WARN] no passing window for: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
