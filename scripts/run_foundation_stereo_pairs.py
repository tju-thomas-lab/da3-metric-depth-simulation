#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FoundationStereo demo on prepared stereo pairs.")
    parser.add_argument("--foundation-dir", type=Path, default=Path("/mnt/d/_PROJECTS/FoundationStereo"))
    parser.add_argument("--pairs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("/mnt/d/_PROJECTS/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth"))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--valid-iters", type=int, default=16)
    parser.add_argument("--z-far", type=float, default=5.0)
    parser.add_argument("--get-pc", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.ckpt.exists():
        raise FileNotFoundError(
            f"FoundationStereo checkpoint not found: {args.ckpt}. "
            "Download model_best_bp2.pth and cfg.yaml into the matching pretrained_models folder first."
        )
    meta = json.loads((args.pairs_dir / "metadata.json").read_text())
    rows = []
    for pair in meta["pairs"]:
        if pair.get("valid_mask_pixels", 0) <= 0:
            rows.append({"name": pair["name"], "status": "skipped_no_valid_gt_mask"})
            continue
        out_dir = args.out / pair["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(args.foundation_dir / "scripts/run_demo.py"),
            "--left_file",
            str(_resolve_path(pair["left_file"])),
            "--right_file",
            str(_resolve_path(pair["right_file"])),
            "--intrinsic_file",
            str(_resolve_path(pair["intrinsic_file"])),
            "--ckpt_dir",
            str(args.ckpt),
            "--out_dir",
            str(out_dir.resolve()),
            "--scale",
            str(args.scale),
            "--valid_iters",
            str(args.valid_iters),
            "--z_far",
            str(args.z_far),
            "--get_pc",
            str(args.get_pc),
            "--remove_invisible",
            "1",
            "--denoise_cloud",
            "0",
        ]
        result = subprocess.run(cmd, cwd=str(args.foundation_dir), text=True, capture_output=True)
        rows.append(
            {
                "name": pair["name"],
                "status": "ok" if result.returncode == 0 else "failed",
                "returncode": result.returncode,
                "stdout_tail": result.stdout[-2000:],
                "stderr_tail": result.stderr[-2000:],
                "out_dir": str(out_dir),
            }
        )
        if result.returncode != 0:
            break
    summary = {"pairs_dir": str(args.pairs_dir), "ckpt": str(args.ckpt), "out": str(args.out), "rows": rows}
    (args.out / "foundation_stereo_run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return path.resolve()


if __name__ == "__main__":
    main()
