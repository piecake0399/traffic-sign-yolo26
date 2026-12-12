"""Quantization-Aware Training (QAT) and INT8 ONNX export script for YOLO26.

Uses the dataset config `data.yaml` outside `ptq_out/` and fine-tunes the base
FP32 checkpoint (`ptq_out/best.pt`) with `quantize=8`, then exports the learned
INT8 ONNX model and validates it against the validation split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_split_path(base_dir: Path, raw_entry: str) -> str:
    """Resolve a dataset split entry against `base_dir`, handling Roboflow `../` paths."""
    candidate = (base_dir / raw_entry).resolve()
    if candidate.exists():
        return str(candidate.relative_to(base_dir))

    stripped = raw_entry
    while stripped.startswith("../"):
        stripped = stripped[3:]
    fallback = (base_dir / stripped).resolve()
    if fallback.exists():
        return str(fallback.relative_to(base_dir))

    raise FileNotFoundError(
        f"Dataset split '{raw_entry}' not found at '{candidate}' or '{fallback}'."
    )


def prepare_dataset_yaml(data_yaml: Path, out_dir: Path) -> Path:
    """Create a resolved YAML with an explicit `path:` so Ultralytics finds local splits."""
    data_yaml = data_yaml.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    cfg: dict[str, Any] = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_dir = Path(cfg["path"]).resolve() if "path" in cfg else data_yaml.parent

    resolved_cfg = dict(cfg)
    resolved_cfg["path"] = str(base_dir)
    for split_key in ("train", "val", "test"):
        if split_key in cfg and cfg[split_key]:
            resolved_cfg[split_key] = resolve_split_path(base_dir, str(cfg[split_key]))

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = out_dir / "resolved_data.yaml"
    resolved_path.write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8"
    )
    return resolved_path


def parse_nms_flag(value: str) -> bool | None:
    """Parse CLI `--nms` option into None, True, or False."""
    lowered = value.lower()
    if lowered == "none":
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise argparse.ArgumentTypeError("Expected one of: none, true, false")


def load_ptq_baseline(results_json: Path) -> dict[str, float] | None:
    """Read PTQ INT8 baseline metrics from `ptq_out/results.json` if available."""
    if not results_json.is_file():
        return None
    try:
        data = json.loads(results_json.read_text(encoding="utf-8"))
        int8_metrics = data.get("results", {}).get("INT8 ONNX")
        fp32_metrics = data.get("results", {}).get("FP32 (.pt)")
        if int8_metrics and fp32_metrics:
            return {
                "fp32_map50": float(fp32_metrics["mAP50"]),
                "fp32_map50_95": float(fp32_metrics["mAP50_95"]),
                "ptq_map50": float(int8_metrics["mAP50"]),
                "ptq_map50_95": float(int8_metrics["mAP50_95"]),
            }
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QAT fine-tuning on base .pt checkpoint using external data.yaml."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=SCRIPT_DIR / "ptq_out" / "best.pt",
        help="Path to the base FP32 .pt checkpoint (default: ptq_out/best.pt).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=SCRIPT_DIR / "data.yaml",
        help="Path to dataset data.yaml outside ptq_out (default: data.yaml).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=SCRIPT_DIR / "qat_out",
        help="Output project directory (default: qat_out).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolo26n_qat",
        help="Run name inside project directory (default: yolo26n_qat).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of QAT fine-tuning epochs (default: 15).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training and export image size (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Training batch size (default: 16).",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=1e-4,
        help="Initial learning rate for QAT fine-tuning (default: 1e-4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Training device, e.g. '0' for GPU or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="DataLoader worker processes (default: 8).",
    )
    parser.add_argument(
        "--nms",
        type=parse_nms_flag,
        default=None,
        help="ONNX export `nms` head mode: none (raw), true (embedded NMS), false (end2end). Default: none.",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Only run QAT training without exporting to ONNX.",
    )
    parser.add_argument(
        "--skip-val",
        action="store_true",
        help="Skip ONNX validation after export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Base model checkpoint not found: {model_path}")

    run_dir = args.project.resolve() / args.name
    resolved_data = prepare_dataset_yaml(args.data, run_dir)
    print(f"Using dataset config: {args.data.resolve()} -> {resolved_data}")

    # 1. Fine-tune base FP32 checkpoint with QAT (quantize=8)
    model = YOLO(str(model_path))
    train_kwargs: dict[str, Any] = {
        "data": str(resolved_data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "quantize": 8,
        "workers": args.workers,
        "project": str(args.project.resolve()),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)

    qat_pt = run_dir / "weights" / "best.pt"
    if not qat_pt.is_file():
        raise FileNotFoundError(f"Expected QAT checkpoint was not produced: {qat_pt}")
    print(f"QAT checkpoint saved to: {qat_pt}")

    if args.skip_export:
        return

    # 2. Export QAT checkpoint to INT8 ONNX (learned Q/DQ ranges, no calibration needed)
    qat_model = YOLO(str(qat_pt))
    onnx_path = Path(
        qat_model.export(
            format="onnx",
            imgsz=args.imgsz,
            simplify=True,
            nms=args.nms,
        )
    )
    print(f"QAT INT8 ONNX exported to: {onnx_path}")

    if args.skip_val:
        return

    # 3. Validate exported INT8 ONNX on CPU to match deployment runtime
    val_model = YOLO(str(onnx_path), task="detect")
    metrics = val_model.val(
        data=str(resolved_data),
        imgsz=args.imgsz,
        device="cpu",
        split="val",
    )
    qat_map50 = float(metrics.box.map50)
    qat_map50_95 = float(metrics.box.map)

    summary = {
        "base_model": str(model_path),
        "data_yaml": str(args.data.resolve()),
        "qat_pt": str(qat_pt),
        "qat_onnx": str(onnx_path),
        "qat_int8_onnx": {
            "mAP50": qat_map50,
            "mAP50_95": qat_map50_95,
        },
    }

    baseline = load_ptq_baseline(SCRIPT_DIR / "ptq_out" / "results.json")
    if baseline is not None:
        summary["baseline_comparison"] = {
            **baseline,
            "qat_vs_ptq_map50": qat_map50 - baseline["ptq_map50"],
            "qat_vs_ptq_map50_95": qat_map50_95 - baseline["ptq_map50_95"],
            "qat_vs_fp32_map50_95": qat_map50_95 - baseline["fp32_map50_95"],
        }

    summary_path = run_dir / "qat_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== QAT Summary ===")
    print(f"QAT INT8 ONNX mAP50:    {qat_map50:.4f}")
    print(f"QAT INT8 ONNX mAP50-95: {qat_map50_95:.4f}")
    if baseline is not None:
        print(
            f"PTQ INT8 ONNX mAP50-95: {baseline['ptq_map50_95']:.4f} "
            f"(QAT delta: {qat_map50_95 - baseline['ptq_map50_95']:+.4f})"
        )
        print(
            f"FP32 (.pt)    mAP50-95: {baseline['fp32_map50_95']:.4f} "
            f"(QAT delta: {qat_map50_95 - baseline['fp32_map50_95']:+.4f})"
        )
    print(f"Saved summary to: {summary_path}")
    print(f"\nRun inference with:\n  python3 infer_yolo26_onnx.py --model {onnx_path} --source <image_or_camera>")


if __name__ == "__main__":
    main()
