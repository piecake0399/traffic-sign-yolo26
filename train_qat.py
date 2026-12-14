"""Quantization-Aware Training (QAT) and packed INT8 ONNX export script for YOLO26.

Uses the dataset config `data.yaml` outside `ptq_out/` to fine-tune the base
FP32 checkpoint (`ptq_out/best.pt`) with `quantize=8` using gentle QAT
hyperparameters (low learning rate, disabled mosaic/mixup so activation ranges
match deployment inputs).

Exports the QAT model to ONNX (QDQ format with learned scales) and folds
constant `FP32 weight -> QuantizeLinear` nodes into packed `INT8`/`UINT8`
initializers (`best_int8.onnx`) so the ONNX file shrinks on disk instead of
remaining larger than the FP32 ONNX base.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_split_path(base_dir: Path, raw_entry: str) -> str:
    """Resolve a dataset split entry against `base_dir`, handling Roboflow `../` paths."""
    candidate = (base_dir / raw_entry).resolve()
    if candidate.exists():
        if candidate.is_relative_to(base_dir):
            return str(candidate.relative_to(base_dir))
        return os.path.relpath(candidate, base_dir)

    stripped = raw_entry
    while stripped.startswith("../"):
        stripped = stripped[3:]
    fallback = (base_dir / stripped).resolve()
    if fallback.exists():
        if fallback.is_relative_to(base_dir):
            return str(fallback.relative_to(base_dir))
        return os.path.relpath(fallback, base_dir)

    raise FileNotFoundError(
        f"Dataset split '{raw_entry}' not found at '{candidate}' or '{fallback}'."
    )


def prepare_dataset_yaml(data_yaml: Path, out_dir: Path) -> Path:
    """Create a resolved YAML with an explicit `path:` so Ultralytics finds local splits."""
    import yaml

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


def _extract_constant_tensors(graph: Any) -> dict[str, Any]:
    """Collect constant numpy arrays from ONNX graph initializers and Constant nodes."""
    import numpy as np
    from onnx import numpy_helper

    constants: dict[str, np.ndarray] = {}
    for init in graph.initializer:
        constants[init.name] = numpy_helper.to_array(init)

    for node in graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        out_name = node.output[0]
        for attr in node.attribute:
            if attr.name == "value":
                constants[out_name] = numpy_helper.to_array(attr.t)
                break
            if attr.name == "value_float":
                constants[out_name] = np.array(attr.f, dtype=np.float32)
                break
            if attr.name == "value_floats":
                constants[out_name] = np.array(attr.floats, dtype=np.float32)
                break
            if attr.name == "value_int":
                constants[out_name] = np.array(attr.i, dtype=np.int64)
                break
            if attr.name == "value_ints":
                constants[out_name] = np.array(attr.ints, dtype=np.int64)
                break

    return constants


def _infer_quant_target_dtype(
    q_node: Any,
    zp_name: str | None,
    constants: dict[str, Any],
    dq_consumers: dict[str, list[Any]],
) -> tuple[Any, Any]:
    """Infer target integer numpy dtype and zero-point array for a QuantizeLinear node."""
    import numpy as np
    from onnx import TensorProto

    onnx_dtype_map = {
        TensorProto.UINT8: np.dtype(np.uint8),
        TensorProto.INT8: np.dtype(np.int8),
        TensorProto.UINT16: np.dtype(np.uint16),
        TensorProto.INT16: np.dtype(np.int16),
    }

    if zp_name and zp_name in constants:
        zp = constants[zp_name]
        return np.dtype(zp.dtype), zp

    attrs = {attr.name: attr for attr in q_node.attribute}
    if "output_dtype" in attrs and attrs["output_dtype"].i in onnx_dtype_map:
        dtype = onnx_dtype_map[attrs["output_dtype"].i]
        return dtype, np.zeros((), dtype=dtype)

    # Fall back to downstream DequantizeLinear zero-point dtype if available.
    for dq_node in dq_consumers.get(q_node.output[0], []):
        if len(dq_node.input) > 2 and dq_node.input[2] in constants:
            dq_zp = constants[dq_node.input[2]]
            dtype = np.dtype(dq_zp.dtype)
            return dtype, np.zeros((), dtype=dtype)

    # Standard ONNX QuantizeLinear defaults to uint8 with zero_point=0 when omitted.
    return np.dtype(np.uint8), np.zeros((), dtype=np.uint8)


def fold_qdq_weights_to_int8(onnx_path: Path, output_path: Path) -> int:
    """Fold constant `FP32 weight -> QuantizeLinear` nodes into INT8/UINT8 initializers.

    PyTorch/Ultralytics QAT ONNX exports store weights in FP32 followed by
    `QuantizeLinear -> DequantizeLinear` nodes, making the exported `.onnx`
    slightly larger than the FP32 ONNX base. Pre-folding constant weight
    `QuantizeLinear` nodes replaces the FP32 weight initializers with packed
    8-bit initializers while keeping `DequantizeLinear` and runtime activation
    Q/DQ nodes intact.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    constants = _extract_constant_tensors(graph)

    dq_consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        if node.op_type == "DequantizeLinear" and node.input:
            dq_consumers.setdefault(node.input[0], []).append(node)

    supported_dtypes = {
        np.dtype(np.int8),
        np.dtype(np.uint8),
        np.dtype(np.int16),
        np.dtype(np.uint16),
    }

    nodes_to_remove: list[Any] = []
    new_initializers: list[Any] = []
    folded_output_names: set[str] = set()
    candidate_dead_consts: set[str] = set()

    for node in graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) < 2 or not node.output:
            continue

        x_name = node.input[0]
        scale_name = node.input[1]
        zp_name = node.input[2] if len(node.input) > 2 and node.input[2] else None

        if x_name not in constants or scale_name not in constants:
            continue
        if zp_name and zp_name not in constants:
            continue

        x = constants[x_name]
        if not np.issubdtype(x.dtype, np.floating):
            continue

        attrs = {attr.name: attr for attr in node.attribute}
        block_size = attrs["block_size"].i if "block_size" in attrs else 0
        if block_size > 0:
            continue

        target_dtype, zp = _infer_quant_target_dtype(
            node, zp_name, constants, dq_consumers
        )
        if target_dtype not in supported_dtypes:
            continue

        scale = constants[scale_name]
        if scale.ndim == 1 and x.ndim > 1:
            axis = attrs["axis"].i if "axis" in attrs else 1
            if axis < 0:
                axis += x.ndim
            bcast_shape = [1] * x.ndim
            bcast_shape[axis] = scale.shape[0]
            scale_b = scale.astype(np.float64).reshape(bcast_shape)
            zp_b = (
                zp.astype(np.float64).reshape(bcast_shape)
                if np.ndim(zp) == 1
                else np.asarray(zp, dtype=np.float64)
            )
        else:
            scale_b = scale.astype(np.float64)
            zp_b = np.asarray(zp, dtype=np.float64)

        if np.any(scale_b == 0) or not np.all(np.isfinite(scale_b)):
            continue

        q_info = np.iinfo(target_dtype)
        quantized = np.clip(
            np.rint(x.astype(np.float64) / scale_b) + zp_b,
            q_info.min,
            q_info.max,
        ).astype(target_dtype)

        q_out_name = node.output[0]
        new_initializers.append(numpy_helper.from_array(quantized, name=q_out_name))
        folded_output_names.add(q_out_name)
        nodes_to_remove.append(node)
        candidate_dead_consts.add(x_name)

    if not nodes_to_remove:
        if onnx_path.resolve() != output_path.resolve():
            shutil.copy2(onnx_path, output_path)
        return 0

    for node in nodes_to_remove:
        graph.node.remove(node)

    # Clear stale value_info entries for tensors converted into initializers.
    for vi in list(graph.value_info):
        if vi.name in folded_output_names:
            graph.value_info.remove(vi)

    for init in new_initializers:
        graph.initializer.append(init)

    # Garbage-collect FP32 weight initializers / Constant nodes no longer referenced.
    still_used = {inp for n in graph.node for inp in n.input if inp}
    still_used.update(out.name for out in graph.output if out.name)

    for init in list(graph.initializer):
        if init.name in candidate_dead_consts and init.name not in still_used:
            graph.initializer.remove(init)

    for node in list(graph.node):
        if (
            node.op_type == "Constant"
            and node.output
            and node.output[0] in candidate_dead_consts
            and node.output[0] not in still_used
        ):
            graph.node.remove(node)

    onnx.checker.check_model(model)
    onnx.save(model, str(output_path))
    return len(nodes_to_remove)


def load_ptq_baseline(results_json: Path) -> dict[str, float] | None:
    """Read FP32 and PTQ INT8 baseline metrics from `ptq_out/results.json` if available."""
    if not results_json.is_file():
        return None
    try:
        data = json.loads(results_json.read_text(encoding="utf-8"))
        int8_metrics = data.get("results", {}).get("INT8 ONNX")
        fp32_onnx_metrics = data.get("results", {}).get("FP32 ONNX")
        fp32_pt_metrics = data.get("results", {}).get("FP32 (.pt)")
        if int8_metrics and fp32_pt_metrics:
            baseline = {
                "fp32_map50": float(fp32_pt_metrics["mAP50"]),
                "fp32_map50_95": float(fp32_pt_metrics["mAP50_95"]),
                "ptq_map50": float(int8_metrics["mAP50"]),
                "ptq_map50_95": float(int8_metrics["mAP50_95"]),
                "ptq_size_mb": float(int8_metrics["size_mb"]),
            }
            if fp32_onnx_metrics:
                baseline["fp32_onnx_size_mb"] = float(fp32_onnx_metrics["size_mb"])
                baseline["fp32_onnx_map50"] = float(fp32_onnx_metrics["mAP50"])
                baseline["fp32_onnx_map50_95"] = float(fp32_onnx_metrics["mAP50_95"])
            return baseline
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QAT fine-tuning on base .pt checkpoint and export packed INT8 ONNX."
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
        default=10,
        help="Number of QAT fine-tuning epochs (default: 10).",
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
        default=5e-5,
        help="Initial learning rate for QAT fine-tuning (default: 5e-5).",
    )
    parser.add_argument(
        "--mosaic",
        type=float,
        default=0.0,
        help="Mosaic augmentation probability during QAT (default: 0.0 to avoid range drift).",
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
        "--skip-fold",
        action="store_true",
        help="Keep raw QDQ ONNX (FP32 weights + Q/DQ nodes) without folding weights to INT8.",
    )
    parser.add_argument(
        "--skip-val",
        action="store_true",
        help="Skip ONNX validation after export.",
    )
    return parser.parse_args()


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Base model checkpoint not found: {model_path}")

    run_dir = args.project.resolve() / args.name
    resolved_data = prepare_dataset_yaml(args.data, run_dir)
    print(f"Using dataset config: {args.data.resolve()} -> {resolved_data}")

    # 1. Fine-tune converged FP32 checkpoint with QAT (quantize=8) and gentle schedule
    model = YOLO(str(model_path))
    train_kwargs: dict[str, Any] = {
        "data": str(resolved_data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "lrf": 0.01,
        "warmup_epochs": min(1.0, float(args.epochs)),
        "mosaic": args.mosaic,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "close_mosaic": 0,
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
    print(f"QAT checkpoint saved to: {qat_pt} ({_file_size_mb(qat_pt):.2f} MB)")

    if args.skip_export:
        return

    # 2. Export QAT checkpoint to QDQ ONNX (learned Q/DQ ranges, no calibration needed)
    qat_model = YOLO(str(qat_pt))
    raw_qdq_onnx = Path(
        qat_model.export(
            format="onnx",
            imgsz=args.imgsz,
            simplify=True,
            nms=args.nms,
        )
    )
    raw_size_mb = _file_size_mb(raw_qdq_onnx)
    print(f"QAT raw QDQ ONNX exported to: {raw_qdq_onnx} ({raw_size_mb:.2f} MB)")

    # 3. Fold FP32 weight -> QuantizeLinear into INT8 initializers so disk size shrinks
    if args.skip_fold:
        final_onnx = raw_qdq_onnx
        folded_count = 0
    else:
        final_onnx = raw_qdq_onnx.with_name(f"{raw_qdq_onnx.stem}_int8.onnx")
        folded_count = fold_qdq_weights_to_int8(raw_qdq_onnx, final_onnx)
        final_size_mb = _file_size_mb(final_onnx)
        if folded_count > 0:
            print(
                f"Folded {folded_count} constant weight QuantizeLinear node(s): "
                f"{raw_size_mb:.2f} MB -> {final_size_mb:.2f} MB ({final_onnx})"
            )
        else:
            print(
                "Warning: No constant FP32 weight QuantizeLinear nodes were found to fold; "
                f"exported ONNX remains {final_size_mb:.2f} MB ({final_onnx})."
            )

    final_size_mb = _file_size_mb(final_onnx)

    if args.skip_val:
        return

    # 4. Validate exported ONNX on CPU to match deployment runtime
    val_model = YOLO(str(final_onnx), task="detect")
    metrics = val_model.val(
        data=str(resolved_data),
        imgsz=args.imgsz,
        device="cpu",
        split="val",
    )
    qat_map50 = float(metrics.box.map50)
    qat_map50_95 = float(metrics.box.map)
    qat_precision = float(metrics.box.mp)
    qat_recall = float(metrics.box.mr)
    qat_f1 = (
        2.0 * qat_precision * qat_recall / (qat_precision + qat_recall)
        if (qat_precision + qat_recall) > 0.0
        else 0.0
    )

    summary: dict[str, Any] = {
        "base_model": str(model_path),
        "data_yaml": str(args.data.resolve()),
        "qat_pt": str(qat_pt),
        "qat_raw_qdq_onnx": str(raw_qdq_onnx),
        "qat_raw_qdq_size_mb": round(raw_size_mb, 3),
        "folded_weight_nodes": folded_count,
        "qat_onnx": str(final_onnx),
        "qat_int8_onnx": {
            "size_mb": round(final_size_mb, 3),
            "mAP50": qat_map50,
            "mAP50_95": qat_map50_95,
            "precision": qat_precision,
            "recall": qat_recall,
            "f1": qat_f1,
            "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()},
        },
    }

    baseline = load_ptq_baseline(SCRIPT_DIR / "ptq_out" / "results.json")
    if baseline is not None:
        comparison: dict[str, float] = {
            **baseline,
            "qat_vs_ptq_size_mb": round(final_size_mb - baseline["ptq_size_mb"], 3),
            "qat_vs_ptq_map50": qat_map50 - baseline["ptq_map50"],
            "qat_vs_ptq_map50_95": qat_map50_95 - baseline["ptq_map50_95"],
            "qat_vs_fp32_map50_95": qat_map50_95 - baseline["fp32_map50_95"],
        }
        if "fp32_onnx_size_mb" in baseline:
            comparison["qat_vs_fp32_onnx_size_mb"] = round(
                final_size_mb - baseline["fp32_onnx_size_mb"], 3
            )
        summary["baseline_comparison"] = comparison

    summary_path = run_dir / "qat_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== QAT Summary ===")
    print(f"QAT raw QDQ ONNX size:  {raw_size_mb:.2f} MB")
    print(f"QAT INT8 ONNX size:     {final_size_mb:.2f} MB (folded {folded_count} weight nodes)")
    print(f"QAT INT8 ONNX mAP50:    {qat_map50:.4f}")
    print(f"QAT INT8 ONNX mAP50-95: {qat_map50_95:.4f}")
    print(
        f"QAT INT8 ONNX P/R/F1:   {qat_precision:.4f} / {qat_recall:.4f} / {qat_f1:.4f}"
    )
    if baseline is not None:
        print(
            f"PTQ INT8 ONNX:          {baseline['ptq_size_mb']:.2f} MB, "
            f"mAP50-95={baseline['ptq_map50_95']:.4f} "
            f"(QAT delta: {final_size_mb - baseline['ptq_size_mb']:+.2f} MB, "
            f"{qat_map50_95 - baseline['ptq_map50_95']:+.4f} mAP)"
        )
        if "fp32_onnx_size_mb" in baseline:
            print(
                f"FP32 ONNX:              {baseline['fp32_onnx_size_mb']:.2f} MB, "
                f"mAP50-95={baseline['fp32_onnx_map50_95']:.4f}"
            )
    print(f"Saved summary to: {summary_path}")
    print(
        "\nRun inference with:\n"
        f"  python3 infer_yolo26_onnx.py --model {final_onnx} --source <image_or_camera>"
    )


if __name__ == "__main__":
    main()
