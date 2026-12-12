"""ONNX Runtime inference script for Ultralytics YOLO26 object detection models.

Supports both standard Detect exports (output shape [1, 4 + nc, N], end2end=False,
such as ptq_out/best_fp32.onnx and ptq_out/best_int8.onnx) and end-to-end NMS-free
YOLO26 exports (output shape [1, N, 6], end2end=True).
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np
import onnxruntime as ort

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}
PICAMERA_ALIASES = {"picamera", "picam"}


@dataclass(frozen=True)
class Detection:
    """Single object detection result in original image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


def parse_class_names(raw_names: str | None) -> dict[int, str]:
    """Parse class names from ONNX metadata string or return an empty mapping."""
    if not raw_names:
        return {}
    try:
        parsed = ast.literal_eval(raw_names)
    except (ValueError, SyntaxError):
        return {}
    if isinstance(parsed, dict):
        return {int(k): str(v) for k, v in parsed.items()}
    if isinstance(parsed, (list, tuple)):
        return {i: str(v) for i, v in enumerate(parsed)}
    return {}


def load_names_from_yaml(yaml_path: Path) -> dict[int, str]:
    """Parse `names:` block from an Ultralytics data.yaml without requiring PyYAML."""
    if not yaml_path.is_file():
        return {}
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    names: dict[int, str] = {}
    in_names = False
    list_idx = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "names:":
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t", "-")):
                break
            if stripped.startswith("- "):
                names[list_idx] = stripped[2:].strip().strip("'\"")
                list_idx += 1
            elif ":" in stripped:
                key, val = stripped.split(":", 1)
                if key.strip().isdigit():
                    names[int(key.strip())] = val.strip().strip("'\"")
    return names


def letterbox(
    image: np.ndarray,
    target_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while preserving aspect ratio (Ultralytics LetterBox)."""
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_shape

    ratio = min(target_h / orig_h, target_w / orig_w)
    new_unpad = (int(round(orig_w * ratio)), int(round(orig_h * ratio)))

    dw = (target_w - new_unpad[0]) / 2.0
    dh = (target_h - new_unpad[1]) / 2.0

    if (orig_w, orig_h) != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (dw, dh)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Pure-NumPy Greedy Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-7
        ious = inter / union
        order = rest[ious <= iou_thres]

    return np.asarray(keep, dtype=np.int64)


def scale_boxes(
    boxes: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
) -> np.ndarray:
    """Rescale [x1, y1, x2, y2] boxes from letterboxed space to original image space."""
    if len(boxes) == 0:
        return boxes
    scaled = boxes.copy()
    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape

    scaled[:, [0, 2]] = (scaled[:, [0, 2]] - pad_w) / ratio
    scaled[:, [1, 3]] = (scaled[:, [1, 3]] - pad_h) / ratio

    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0, orig_w)
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0, orig_h)
    return scaled


class YOLO26ONNX:
    """ONNX Runtime inference wrapper for YOLO26 detection models."""

    def __init__(
        self,
        model_path: str | Path,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.output_name = self.session.get_outputs()[0].name
        self.input_dtype = (
            np.float16 if model_input.type == "tensor(float16)" else np.float32
        )

        meta = self.session.get_modelmeta().custom_metadata_map
        self.end2end = meta.get("end2end", "False").lower() == "true"

        input_shape = model_input.shape
        if (
            len(input_shape) == 4
            and isinstance(input_shape[2], int)
            and isinstance(input_shape[3], int)
        ):
            self.img_size = (input_shape[2], input_shape[3])
        elif "imgsz" in meta:
            parsed_sz = ast.literal_eval(meta["imgsz"])
            self.img_size = (int(parsed_sz[0]), int(parsed_sz[1]))
        else:
            self.img_size = (640, 640)

        self.class_names = class_names or parse_class_names(meta.get("names"))
        if not self.class_names:
            self.class_names = load_names_from_yaml(self.model_path.parent / "data.yaml")

    def preprocess(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Convert BGR image to normalized NCHW ONNX input tensor."""
        padded, ratio, pad = letterbox(image, self.img_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        tensor = (chw[None, ...].astype(np.float32) / 255.0).astype(
            self.input_dtype, copy=False
        )
        tensor = np.ascontiguousarray(tensor)
        return tensor, ratio, pad

    def postprocess(
        self,
        output: np.ndarray,
        orig_shape: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
    ) -> list[Detection]:
        """Decode raw ONNX output tensor into Detection objects."""
        preds = np.squeeze(output, axis=0)

        # End-to-end NMS-free YOLO26 output: [N, 6] -> [x1, y1, x2, y2, conf, cls_id]
        is_end2end_shape = (
            preds.ndim == 2
            and preds.shape[1] == 6
            and not (self.class_names and preds.shape[0] == 4 + len(self.class_names))
        )
        if self.end2end or is_end2end_shape:
            mask = preds[:, 4] >= self.conf_thres
            preds = preds[mask]
            if len(preds) == 0:
                return []
            boxes = scale_boxes(preds[:, :4], orig_shape, ratio, pad)
            scores = preds[:, 4]
            class_ids = preds[:, 5].astype(np.int64)
        else:
            # Standard Detect output: [4 + nc, N] (transpose to [N, 4 + nc])
            if preds.shape[0] < preds.shape[1]:
                preds = preds.T

            class_scores = preds[:, 4:]
            scores = class_scores.max(axis=1)
            class_ids = class_scores.argmax(axis=1)

            mask = scores >= self.conf_thres
            if not np.any(mask):
                return []

            cx, cy, w, h = preds[mask, :4].T
            scores = scores[mask]
            class_ids = class_ids[mask]

            boxes_xyxy = np.stack(
                [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1
            )

            # Class-aware NMS via coordinate offset (matches Ultralytics)
            max_wh = 7680.0
            offsets = class_ids[:, None].astype(np.float32) * max_wh
            keep = nms_boxes(boxes_xyxy + offsets, scores, self.iou_thres)

            boxes = scale_boxes(boxes_xyxy[keep], orig_shape, ratio, pad)
            scores = scores[keep]
            class_ids = class_ids[keep]

        detections: list[Detection] = []
        for box, score, cls_id in zip(boxes, scores, class_ids):
            cid = int(cls_id)
            detections.append(
                Detection(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    confidence=float(score),
                    class_id=cid,
                    class_name=self.class_names.get(cid, str(cid)),
                )
            )
        return detections

    def predict(self, image: np.ndarray) -> tuple[list[Detection], dict[str, float]]:
        """Run end-to-end inference on a BGR image and return detections + timing (ms)."""
        t0 = time.perf_counter()
        tensor, ratio, pad = self.preprocess(image)
        t1 = time.perf_counter()
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        t2 = time.perf_counter()
        detections = self.postprocess(output, image.shape[:2], ratio, pad)
        t3 = time.perf_counter()

        timings_ms = {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "inference_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }
        return detections, timings_ms


def color_for_class(class_id: int) -> tuple[int, int, int]:
    """Deterministic BGR color palette per class ID."""
    return (
        int((class_id * 67 + 50) % 256),
        int((class_id * 131 + 100) % 256),
        int((class_id * 199 + 150) % 256),
    )


def draw_detections(image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the input BGR image."""
    annotated = image.copy()
    thickness = max(1, int(round(0.002 * max(image.shape[:2]))))
    font_scale = max(0.4, thickness * 0.28)

    for det in detections:
        color = color_for_class(det.class_id)
        p1 = (int(round(det.x1)), int(round(det.y1)))
        p2 = (int(round(det.x2)), int(round(det.y2)))
        cv2.rectangle(annotated, p1, p2, color, thickness)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y = max(p1[1], th + baseline + 4)
        cv2.rectangle(
            annotated,
            (p1[0], label_y - th - baseline - 4),
            (p1[0] + tw + 4, label_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (p1[0] + 2, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return annotated


def collect_images(source: Path) -> list[Path]:
    """Collect image file paths from a file or directory."""
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Source path not found: {source}")


def parse_camera_source(source: str) -> tuple[str, int | str] | None:
    """Identify whether `--source` refers to a webcam or Raspberry Pi camera."""
    lowered = source.strip().lower()
    if lowered in PICAMERA_ALIASES:
        return ("picamera", lowered)
    if lowered == "webcam":
        return ("webcam", 0)
    if lowered.isdigit():
        return ("webcam", int(lowered))
    if source.startswith("/dev/video"):
        return ("webcam", source)
    return None


def iter_webcam_frames(
    device: int | str,
    width: int | None = 640,
    height: int | None = 480,
    fps: int | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield BGR frames and FPS hint from a USB/V4L2 webcam via OpenCV."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open webcam source: {device}")

    try:
        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            cap.set(cv2.CAP_PROP_FPS, fps)

        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        fps_hint = float(fps or (reported_fps if reported_fps > 1.0 else 30.0))

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame, fps_hint
    finally:
        cap.release()


def iter_picamera_frames(
    width: int = 640,
    height: int = 480,
    fps: int | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield BGR frames and FPS hint from a Raspberry Pi Camera.

    Uses `picamera2` (where RGB888 maps to OpenCV's BGR byte order), falling
    back to an OpenCV GStreamer `libcamerasrc` pipeline if `picamera2` is absent.
    """
    fps_hint = float(fps or 30.0)
    try:
        from picamera2 import Picamera2
    except ImportError:
        caps = f"video/x-raw,width={width},height={height}"
        if fps is not None:
            caps += f",framerate={fps}/1"
        pipeline = f"libcamerasrc ! {caps} ! videoconvert ! appsink drop=1"
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                "Could not open Pi Camera: `picamera2` is not installed and OpenCV "
                "GStreamer `libcamerasrc` failed. Install `python3-picamera2` or use "
                "`--source webcam` / `/dev/video0`."
            )
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield frame, fps_hint
        finally:
            cap.release()
        return

    picam2 = Picamera2()
    kwargs: dict[str, object] = {"main": {"format": "RGB888", "size": (width, height)}}
    if fps is not None:
        kwargs["controls"] = {"FrameRate": fps}
    config = picam2.create_preview_configuration(**kwargs)
    picam2.configure(config)
    picam2.start()
    try:
        while True:
            frame = picam2.capture_array()
            if frame is None:
                break
            yield frame, fps_hint
    finally:
        picam2.stop()
        picam2.close()


def format_frame_log(
    label: str, detections: Sequence[Detection], timings: dict[str, float]
) -> None:
    """Print human-readable per-frame or per-image detection summary."""
    print(
        f"[{label}] {len(detections)} detections "
        f"(pre={timings['preprocess_ms']:.2f}ms, "
        f"infer={timings['inference_ms']:.2f}ms, "
        f"post={timings['postprocess_ms']:.2f}ms)"
    )
    for det in detections:
        print(
            f"  - {det.class_name} (id={det.class_id}): "
            f"conf={det.confidence:.3f}, "
            f"box=[{det.x1:.1f}, {det.y1:.1f}, {det.x2:.1f}, {det.y2:.1f}]"
        )


def run_image_inference(detector: YOLO26ONNX, args: argparse.Namespace) -> None:
    """Run inference on a single image file or directory of images."""
    source_path = Path(args.source)
    image_paths = collect_images(source_path)
    if not image_paths:
        raise RuntimeError(f"No images found in {source_path}")

    if not args.no_save and source_path.is_dir():
        args.output.mkdir(parents=True, exist_ok=True)

    all_results = []
    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: failed to read image {img_path}, skipping.")
            continue

        detections, timings = detector.predict(image)

        if args.json:
            all_results.append(
                {
                    "image": str(img_path),
                    "timings_ms": {k: round(v, 2) for k, v in timings.items()},
                    "detections": [asdict(d) for d in detections],
                }
            )
        else:
            format_frame_log(img_path.name, detections, timings)

        if not args.no_save:
            annotated = draw_detections(image, detections)
            if source_path.is_file() and args.output.suffix.lower() in IMAGE_EXTENSIONS:
                out_path = args.output
                out_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                out_path = args.output / img_path.name
            cv2.imwrite(str(out_path), annotated)

    if args.json:
        print(json.dumps(all_results, indent=2))


def run_camera_inference(
    detector: YOLO26ONNX,
    cam_kind: str,
    cam_target: int | str,
    args: argparse.Namespace,
) -> None:
    """Run live inference on frames from a webcam or Raspberry Pi camera."""
    frames = (
        iter_picamera_frames(
            width=args.cam_width, height=args.cam_height, fps=args.cam_fps
        )
        if cam_kind == "picamera"
        else iter_webcam_frames(
            device=cam_target,
            width=args.cam_width,
            height=args.cam_height,
            fps=args.cam_fps,
        )
    )

    writer: cv2.VideoWriter | None = None
    out_video_path: Path | None = None
    if not args.no_save:
        if args.output.suffix.lower() in VIDEO_EXTENSIONS:
            out_video_path = args.output
        else:
            out_video_path = args.output / f"{cam_kind}_out.mp4"
        out_video_path.parent.mkdir(parents=True, exist_ok=True)

    window_name = f"YOLO26 ONNX ({cam_kind})"
    frame_idx = 0
    try:
        for frame, fps_hint in frames:
            detections, timings = detector.predict(frame)

            if args.json:
                print(
                    json.dumps(
                        {
                            "frame": frame_idx,
                            "timings_ms": {k: round(v, 2) for k, v in timings.items()},
                            "detections": [asdict(d) for d in detections],
                        }
                    ),
                    flush=True,
                )
            else:
                format_frame_log(f"frame {frame_idx}", detections, timings)

            if args.show or out_video_path is not None:
                annotated = draw_detections(frame, detections)
                fps_live = 1000.0 / max(timings["total_ms"], 1e-3)
                cv2.putText(
                    annotated,
                    f"{fps_live:.1f} FPS ({timings['inference_ms']:.1f} ms)",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                if out_video_path is not None:
                    if writer is None:
                        fourcc_str = "XVID" if out_video_path.suffix.lower() == ".avi" else "mp4v"
                        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_video_path), fourcc, fps_hint, (w, h)
                        )
                    writer.write(annotated)

                if args.show:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

            frame_idx += 1
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        frames.close()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ONNX Runtime inference with a YOLO26 detection model."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("ptq_out/best_fp32.onnx"),
        help="Path to the YOLO26 .onnx model (e.g. ptq_out/best_fp32.onnx or ptq_out/best_int8.onnx).",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help=(
            "Image path, directory of images, webcam ('webcam', '0', '/dev/video0'), "
            "or Raspberry Pi camera ('picamera', 'picam')."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/onnx_infer"),
        help="Output file or directory for annotated images or camera video.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS when end2end=False (default: 0.45).",
    )
    parser.add_argument(
        "--cam-width",
        type=int,
        default=640,
        help="Camera capture width in pixels (default: 640).",
    )
    parser.add_argument(
        "--cam-height",
        type=int,
        default=480,
        help="Camera capture height in pixels (default: 480).",
    )
    parser.add_argument(
        "--cam-fps",
        type=int,
        default=None,
        help="Optional camera capture FPS.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process from a camera source.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display a live OpenCV preview window for camera input (press 'q' or ESC to quit).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print detection results as JSON (newline-delimited JSON for camera input).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving annotated output images or video.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = YOLO26ONNX(
        model_path=args.model,
        conf_thres=args.conf,
        iou_thres=args.iou,
    )

    camera = parse_camera_source(args.source)
    if camera is not None:
        cam_kind, cam_target = camera
        run_camera_inference(detector, cam_kind, cam_target, args)
    else:
        run_image_inference(detector, args)


if __name__ == "__main__":
    main()
