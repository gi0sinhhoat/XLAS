"""Input and display helpers; the existing image algorithms remain in processor.py."""

import base64
import csv
import io
import math
import warnings

from PIL import Image, UnidentifiedImageError

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 25_000_000
METHODS = {"orig": "Gốc", "p0": "P0 · HE", "p1": "P1 · CLAHE", "p2": "P2 · Pipeline"}
DEFAULT_PARAMETERS = {
    "filter_type": "gaussian", "kernel_size": 3, "clip_limit": 2.0,
    "tile_size": 8, "unsharp_amount": 1.0, "canny_low": 50,
    "canny_high": 150, "roi_x": 200, "roi_y": 200, "roi_size": 128,
}
METRIC_COLUMNS = {
    "entropy": "Entropy (bit)",
    "std": "Độ tương phản (Std)",
    "sharpness": "Var Laplacian",
    "noise": "Nhiễu ước lượng",
    "psnr": "PSNR (dB)",
    "ssim": "SSIM",
    "time_ms": "Thời gian (ms)",
}


def validate_image(data: bytes) -> tuple[int, int]:
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("Vui lòng chọn ảnh không rỗng, tối đa 16 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "TIFF", "BMP", "WEBP"}:
                    raise ValueError("Chỉ hỗ trợ JPG, PNG, TIFF, BMP hoặc WebP; chưa hỗ trợ DICOM.")
                width, height = image.size
                if width * height > MAX_PIXELS:
                    raise ValueError("Ảnh quá lớn. Vui lòng dùng ảnh tối đa 25 triệu điểm ảnh.")
                image.verify()
                return width, height
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Không đọc được ảnh hoặc ảnh quá lớn. Hãy chọn một file ảnh hợp lệ.") from exc


def decode_image(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1], validate=True)


def clamp_roi(x: int, y: int, size: int) -> tuple[int, int, int]:
    size = max(32, min(int(size), 512))
    return max(0, min(int(x), 512 - size)), max(0, min(int(y), 512 - size)), size


def normalize_parameters(values=None) -> dict:
    """Validate both HTTP and Python callers before invoking OpenCV."""
    params = {**DEFAULT_PARAMETERS, **(values or {})}
    if set(params) - set(DEFAULT_PARAMETERS):
        raise ValueError("Có tham số xử lý không được hỗ trợ.")
    if params["filter_type"] not in {"gaussian", "median"}:
        raise ValueError("Bộ lọc phải là gaussian hoặc median.")
    ranges = {
        "kernel_size": (1, 9), "clip_limit": (0.1, 8.0), "tile_size": (2, 32),
        "unsharp_amount": (0.0, 3.0), "canny_low": (0, 254), "canny_high": (1, 255),
    }
    integer_keys = {"kernel_size", "tile_size", "canny_low", "canny_high", "roi_x", "roi_y", "roi_size"}
    for key in DEFAULT_PARAMETERS:
        if key == "filter_type":
            continue
        try:
            if isinstance(params[key], bool):
                raise ValueError()
            value = float(params[key])
            if not math.isfinite(value) or (key in integer_keys and not value.is_integer()):
                raise ValueError()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Tham số {key} phải là số hợp lệ.") from exc
        if key in ranges and not ranges[key][0] <= value <= ranges[key][1]:
            raise ValueError(f"Tham số {key} phải nằm trong khoảng {ranges[key][0]}–{ranges[key][1]}.")
        params[key] = int(value) if key in integer_keys else value
    if params["kernel_size"] % 2 == 0:
        raise ValueError("Kích thước kernel phải là số lẻ: 1, 3, 5, 7 hoặc 9.")
    if params["canny_low"] >= params["canny_high"]:
        raise ValueError("Ngưỡng Canny thấp phải nhỏ hơn ngưỡng cao.")
    params["roi_x"], params["roi_y"], params["roi_size"] = clamp_roi(
        params["roi_x"], params["roi_y"], params["roi_size"])
    return params


def roi_from_click(click: dict, size: int) -> tuple[int, int, int]:
    width = max(float(click.get("width", 512)), 1)
    height = max(float(click.get("height", 512)), 1)
    x = round(float(click["x"]) * 512 / width - size / 2)
    y = round(float(click["y"]) * 512 / height - size / 2)
    return clamp_roi(x, y, size)


def metric_rows(metrics: dict) -> list[dict]:
    return [
        {"Phương án": label, **{title: metrics[key][field] for field, title in METRIC_COLUMNS.items()}}
        for key, label in METHODS.items()
    ]


def metrics_csv(metrics: dict) -> bytes:
    rows = metric_rows(metrics)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")
