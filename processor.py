"""
processor.py - Module xử lý ảnh y khoa X-quang đa vùng xương
Đề tài: Tăng cường chất lượng hiển thị ảnh X-quang đa vùng xương (Fracture Multi-Region X-ray)

Bao gồm:
- Chuẩn hóa dải động Min-Max và resize 512x512
- P0: Global Histogram Equalization
- P1: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- P2: Proposed Pipeline (Lọc nhiễu -> CLAHE -> Unsharp Masking)
- Phát hiện biên Sobel & Canny, Overlay biên màu đỏ (#FF3B30)
- Trích xuất Zoom ROI & vẽ bounding box
- Tính toán 6 chỉ số định lượng (Entropy, Std, Var Laplacian, Noise, PSNR, SSIM) & thời gian chạy ms
- Tính histogram 256 mức xám
"""

import time
import base64
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.measure import shannon_entropy
from app_utils import normalize_parameters, validate_image

PIPELINE_VERSION = "2.0-shared"


def read_gray_safe(path):
    """Read raw grayscale pixels, preserving 16-bit depth; return None on failure."""
    try:
        from pathlib import Path
        raw = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.ndim == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY if raw.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        return raw
    except (OSError, ValueError, cv2.error):
        return None


def preprocess_xray(img, target_size=(512, 512)):
    """One normalization protocol shared by notebook, web and evaluation."""
    if img is None or not img.size:
        raise ValueError("Ảnh đầu vào không hợp lệ.")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if not np.isfinite(img).all():
        raise ValueError("Ảnh chứa giá trị pixel không hữu hạn.")
    normalized = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    h, w = normalized.shape
    if (w, h) != tuple(target_size):
        interpolation = cv2.INTER_AREA if w > target_size[0] or h > target_size[1] else cv2.INTER_CUBIC
        normalized = cv2.resize(normalized, tuple(target_size), interpolation=interpolation)
    return normalized


def pipeline_p0(img):
    return cv2.equalizeHist(img)


def pipeline_p1(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(img)


def unsharp_mask(img, amount=1.0, sigma=1.0):
    if amount == 0:
        return img.copy()
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def pipeline_p2(img, ksize=3, clip_limit=2.0, tile_grid_size=(8, 8), amount=1.0,
                return_steps=False, filter_type="gaussian"):
    denoised = img.copy()
    if ksize > 1:
        denoised = cv2.medianBlur(img, ksize) if filter_type == "median" else cv2.GaussianBlur(img, (ksize, ksize), 0)
    enhanced = pipeline_p1(denoised, clip_limit, tile_grid_size)
    sharpened = unsharp_mask(enhanced, amount)
    return (denoised, enhanced, sharpened) if return_steps else sharpened


def compute_sobel_canny(img, canny_lo=50, canny_hi=150):
    smooth = cv2.GaussianBlur(img, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy), magnitude, cv2.Canny(smooth, canny_lo, canny_hi)


def overlay_edges_red(gray_img, edge_mask):
    """BGR adapter for notebook display/export; core web output is RGB."""
    return cv2.cvtColor(create_red_overlay(gray_img, edge_mask), cv2.COLOR_RGB2BGR)


def run_demo(img, clip=2.0, kernel=3, amount=1.0, canny_lo=50, canny_hi=150):
    """Notebook adapter for an already normalized uint8 512x512 image."""
    p = normalize_parameters(dict(clip_limit=clip, kernel_size=kernel, unsharp_amount=amount,
                                 canny_low=canny_lo, canny_high=canny_hi))
    base = img if img.shape == (512, 512) and img.dtype == np.uint8 else preprocess_xray(img)
    s1, s2, s3 = pipeline_p2(base, p['kernel_size'], p['clip_limit'], amount=p['unsharp_amount'], return_steps=True)
    edges = compute_sobel_canny(s3, p['canny_low'], p['canny_high'])[3]
    return {'0_orig':base, '1_denoise':s1, '2_clahe':s2, '3_p2':s3,
            '4_canny':edges, '5_overlay':overlay_edges_red(s3,edges)}


def encode_image_to_base64(img_array: np.ndarray, is_rgb: bool = False, format_ext: str = '.png') -> str:
    """
    Chuyển đổi numpy array ảnh (Grayscale hoặc RGB) thành chuỗi Data URL Base64.
    """
    if img_array is None or img_array.size == 0:
        return ""
    
    if is_rgb:
        # OpenCV imencode cần định dạng BGR
        bgr_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        bgr_img = img_array

    encode_params = []
    if format_ext == '.jpg' or format_ext == '.jpeg':
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        mime_type = "image/jpeg"
    else:
        mime_type = "image/png"

    success, buffer = cv2.imencode(format_ext, bgr_img, encode_params)
    if not success:
        raise ValueError("Lỗi mã hóa ảnh sang Base64.")
    
    encoded_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:{mime_type};base64,{encoded_str}"


def read_and_normalize_image(image_bytes: bytes, target_size: int = 512) -> np.ndarray:
    """
    Đọc dữ liệu byte ảnh, chuyển sang Grayscale, chuẩn hóa Min-Max về uint8 [0, 255]
    và resize về target_size x target_size.
    """
    validate_image(image_bytes)
    nparr = np.frombuffer(image_bytes, np.uint8)
    # Đọc ảnh giữ nguyên độ sâu nếu có (hoặc grayscale)
    img_raw = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

    if img_raw is None:
        raise ValueError("Không thể giải mã dữ liệu ảnh. Vui lòng kiểm tra định dạng file.")

    # Xử lý kênh màu nếu ảnh có nhiều kênh
    if len(img_raw.shape) == 3:
        if img_raw.shape[2] == 4:
            # RGBA
            gray = cv2.cvtColor(img_raw, cv2.COLOR_BGRA2GRAY)
        else:
            # BGR
            gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_raw

    # Chuẩn hóa Min-Max dải động về uint8 [0, 255]
    return preprocess_xray(gray, (target_size, target_size))


def compute_metrics(original: np.ndarray, processed: np.ndarray, exec_time_ms: float, is_reference: bool = False) -> dict:
    """
    Tính 6 chỉ số định lượng:
    1. Entropy (Shannon Entropy - bits)
    2. Std (Độ tương phản RMS)
    3. Variance of Laplacian (Độ sắc nét biên)
    4. Noise (Độ nhiễu tần số cao ước lượng = std(img - Gaussian3x3))
    5. PSNR (dB) so với ảnh gốc
    6. SSIM so với ảnh gốc
    Kèm thời gian thực thi (ms) và histogram 256 mức.
    """
    # 1. Entropy
    ent = float(shannon_entropy(processed))

    # 2. RMS Contrast (Std)
    rms_contrast = float(np.std(processed))

    # 3. Variance of Laplacian (Độ sắc nét)
    lap = cv2.Laplacian(processed, cv2.CV_64F)
    sharpness = float(lap.var())

    # 4. High-frequency Noise estimation
    smoothed = cv2.GaussianBlur(processed, (3, 3), 0)
    noise_residual = processed.astype(np.float64) - smoothed.astype(np.float64)
    noise_est = float(np.std(noise_residual))

    # 5. PSNR & 6. SSIM
    if is_reference:
        psnr_val = None
        ssim_val = 1.0000
    else:
        try:
            psnr_val = float(peak_signal_noise_ratio(original, processed, data_range=255))
        except Exception:
            psnr_val = 0.0

        try:
            ssim_val = float(structural_similarity(original, processed, data_range=255))
        except Exception:
            ssim_val = 0.0

    # 7. Histogram 256 bins
    hist = cv2.calcHist([processed], [0], None, [256], [0, 256]).flatten()
    # Normalize hist for easier graph reading if desired, or keep raw counts
    hist_list = [int(v) for v in hist]

    return {
        "entropy": round(ent, 4),
        "std": round(rms_contrast, 2),
        "sharpness": round(sharpness, 2),
        "noise": round(noise_est, 2),
        "psnr": round(psnr_val, 2) if psnr_val is not None else "Ref (Gốc)",
        "ssim": round(ssim_val, 4),
        "time_ms": round(exec_time_ms, 2),
        "hist": hist_list
    }


def compute_sobel_and_canny(img, canny_low=50, canny_high=150):
    _, _, sobel, canny = compute_sobel_canny(img, canny_low, canny_high)
    return sobel, canny


def create_red_overlay(base_img: np.ndarray, canny_mask: np.ndarray, color_rgb=(255, 0, 0)) -> np.ndarray:
    """
    Tạo ảnh RGB với biên Canny màu đỏ (#FF3B30) phủ lên ảnh xám base_img.
    """
    rgb_base = cv2.cvtColor(base_img, cv2.COLOR_GRAY2RGB)
    
    # Gán màu đỏ cho các điểm biên
    edge_indices = canny_mask > 0
    rgb_base[edge_indices] = color_rgb
    
    return rgb_base


def crop_roi(img: np.ndarray, x: int, y: int, size: int) -> np.ndarray:
    """
    Cắt vùng ROI kích thước size x size bắt đầu từ tọa độ (x, y) trên ảnh 512x512.
    """
    h, w = img.shape[:2]
    # Ràng buộc an toàn
    size = max(32, min(size, min(h, w)))
    x = max(0, min(x, w - size))
    y = max(0, min(y, h - size))
    return img[y:y + size, x:x + size]


def draw_roi_box(img_gray: np.ndarray, x: int, y: int, size: int, color_rgb=(255, 0, 0), thickness=2) -> np.ndarray:
    """
    Vẽ khung đỏ ROI trên nền ảnh gốc (trả về ảnh RGB).
    """
    h, w = img_gray.shape[:2]
    size = max(32, min(size, min(h, w)))
    x = max(0, min(x, w - size))
    y = max(0, min(y, h - size))

    annotated = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(annotated, (x, y), (x + size, y + size), color_rgb, thickness)
    
    # Vẽ góc tiêu cự góc ngắm phong cách PACS y tế
    marker_len = 12
    # Góc trên trái
    cv2.line(annotated, (x, y), (x + marker_len, y), (0, 240, 255), 2)
    cv2.line(annotated, (x, y), (x, y + marker_len), (0, 240, 255), 2)
    # Góc dưới phải
    cv2.line(annotated, (x + size, y + size), (x + size - marker_len, y + size), (0, 240, 255), 2)
    cv2.line(annotated, (x + size, y + size), (x + size, y + size - marker_len), (0, 240, 255), 2)
    
    # Nhãn ROI
    label = f"ROI [{x},{y}:{size}]"
    cv2.putText(annotated, label, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 1, cv2.LINE_AA)

    return annotated


def process_xray_pipeline(
    image_bytes: bytes,
    filter_type: str = 'gaussian',
    kernel_size: int = 3,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    unsharp_amount: float = 1.0,
    canny_low: int = 50,
    canny_high: int = 150,
    roi_x: int = 200,
    roi_y: int = 200,
    roi_size: int = 128
) -> dict:
    """
    Toàn bộ quy trình xử lý ảnh X-quang:
    1. Đọc & chuẩn hóa Min-Max
    2. Chạy P0 (Global HE)
    3. Chạy P1 (CLAHE)
    4. Chạy P2 Pipeline: Lọc -> CLAHE -> Unsharp Masking
    5. Phát hiện biên Sobel, Canny, Overlay
    6. Cắt Zoom ROI
    7. Tính toán định lượng & đo đạc thời gian
    """
    params = normalize_parameters({
        "filter_type": filter_type, "kernel_size": kernel_size, "clip_limit": clip_limit,
        "tile_size": tile_size, "unsharp_amount": unsharp_amount,
        "canny_low": canny_low, "canny_high": canny_high,
        "roi_x": roi_x, "roi_y": roi_y, "roi_size": roi_size,
    })
    filter_type, k = params["filter_type"], params["kernel_size"]
    clip_limit, tile_size = params["clip_limit"], params["tile_size"]
    amount = params["unsharp_amount"]
    canny_low, canny_high = params["canny_low"], params["canny_high"]
    roi_x, roi_y, roi_size = params["roi_x"], params["roi_y"], params["roi_size"]
    t0 = time.perf_counter()
    img_orig = read_and_normalize_image(image_bytes)
    prep_time = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    img_p0 = pipeline_p0(img_orig)
    time_p0 = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    img_p1 = pipeline_p1(img_orig, clip_limit, (tile_size, tile_size))
    time_p1 = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    step1_denoise, step2_clahe, img_p2 = pipeline_p2(
        img_orig, k, clip_limit, (tile_size, tile_size), amount,
        return_steps=True, filter_type=filter_type)
    time_p2 = (time.perf_counter() - t0) * 1000

    # 4. Biên và Overlay
    orig_sobel, orig_canny = compute_sobel_and_canny(img_orig, canny_low, canny_high)
    p2_sobel, p2_canny = compute_sobel_and_canny(img_p2, canny_low, canny_high)

    orig_overlay = create_red_overlay(img_orig, orig_canny)
    p2_overlay = create_red_overlay(img_p2, p2_canny)

    # 5. ROI
    annotated_orig = draw_roi_box(img_orig, roi_x, roi_y, roi_size)
    roi_orig = crop_roi(img_orig, roi_x, roi_y, roi_size)
    roi_p0 = crop_roi(img_p0, roi_x, roi_y, roi_size)
    roi_p1 = crop_roi(img_p1, roi_x, roi_y, roi_size)
    roi_p2 = crop_roi(img_p2, roi_x, roi_y, roi_size)

    # 6. Tính chỉ số định lượng
    metrics_orig = compute_metrics(img_orig, img_orig, prep_time, is_reference=True)
    metrics_p0 = compute_metrics(img_orig, img_p0, time_p0, is_reference=False)
    metrics_p1 = compute_metrics(img_orig, img_p1, time_p1, is_reference=False)
    metrics_p2 = compute_metrics(img_orig, img_p2, time_p2, is_reference=False)

    # 7. Đóng gói kết quả Base64
    result = {
        "pipeline_version": PIPELINE_VERSION,
        "images": {
            # Tab 1: So sánh toàn cảnh & ROI
            "orig_full": encode_image_to_base64(annotated_orig, is_rgb=True),
            "orig_raw": encode_image_to_base64(img_orig),
            "p0_full": encode_image_to_base64(img_p0),
            "p1_full": encode_image_to_base64(img_p1),
            "p2_full": encode_image_to_base64(img_p2),
            "roi_orig": encode_image_to_base64(roi_orig),
            "roi_p0": encode_image_to_base64(roi_p0),
            "roi_p1": encode_image_to_base64(roi_p1),
            "roi_p2": encode_image_to_base64(roi_p2),

            # Tab 2: Các bước giải phẫu Pipeline P2
            "p2_step0": encode_image_to_base64(img_orig),
            "p2_step1": encode_image_to_base64(step1_denoise),
            "p2_step2": encode_image_to_base64(step2_clahe),
            "p2_step3": encode_image_to_base64(img_p2),

            # Tab 3: Biên & Overlay
            "orig_sobel": encode_image_to_base64(orig_sobel),
            "orig_canny": encode_image_to_base64(orig_canny),
            "orig_overlay": encode_image_to_base64(orig_overlay, is_rgb=True),
            "p2_sobel": encode_image_to_base64(p2_sobel),
            "p2_canny": encode_image_to_base64(p2_canny),
            "p2_overlay": encode_image_to_base64(p2_overlay, is_rgb=True),
        },
        "metrics": {
            "orig": metrics_orig,
            "p0": metrics_p0,
            "p1": metrics_p1,
            "p2": metrics_p2
        },
        "roi_box": {
            "x": roi_x,
            "y": roi_y,
            "size": roi_size
        },
        "params": {
            "filter_type": filter_type,
            "kernel_size": k,
            "clip_limit": clip_limit,
            "tile_size": tile_size,
            "unsharp_amount": amount,
            "canny_low": canny_low,
            "canny_high": canny_high
        }
    }

    return result


def compute_all_metrics(img, ref_img):
    """Notebook naming adapter; calculations are shared with the web."""
    reference = img is ref_img
    metrics = compute_metrics(ref_img, img, 0, is_reference=reference)
    names = {'entropy':'Entropy','std':'Std','sharpness':'Var_Laplacian',
             'noise':'Noise','psnr':'PSNR','ssim':'SSIM'}
    result = {name: metrics[key] for key,name in names.items()}
    if reference:
        result['PSNR'] = np.nan
    return result
