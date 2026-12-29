!pip install -q ultralytics scikit-image opencv-python-headless matplotlib

import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from skimage.morphology import skeletonize

# ==========================================
# 1. 초기 설정 및 모델 로드 (단일 코드에서 가져온 필수 부분)
# ==========================================
MODEL_PATH = 'best.pt'
REAL_REF_LENGTH_MM = 150.0
IMAGE_DIR = '/content'
IMAGE_EXTENSIONS = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']

model = YOLO(MODEL_PATH)
names = model.names

def calculate_skeleton_length_px(skel_bool):
    """상하좌우 인접(1.0px)과 대각선 인접(1.414px)을 구분하여 곡선 길이 오차 최소화"""
    skel = skel_bool.astype(np.uint8)
    horiz = np.sum(skel[:, :-1] & skel[:, 1:])
    vert = np.sum(skel[:-1, :] & skel[1:, :])
    diag1 = np.sum(skel[:-1, :-1] & skel[1:, 1:])
    diag2 = np.sum(skel[:-1, 1:] & skel[1:, :-1])
    return (horiz + vert) * 1.0 + (diag1 + diag2) * np.sqrt(2)

# ==========================================
# 2. 폴더 내 이미지 목록 수집 및 정렬
# ==========================================
image_files = []
for ext in IMAGE_EXTENSIONS:
    image_files.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
image_files = sorted([f for f in image_files if os.path.basename(f) != 'test_spinach.png'])

print(f"총 {len(image_files)}개의 이미지를 감지했습니다.")
if len(image_files) == 0:
    print("⚠️ 처리할 이미지가 없습니다. 이미지를 업로드했는지 확인해주세요.")

# ==========================================
# 3. 이미지 루프 실행 및 측정
# ==========================================
for img_path in image_files:
    img_name = os.path.basename(img_path)
    print("\n" + "=" * 60)
    print(f" Processing: {img_name}")
    print("=" * 60)

    results = model.predict(
        source=img_path,
        conf=0.12,
        iou=0.50,
        imgsz=1024,
        retina_masks=True,
        verbose=False
    )
    result = results[0]

    orig_img = cv2.imread(img_path)
    if orig_img is None:
        print(f"⚠️ '{img_name}' 파일을 읽을 수 없어 건너뜁니다.")
        continue

    H, W = orig_img.shape[:2]

    mm_per_pixel = None
    best_ref_conf = 0.0
    best_ref_mask = None
    raw_root_masks = []

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()

        for mask, cls_id, conf in zip(masks, classes, confs):
            cls_name = names[cls_id]
            binary_mask = (cv2.resize(mask, (W, H)) > 0.5).astype(np.uint8)

            if cls_name == 'reference' and conf > best_ref_conf:
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_cnt = max(contours, key=cv2.contourArea)
                    rect = cv2.minAreaRect(largest_cnt)
                    ref_pixel_length = max(rect[1])
                    if ref_pixel_length > 0:
                        mm_per_pixel = REAL_REF_LENGTH_MM / ref_pixel_length
                        best_ref_conf = conf
                        best_ref_mask = binary_mask
            elif cls_name == 'root':
                raw_root_masks.append((binary_mask, conf))

    # 중복 마스크 제거 (IoU > 0.5)
    raw_root_masks.sort(key=lambda x: x[1], reverse=True)
    root_masks = []
    for mask, conf in raw_root_masks:
        is_duplicate = False
        for kept_mask, _ in root_masks:
            intersection = np.logical_and(mask, kept_mask).sum()
            min_area = min(mask.sum(), kept_mask.sum())
            if min_area > 0 and (intersection / min_area) > 0.5:
                is_duplicate = True
                break
        if not is_duplicate:
            root_masks.append((mask, conf))

    if mm_per_pixel is None:
        print(f"⚠️ '{img_name}': 'reference'(기준 자)가 검출되지 않아 길이를 계산할 수 없습니다.")
        continue

    print(f"[기준 자 확정] 신뢰도: {best_ref_conf:.3f} | 공간 해상도: 1 px = {mm_per_pixel:.4f} mm")
    print(f"검출된 뿌리 개수: {len(root_masks)}개")

    vis_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    overlay = vis_img.copy()

    if best_ref_mask is not None:
        overlay[best_ref_mask > 0] = [0, 120, 255]

    root_masks.sort(key=lambda item: np.mean(np.where(item[0] > 0)[1]) if np.any(item[0] > 0) else 0)

    for idx, (r_mask, conf) in enumerate(root_masks, start=1):
        overlay[r_mask > 0] = [50, 220, 100]

        skel = skeletonize(r_mask > 0)
        pixel_length = calculate_skeleton_length_px(skel)
        real_length_mm = pixel_length * mm_per_pixel

        print(f"  🌱 뿌리 #{idx} (신뢰도: {conf:.2f}) -> 길이: {real_length_mm:.2f} mm")

        skel_thick = cv2.dilate(skel.astype(np.uint8), np.ones((2, 2), np.uint8))
        overlay[skel_thick > 0] = [255, 0, 0]

        ys, xs = np.where(r_mask > 0)
        if len(xs) > 0:
            label_x, label_y = int(np.min(xs)), max(25, int(np.min(ys)) - 10)
            cv2.putText(
                overlay, f"#{idx}: {real_length_mm:.1f}mm",
                (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
            )

    final_vis = cv2.addWeighted(vis_img, 0.55, overlay, 0.45, 0)
    plt.figure(figsize=(10, 10))
    plt.imshow(final_vis)
    plt.title(f"{img_name} - Root Measurement")
    plt.axis('off')
    plt.show()