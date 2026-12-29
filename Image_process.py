import os
import glob
import rawpy
import cv2
import numpy as np
from tqdm import tqdm

# ==========================================
# 1. 경로 및 전처리 설정 (본인 환경에 맞게 수정)
# ==========================================
INPUT_DIR = "./raw_images"        # 원본 .DNG 파일들이 들어있는 폴더 경로
OUTPUT_DIR = "./processed_1024_crop"  # 변환된 1024x1024 이미지가 저장될 폴더 경로
TARGET_SIZE = 1024                    # 최종 출력 해상도 (1024x1024)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def resize_with_top_crop(image, target_size=1024):
    """
    원본 가로·세로 비율 왜곡 없이 위쪽(상단)을 기준으로 1:1 정사각형 크롭 후
    target_size(1024x1024) 해상도로 리사이즈
    """
    h, w = image.shape[:2]

    if h > w:
        # 세로가 긴 스마트폰 사진: 맨 위(y=0)부터 가로 폭(w)만큼 정사각형 크롭
        # (하단의 삼각대, 바닥, 신발 영역 제거 및 상단 라이조박스 보존)
        cropped = image[0:w, 0:w]
    else:
        # 가로가 긴 사진일 경우: 중앙 기준 정사각형 크롭
        start_x = (w - h) // 2
        cropped = image[0:h, start_x:start_x + h]

    # 축소 시 가느다란 뿌리 픽셀의 끊김과 뭉개짐을 최소화하는 INTER_AREA 보간법 적용
    resized = cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized

def process_dng_folder():
    # 대소문자(.dng, .DNG) 구분 없이 폴더 내 모든 DNG 파일 탐색
    dng_files = sorted(
        list(set(
            glob.glob(os.path.join(INPUT_DIR, "*.dng")) +
            glob.glob(os.path.join(INPUT_DIR, "*.DNG"))
        ))
    )

    if not dng_files:
        print(f"⚠️ '{INPUT_DIR}' 폴더에서 .DNG 파일을 찾지 못했습니다. 경로를 확인해 주세요.")
        return

    print(f"총 {len(dng_files)}개의 DNG 파일을 발견했습니다. 상단 정사각형 크롭 및 1024x1024 변환을 시작합니다...")

    success_count = 0
    for file_path in tqdm(dng_files, desc="DNG 일괄 전처리 중"):
        try:
            # 1. DNG RAW 파일 현상 (Demosaicing)
            with rawpy.imread(file_path) as raw:
                rgb_image = raw.postprocess(
                    use_camera_wb=True,   # 촬영 시 카메라 화이트밸런스 적용
                    no_auto_bright=False, # 어두운 RAW 데이터의 적정 노출 보정
                    output_bps=8          # 8-bit RGB 출력
                )

            # OpenCV 처리를 위해 RGB -> BGR 채널 변환
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

            # 2. 상단 기준 1:1 정사각형 크롭 및 1024x1024 리사이즈
            final_img = resize_with_top_crop(bgr_image, TARGET_SIZE)

            # 3. 압축 손실 없는 무손실 PNG 포맷으로 저장
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            save_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
            cv2.imwrite(save_path, final_img)
            success_count += 1

        except Exception as e:
            print(f"\n❌ 오류 발생 ({os.path.basename(file_path)}): {e}")

    print(f"\n✅ 변환 완료! ({success_count}/{len(dng_files)}장 성공) -> 저장 폴더: '{OUTPUT_DIR}'")

if __name__ == "__main__":
    process_dng_folder()
