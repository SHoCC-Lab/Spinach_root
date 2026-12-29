from ultralytics import YOLO

# 1. YOLO11 Segmentation 모델 불러오기 (중형 모델 m 권장)
model = YOLO('yolo11m-seg.pt')

# 2. 학습 시작 (dataset.location 경로를 자동으로 불러옴)
results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=100,          # 전체 데이터 100회 반복 학습
    imgsz=1024,          # 미세한 유근/뿌리 보존을 위한 고해상도 설정
    batch=8,             # T4 GPU 메모리 안전 기준
    overlap_mask=False,  # 객체별 마스크 분리 유지
    scale=0.15,          # 크기 왜곡 최소화
    patience=25          # 25회 동안 성능 향상이 없으면 조기 종료하여 과적합 방지
)