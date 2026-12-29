import shutil
from google.colab import files

# runs/segment 폴더 전체(가중치 + 그래프 + 검증 이미지 모두 포함)를 압축
shutil.make_archive('yolo_train_results', 'zip', 'runs/segment')

# ZIP 파일 1개로 다운로드
files.download('yolo_train_results.zip')