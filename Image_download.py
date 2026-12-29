import shutil
from google.colab import files

# 1. 변환된 폴더를 processed_1024_crop.zip 파일로 압축
shutil.make_archive('processed_1024_crop', 'zip', './processed_1024_crop')

# 2. 브라우저를 통해 내 컴퓨터로 즉시 다운로드
files.download('processed_1024_crop.zip')
