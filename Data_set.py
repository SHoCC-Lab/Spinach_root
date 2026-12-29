!pip install -q roboflow ultralytics

!pip install roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="pbFR7Ul6R8DUmWZufxvB")
project = rf.workspace("jayatas-workspace").project("spinach_root_12-09_3")
version = project.version(1)
dataset = version.download("yolov11")