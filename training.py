# 1. Install & Update Libraries
!pip install -U ultralytics roboflow

import torch
from ultralytics import YOLO
from roboflow import Roboflow
import os
device = 0 if torch.cuda.is_available() else "cpu"
gpu_name = torch.cuda.get_device_name(0) if device == 0 else "CPU (Slow)"
print(f"✅ Training on: {gpu_name}")
rf = Roboflow(api_key="wYAGuI5EJQzitorPCAXV")
project = rf.workspace("tack-hwa-wong-zak5u").project("deeppcb-4dhir")
version = project.version(5)
dataset = version.download("yolov11")
model = YOLO("yolo12s.pt")
model.train(
    data=f"{dataset.location}/data.yaml", # Dynamically finds the path
    epochs=60,
    imgsz=412,
    batch=16,
    device=device,
    name="PCB_Model_v1",
    exist_ok=True
)

print("✨ Training Finished! Check the 'runs' folder in the sidebar for your results.")