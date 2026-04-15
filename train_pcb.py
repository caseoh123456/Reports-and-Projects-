from ultralytics import YOLO

model = YOLO("yolo12s.pt")

model.train(
    data="data.yaml",
    epochs=10,
    imgsz=416,
    batch=4,
    plots=True,
    patience=0,
    lr0=0.01,
    device='cpu'
)