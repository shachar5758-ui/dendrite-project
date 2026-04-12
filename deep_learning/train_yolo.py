from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

model = YOLO("yolov8n-seg.pt")  # nano-seg: smallest model, best for tiny datasets

results = model.train(
    data=str(HERE / "annotated_data" / "data.yaml"),
    epochs=100,
    imgsz=640,
    batch=8,
    patience=20,          # early stopping if val loss doesn't improve
    optimizer="AdamW",
    lr0=0.001,
    # Augmentation — important for a 60-image dataset
    fliplr=0.5,
    flipud=0.5,           # dendrites can grow in any direction
    degrees=15,
    hsv_v=0.4,            # brightness variation (mimics SEM exposure differences)
    mosaic=0.5,
    project=str(HERE / "yolo_output"),
    name="training_run",
    save=True,
    plots=True,           # saves training curves and val predictions to results folder
)
