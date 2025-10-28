import os, numpy as np
from ultralytics import YOLO
from pathlib import Path

class UltralyticsBackend:
    def __init__(self, model_path=None, imgsz=640, conf=0.25, iou=0.5):
        self.model_path = model_path or os.environ.get("MODEL_PATH", "models/yolov8n.pt")
        self.model = YOLO(self.model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        # labels if available
        self.labels = None
        labfile = os.environ.get("LABELS_PATH", "configs/labels.txt")
        if os.path.exists(labfile):
            self.labels = [l.strip() for l in open(labfile,"r").read().splitlines() if l.strip()]

    def infer(self, img_bgr):
        res = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)[0]
        dets = []
        if hasattr(res, "boxes") and res.boxes is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            for box, score, c in zip(xyxy, conf, cls):
                dets.append({
                    "cls": int(c),
                    "label": self.labels[c] if (self.labels and c < len(self.labels)) else str(int(c)),
                    "conf": float(score),
                    "xyxy": [float(x) for x in box.tolist()]
                })
        return dets

    def get_labels(self):
        return self.labels or []
