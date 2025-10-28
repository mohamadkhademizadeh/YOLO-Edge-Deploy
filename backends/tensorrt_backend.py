import os, numpy as np
# Minimal placeholder wrapper: expects pycuda+TensorRT to be installed.
# For demo purposes, we only provide interface and raise if missing.
class TensorRTBackend:
    def __init__(self, engine_path=None, imgsz=640, conf=0.25, iou=0.5):
        try:
            import tensorrt as trt  # noqa
        except Exception as e:
            raise RuntimeError("TensorRT not available in this environment: " + str(e))
        self.engine_path = engine_path or os.environ.get("MODEL_PATH", "models/yolov8n.engine")
        self.imgsz = imgsz; self.conf=conf; self.iou=iou
        raise NotImplementedError("TensorRT runtime binding not implemented in this minimal demo. Use ONNX or Ultralytics backends.")
