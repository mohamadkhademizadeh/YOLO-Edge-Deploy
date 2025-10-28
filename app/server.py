from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import os, io, cv2, numpy as np

BACKEND = os.environ.get("BACKEND", "ultralytics").lower()
MODEL_PATH = os.environ.get("MODEL_PATH", "models/yolov8n.pt")

def load_backend():
    if BACKEND == "onnx":
        from backends.onnx_backend import ONNXBackend
        return ONNXBackend(MODEL_PATH)
    if BACKEND == "trt":
        from backends.tensorrt_backend import TensorRTBackend
        return TensorRTBackend(MODEL_PATH)
    if BACKEND == "openvino":
        from backends.openvino_backend import OpenVINOBackend
        return OpenVINOBackend(MODEL_PATH)
    else:
        from backends.ultralytics_backend import UltralyticsBackend
        return UltralyticsBackend(MODEL_PATH)

app = FastAPI(title="YOLO Edge Deploy", version="0.1.0")
runner = load_backend()

@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND, "model": MODEL_PATH}

@app.get("/labels")
def labels():
    return {"labels": runner.get_labels()}

@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    try:
        data = await file.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image")
        dets = runner.infer(img)
        return {"detections": dets}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/batch_infer")
async def batch_infer(files: list[UploadFile]):
    out = []
    for f in files:
        try:
            arr = np.frombuffer(await f.read(), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None: 
                raise ValueError("decode fail")
            out.append({"file": f.filename, "detections": runner.infer(img)})
        except Exception as e:
            out.append({"file": f.filename, "error": str(e)})
    return {"results": out}
