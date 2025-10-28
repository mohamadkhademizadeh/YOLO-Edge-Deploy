# YOLO-Edge-Deploy

Production-style **object detection inference server** with multiple backends:
- **Ultralytics** (Python) — works out of the box (default)
- **ONNX Runtime** — CPU-friendly
- **TensorRT** — NVIDIA GPUs / Jetson (via `trtexec` engine)
- **OpenVINO** — Intel CPUs / iGPUs

FastAPI endpoints + Dockerfiles for CPU/GPU, plus a small benchmark client.

---

## Quickstart (Ultralytics backend — easiest)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# start server (Ultralytics backend by default)
uvicorn app.server:app --host 0.0.0.0 --port 8000

# predict
python scripts/client_predict.py --image sample.jpg
# or: curl -X POST -F "file=@sample.jpg" http://localhost:8000/infer
```

> Put your weights in `models/yolov8n.pt` or pass `MODEL_PATH` env.

---

## ONNX backend

1) Export ONNX from Ultralytics:
```bash
python scripts/export_onnx.py --weights models/yolov8n.pt --out models/yolov8n.onnx --imgsz 640
```

2) Run server with ONNX backend:
```bash
export BACKEND=onnx
export MODEL_PATH=models/yolov8n.onnx
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

---

## TensorRT backend (Linux/NVIDIA)

1) Build engine from ONNX:
```bash
python scripts/build_trt.py --onnx models/yolov8n.onnx --engine models/yolov8n.engine
```

2) Serve with TRT:
```bash
export BACKEND=trt
export MODEL_PATH=models/yolov8n.engine
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

> Requires CUDA + TensorRT and `trtexec` in PATH.

---

## OpenVINO backend (Intel)

```bash
pip install openvino
export BACKEND=openvino
export MODEL_PATH=models/yolov8n.onnx   # or OpenVINO IR .xml if converted
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

---

## Docker

CPU image (Ultralytics/ONNX):
```bash
docker build -f docker/Dockerfile.cpu -t yolo-edge-cpu .
docker run --rm -p 8000:8000 -e BACKEND=ultralytics -e MODEL_PATH=models/yolov8n.pt yolo-edge-cpu
```

Jetson/NVIDIA (TensorRT):
```bash
# You must supply a base image with TensorRT (e.g., nvcr.io/nvidia/l4t-ml or tensorrt)
docker build -f docker/Dockerfile.trt -t yolo-edge-trt .
```

---

## Endpoints
- `GET /health` — status + backend info
- `POST /infer` — multipart image -> JSON detections
- `POST /batch_infer` — multiple images (slower demo API)
- `GET /labels` — class names

Output format:
```json
{
  "detections": [
    {"cls": 0, "label": "person", "conf": 0.91, "xyxy": [x1,y1,x2,y2]},
    ...
  ]
}
```

---

## Repo Layout
```
YOLO-Edge-Deploy/
├── app/server.py               # FastAPI + routing
├── backends/
│   ├── ultralytics_backend.py  # default python inference
│   ├── onnx_backend.py         # ONNX Runtime runner
│   ├── tensorrt_backend.py     # TensorRT engine wrapper (lazy import)
│   └── openvino_backend.py     # OpenVINO runner (lazy import)
├── scripts/
│   ├── export_onnx.py          # export YOLO to onnx
│   ├── build_trt.py            # create TensorRT engine via trtexec
│   └── client_predict.py       # small benchmark client
├── docker/
│   ├── Dockerfile.cpu
│   └── Dockerfile.trt
├── utils/postprocess.py        # NMS + format helpers
├── configs/labels.txt          # default COCO labels
├── requirements.txt
└── README.md
```
