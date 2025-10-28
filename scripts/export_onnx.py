import argparse, os
from ultralytics import YOLO
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/yolov8n.pt")
    ap.add_argument("--out", default="models/yolov8n.onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    model = YOLO(args.weights)
    model.export(format="onnx", imgsz=args.imgsz, opset=12, dynamic=False, optimize=True)
    # Ultralytics writes to ./runs/; find the ONNX and move to desired path
    import glob, shutil
    files = sorted(glob.glob("runs/onnx/*/*.onnx"), key=os.path.getmtime)
    if not files:
        raise SystemExit("ONNX export not found")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shutil.copy2(files[-1], args.out)
    print("Saved ONNX ->", args.out)
