import os, cv2, numpy as np, onnxruntime as ort
from utils.postprocess import xywh2xyxy, nms

class ONNXBackend:
    def __init__(self, model_path=None, imgsz=640, conf=0.25, iou=0.5, providers=None):
        self.model_path = model_path or os.environ.get("MODEL_PATH", "models/yolov8n.onnx")
        self.imgsz = imgsz; self.conf=conf; self.iou=iou
        self.sess = ort.InferenceSession(self.model_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.labels = None
        labfile = os.environ.get("LABELS_PATH", "configs/labels.txt")
        if os.path.exists(labfile):
            self.labels = [l.strip() for l in open(labfile,"r").read().splitlines() if l.strip()]

    def preprocess(self, img_bgr):
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        scale = min(self.imgsz/w, self.imgsz/h)
        nw, nh = int(w*scale), int(h*scale)
        resized = cv2.resize(img, (nw, nh))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized
        x = canvas.transpose(2,0,1).astype(np.float32)/255.0
        x = np.expand_dims(x, 0)
        meta = dict(scale=scale, pad=(0,0), orig_shape=(h,w))
        return x, meta

    def postprocess(self, out, meta):
        # handle common YOLO ONNX: (1, N, 85) or (1, 84, N) or (1, 4+nc, N)
        if isinstance(out, list) or isinstance(out, tuple):
            out = out[0]
        y = out
        if y.ndim == 3 and y.shape[1] == 84:  # (1, 84, N) -> (N,84)
            y = y.transpose(0,2,1)
        y = y[0]
        if y.shape[1] >= 85:
            boxes = y[:, :4]
            scores = y[:, 4:5] * y[:, 5:]
            cls_ids = scores.argmax(axis=1)
            confs = scores.max(axis=1)
        else:
            # fallback: assume already filtered [cx,cy,w,h,conf,cls]
            boxes = y[:, :4]
            confs = y[:, 4]
            cls_ids = y[:, 5].astype(np.int32)
        # to xyxy
        boxes = xywh2xyxy(boxes)
        # scale back
        scale = meta['scale']; h,w = meta['orig_shape']
        boxes[:, [0,2]] /= scale; boxes[:, [1,3]] /= scale
        # filter by conf
        keep = confs >= self.conf
        boxes = boxes[keep]; confs = confs[keep]; cls_ids = cls_ids[keep]
        # nms
        keep_idx = nms(boxes, confs, iou_thres=self.iou)
        boxes = boxes[keep_idx]; confs=confs[keep_idx]; cls_ids=cls_ids[keep_idx]
        dets=[]
        for box,score,c in zip(boxes, confs, cls_ids):
            dets.append({
                "cls": int(c),
                "label": self.labels[c] if (self.labels and int(c) < len(self.labels)) else str(int(c)),
                "conf": float(score),
                "xyxy": [float(x) for x in box.tolist()]
            })
        return dets

    def infer(self, img_bgr):
        x, meta = self.preprocess(img_bgr)
        out = self.sess.run(None, {self.input_name: x})
        return self.postprocess(out[0], meta)

    def get_labels(self):
        return self.labels or []
