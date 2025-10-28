import argparse, os, subprocess, shutil
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--engine", default="models/yolov8n.engine")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args()
    trtexec = shutil.which("trtexec")
    if not trtexec:
        raise SystemExit("trtexec not found in PATH")
    cmd = [trtexec, f"--onnx={args.onnx}", f"--saveEngine={args.engine}", "--workspace=4096"]
    if args.fp16: cmd.append("--fp16")
    if args.int8: cmd.append("--int8")
    print(">", " ".join(cmd))
    subprocess.check_call(cmd)
    print("Saved engine ->", args.engine)
