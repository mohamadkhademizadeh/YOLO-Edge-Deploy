import argparse, requests, os
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--url", default="http://localhost:8000/infer")
    args = ap.parse_args()
    with open(args.image, "rb") as f:
        r = requests.post(args.url, files={"file": (os.path.basename(args.image), f, "image/jpeg")})
    print(r.status_code, r.text[:500])
