"""
Send an image to the running API and print the top-3 predictions.

Usage (the server must be running):
    python api/test_client.py path/to/image.jpg
    python api/test_client.py path/to/image.jpg --model mobilenet_v2
    python api/test_client.py path/to/image.jpg --all        # try every available model
"""
import argparse
import requests

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("--model", default="convnext_tiny")
parser.add_argument("--all", action="store_true", help="test every loaded model")
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()

if args.all:
    names = requests.get(f"{args.url}/health").json()["models_loaded"]
else:
    names = [args.model]

for name in names:
    with open(args.image, "rb") as f:
        r = requests.post(f"{args.url}/predict", params={"model": name}, files={"file": f})
    if r.status_code == 200:
        j = r.json()
        top = ", ".join(f"{p['label']} {p['confidence']:.2f}" for p in j["predictions"])
        print(f"{name:<20s} {j['inference_ms']:7.1f} ms | {top}")
    else:
        print(f"{name:<20s} ERROR {r.status_code}: {r.json().get('detail')}")
