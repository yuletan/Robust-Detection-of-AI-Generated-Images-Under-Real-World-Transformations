import sys

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
IMAGE_PATH = sys.argv[2] if len(sys.argv) > 2 else None

health = requests.get(f"{BASE_URL}/api/health", timeout=10)
print("health:", health.status_code, health.json())

classes = requests.get(f"{BASE_URL}/api/classes", timeout=10)
print("classes:", classes.json())

if IMAGE_PATH:
    with open(IMAGE_PATH, "rb") as f:
        r = requests.post(
            f"{BASE_URL}/api/predict",
            files={"file": f},
            params={"top_k": 3},
            timeout=60,
        )
    print("predict:", r.status_code, r.json())
else:
    print("pass an image path to test /api/predict: python test_client.py http://127.0.0.1:8000 path/to/img.jpg")
