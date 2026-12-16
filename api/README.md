# Waste Classification API (FastAPI)

A local web service that classifies a photo of waste into **cardboard, glass, metal, paper, plastic or trash**.
It serves the models compared in the project and lets the user choose which one to use.

## Folder structure
```
project/
├── api/
│   ├── app.py              # the FastAPI application
│   ├── requirements.txt
│   └── test_client.py      # small script to test the API
├── models/                 # trained weights (download them, see below)
│   ├── convnext_tiny.pth
│   ├── convnext_tiny_int8.onnx
│   ├── efficientnet_b0.pth
│   ├── mobilenet_v2.pth
│   ├── resnet50.pth
│   ├── vgg16.pth
│   └── densenet121.pth
└── data/
    └── preprocessing_config.json   # classes, image size and normalization used in training
```
The service loads **every file it finds** in `models/` once, when it starts. Missing files are simply skipped
(you do not need all the models). `vgg16.pth` is large (about 537 MB); you can leave it out.

## 1. Install
Python 3.10 or newer is recommended.
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows      (Mac/Linux: source .venv/bin/activate)
pip install -r api/requirements.txt
```
> If you only want the quantized ONNX model, `torch` and `torchvision` are not needed.

## 2. Run
From the **project root** (the folder that contains `api/`, `models/` and `data/`):
```bash
uvicorn api.app:app --port 8000
```
To load only some models (faster start): 
```bash
set API_MODELS=convnext_tiny,mobilenet_v2        # Windows   (Mac/Linux: export API_MODELS=...)
uvicorn api.app:app --port 8000
```

## 3. Test with Swagger UI
Open **http://127.0.0.1:8000/docs** in the browser:
1. Open `POST /predict` and click **Try it out**.
2. Choose an image file, choose the model in the dropdown, and click **Execute**.
3. The response contains the **top-3 classes with confidence scores**.

## Endpoints
| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Service status, loaded models, and why a model is unavailable |
| GET | `/models` | The models you can choose from |
| POST | `/predict?model=<name>` | Upload an image, get the top-3 predictions |

Model names: `convnext_tiny` (default, best accuracy), `convnext_tiny_int8` (quantized ONNX), `efficientnet_b0`,
`mobilenet_v2`, `resnet50`, `vgg16`, `densenet121`.

Example response:
```json
{
  "model": "convnext_tiny",
  "filename": "bottle.jpg",
  "predictions": [
    {"label": "glass", "confidence": 0.9731},
    {"label": "plastic", "confidence": 0.0198},
    {"label": "metal", "confidence": 0.0042}
  ],
  "inference_ms": 85.3
}
```

## Input validation (clear error messages)
| Problem | Status |
|---|---|
| Not a JPEG/PNG/WEBP/BMP file | 415 |
| Empty file | 400 |
| Corrupted file / not an image | 400 |
| File larger than 10 MB | 413 |
| Unknown model name | 422 |
| Model chosen but not loaded (file missing) | 503 (the message says why and lists the available models) |

## Test from the command line
```bash
python api/test_client.py path/to/image.jpg                      # default model
python api/test_client.py path/to/image.jpg --model mobilenet_v2
python api/test_client.py path/to/image.jpg --all                # compare all loaded models
```

## How it works
- **Models are loaded once at startup**, not on every request.
- The uploaded image goes through the **same preprocessing as in training**: CLAHE (OpenCV) on the L channel,
  resize to 224x224, ImageNet normalization.
- The output logits are converted to probabilities with softmax and the 3 largest are returned.
