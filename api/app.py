"""
Waste and Recycling Classification API
======================================
A local FastAPI service that serves the models compared in the project.

Run (from the project root, the folder that contains api/, models/ and data/):
    uvicorn api.app:app --port 8000
Then open http://127.0.0.1:8000/docs (Swagger UI) to test it.

What it does
- Loads every available model ONCE at startup (not on every request).
- GET  /health   : is the service alive, which models are loaded.
- GET  /models   : the models you can choose from.
- POST /predict  : upload an image, choose a model, get the top-3 classes with confidence scores.
- Validates the input (file type, size, empty file, corrupted image, unknown model)
  and returns clear error messages.

Preprocessing is exactly the one used for training and testing:
CLAHE (OpenCV, L channel of LAB) -> resize 224x224 -> ImageNet normalization.
"""
import io
import json
import os
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

try:                                   # PyTorch is only needed for the .pth models
    import torch
    import torch.nn as nn
    from torchvision import models as tv_models
except ImportError:                    # the ONNX model still works without it
    torch = None

try:                                   # ONNX Runtime is only needed for the .onnx model
    import onnxruntime as ort
except ImportError:
    ort = None

# --------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("WASTE_ROOT", Path(__file__).resolve().parent.parent))
MODELS_DIR = ROOT / "models"
CONFIG_PATH = ROOT / "data" / "preprocessing_config.json"
MAX_UPLOAD_MB = 10
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

DEFAULT_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def load_preprocessing_config():
    """Read classes, image size and normalization from the shared config used for training."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            cfg = json.load(f)
        return (cfg["classes"], int(cfg["img_size"]),
                cfg["normalization"]["mean"], cfg["normalization"]["std"])
    return DEFAULT_CLASSES, 224, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


CLASSES, IMG_SIZE, _MEAN, _STD = load_preprocessing_config()
MEAN = np.array(_MEAN, dtype=np.float32).reshape(1, 1, 3)
STD = np.array(_STD, dtype=np.float32).reshape(1, 1, 3)
DEVICE = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"


# --------------------------------------------------------------------------- models
class ModelName(str, Enum):
    """The models the user can choose from (they appear as a dropdown in Swagger)."""
    convnext_tiny = "convnext_tiny"
    convnext_tiny_int8 = "convnext_tiny_int8"
    efficientnet_b0 = "efficientnet_b0"
    mobilenet_v2 = "mobilenet_v2"
    resnet50 = "resnet50"
    vgg16 = "vgg16"
    densenet121 = "densenet121"


REGISTRY = {
    "convnext_tiny":      {"kind": "torch", "file": "convnext_tiny.pth",
                           "info": "ConvNeXt-Tiny, best macro-F1 (PyTorch FP32)"},
    "convnext_tiny_int8": {"kind": "onnx", "file": "convnext_tiny_int8.onnx",
                           "info": "ConvNeXt-Tiny quantized to INT8 (ONNX Runtime): 3.3x smaller, runs without PyTorch"},
    "efficientnet_b0":    {"kind": "torch", "file": "efficientnet_b0.pth", "info": "EfficientNet-B0 (PyTorch)"},
    "mobilenet_v2":       {"kind": "torch", "file": "mobilenet_v2.pth", "info": "MobileNetV2 (PyTorch), smallest model"},
    "resnet50":           {"kind": "torch", "file": "resnet50.pth", "info": "ResNet50 (PyTorch)"},
    "vgg16":              {"kind": "torch", "file": "vgg16.pth", "info": "VGG16 (PyTorch), largest model"},
    "densenet121":        {"kind": "torch", "file": "densenet121.pth", "info": "DenseNet121 (PyTorch)"},
}


def build_torch_architecture(name: str):
    """Same architectures and classification heads as in the training notebooks."""
    n = len(CLASSES)
    if name == "resnet50":
        m = tv_models.resnet50(weights=None); m.fc = nn.Linear(m.fc.in_features, n)
    elif name == "densenet121":
        m = tv_models.densenet121(weights=None); m.classifier = nn.Linear(m.classifier.in_features, n)
    elif name == "mobilenet_v2":
        m = tv_models.mobilenet_v2(weights=None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "efficientnet_b0":
        m = tv_models.efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "vgg16":
        m = tv_models.vgg16(weights=None); m.classifier[6] = nn.Linear(m.classifier[6].in_features, n)
    elif name == "convnext_tiny":
        m = tv_models.convnext_tiny(weights=None); m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    else:
        raise ValueError(f"Unknown architecture: {name}")
    return m


def load_torch_model(name: str, path: Path) -> Callable[[np.ndarray], np.ndarray]:
    if torch is None:
        raise RuntimeError("PyTorch is not installed (pip install torch torchvision)")
    model = build_torch_architecture(name)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE).eval()

    def run(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return model(torch.from_numpy(x).to(DEVICE)).cpu().numpy()
    return run


def load_onnx_model(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    if ort is None:
        raise RuntimeError("ONNX Runtime is not installed (pip install onnxruntime)")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def run(x: np.ndarray) -> np.ndarray:
        return session.run(None, {input_name: x})[0]
    return run


LOADED: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}   # models ready to use
LOAD_ERRORS: Dict[str, str] = {}                             # why a model is not available


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs ONCE when the server starts: load the models into memory."""
    wanted = os.environ.get("API_MODELS")            # optional: API_MODELS=convnext_tiny,mobilenet_v2
    names = [n.strip() for n in wanted.split(",")] if wanted else list(REGISTRY)
    for name in names:
        spec = REGISTRY.get(name)
        if spec is None:
            LOAD_ERRORS[name] = "unknown model name"
            continue
        path = MODELS_DIR / spec["file"]
        if not path.exists():
            LOAD_ERRORS[name] = f"file not found: {path}"
            continue
        try:
            t0 = time.time()
            LOADED[name] = load_torch_model(name, path) if spec["kind"] == "torch" else load_onnx_model(path)
            print(f"[startup] loaded {name:<20s} ({time.time() - t0:.1f}s)")
        except Exception as e:                       # keep the server alive if one model fails
            LOAD_ERRORS[name] = f"{type(e).__name__}: {e}"
            print(f"[startup] could not load {name}: {LOAD_ERRORS[name]}")
    print(f"[startup] ready. Models loaded: {list(LOADED)} | device: {DEVICE}")
    yield
    LOADED.clear()


# --------------------------------------------------------------------------- preprocessing
def apply_clahe(img: Image.Image, clip_limit: float = 2.0, tile: int = 8) -> Image.Image:
    """CLAHE on the L channel of LAB (the same OpenCV step used in training)."""
    rgb = np.array(img.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(l)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB))


def preprocess(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 array of shape (1, 3, IMG_SIZE, IMG_SIZE)."""
    img = apply_clahe(img).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# --------------------------------------------------------------------------- API
class Prediction(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    model: str
    filename: Optional[str] = None
    predictions: List[Prediction]
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    device: str
    classes: List[str]
    models_loaded: List[str]
    models_unavailable: Dict[str, str]


class ModelInfo(BaseModel):
    name: str
    type: str
    loaded: bool
    description: str


app = FastAPI(
    title="Waste and Recycling Classification API",
    description=("Upload a photo of a waste item and get the **top-3 predicted classes** "
                 "(cardboard, glass, metal, paper, plastic, trash) with confidence scores. "
                 "Choose which of the compared models to use with the `model` parameter."),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", include_in_schema=False)
def root():
    return {"message": "Waste classification API is running.", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse, summary="Health check")
def health():
    """Tells whether the service is alive and which models are ready."""
    return HealthResponse(
        status="ok" if LOADED else "no_model_loaded",
        device=DEVICE,
        classes=CLASSES,
        models_loaded=list(LOADED),
        models_unavailable=LOAD_ERRORS,
    )


@app.get("/models", response_model=List[ModelInfo], summary="List the available models")
def list_models():
    return [ModelInfo(name=n, type=s["kind"], loaded=n in LOADED, description=s["info"])
            for n, s in REGISTRY.items()]


@app.post("/predict", response_model=PredictResponse, summary="Classify a waste image")
def predict(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WEBP or BMP, max 10 MB)"),
    model: ModelName = Query(ModelName.convnext_tiny, description="Which model to use"),
):
    name = model.value

    # 1. validate the file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Upload a JPEG, PNG, WEBP or BMP image.")

    # 2. validate the size
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"The file is too large. Maximum size is {MAX_UPLOAD_MB} MB.")

    # 3. validate that it is a real image
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The file could not be read as an image (it may be corrupted).")

    # 4. validate that the chosen model is available
    if name not in LOADED:
        reason = LOAD_ERRORS.get(name, "it was not loaded at startup")
        raise HTTPException(status_code=503, detail=f"Model '{name}' is not available: {reason}. "
                                                    f"Available models: {list(LOADED)}")

    # 5. predict
    x = preprocess(img)
    t0 = time.perf_counter()
    logits = LOADED[name](x)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    probs = softmax(logits.astype(np.float64))
    top = np.argsort(probs)[::-1][:3]
    return PredictResponse(
        model=name,
        filename=file.filename,
        predictions=[Prediction(label=CLASSES[i], confidence=round(float(probs[i]), 4)) for i in top],
        inference_ms=round(elapsed_ms, 2),
    )
