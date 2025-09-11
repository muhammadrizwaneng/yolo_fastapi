from fastapi import FastAPI, UploadFile, File, HTTPException, Query,Request,APIRouter,Depends
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from app.model import get_model, inference_image
from app import utils
from PIL import Image
import io
import numpy as np
from fastapi.templating import Jinja2Templates
# from fastapi.staticfiles import StaticFiles
from . import models
from .database import engine
from app.database import SessionLocal
from sqlalchemy.orm import Session
from ultralytics import YOLO

# Create all tables
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="YOLOv8 FastAPI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
router = APIRouter()

# Dependency for DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Load YOLO model once
# model = get_model("yolov8n.pt")
model = YOLO("runs/detect/train2/weights/best.pt")
# Templates (for web UI)
templates = Jinja2Templates(directory="app/templates")

# Optional: serve static assets (CSS, JS, images)
# app.mount("/static", StaticFiles(directory="app/static"), name="static")

model = None

@app.on_event("startup")
async def startup_event():
    global model
    # load small model by default (yolov8n). Change to yolov8s/m for better accuracy.
    # model = get_model("yolov8n.pt")
    model = get_model("runs/detect/train2/weights/best.pt")

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/ui", response_class=HTMLResponse)
async def ui(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...),conf: float = Query(0.25, ge=0.0, le=1.0), db: Session = Depends(get_db)):
    """
    Upload an image file → run YOLOv8 inference → save results to DB → return JSON.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    # Run YOLO inference
    results = inference_image(model, img, conf=conf)

    # Save detections to DB
    for r in results["detections"]:
        db_obj = models.Detection(
            label=r["label"],
            confidence=r["confidence"],
            bbox=str(r["bbox"]),   # store bbox as string
            image_path=file.filename
        )
        db.add(db_obj)
    db.commit()

    return results
@app.post("/detect/image/annotated")
async def detect_image_annotated(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.0, le=1.0)):
    """
    Upload image and get back annotated image (JPEG) with bounding boxes drawn.
    """
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    np_img = np.array(img)
    results = model(np_img, conf=conf)[0]
    # results[0].plot() returns RGB numpy image with boxes drawn
    annotated = results.plot()
    jpeg_bytes = utils.np_to_jpeg_bytes(annotated)
    return StreamingResponse(io.BytesIO(jpeg_bytes), media_type="image/jpeg")
