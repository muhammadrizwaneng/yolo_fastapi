from ultralytics import YOLO
import numpy as np
from PIL import Image

def get_model(weights: str = "yolov8n.pt"):
    """
    Load YOLO model. Uses ultralytics.YOLO API.
    weights can be "yolov8n.pt" (downloads automatically) or a local path.
    """
    model = YOLO(weights)
    return model

def inference_image(model, pil_image: Image.Image, conf: float = 0.25):
    """
    Run YOLO inference on a PIL image.
    Returns JSON-friendly dict with detections.
    """
    np_img = np.array(pil_image)  # RGB
    results = model(np_img, conf=conf)[0]  # get first/only result
    detections = []

    if hasattr(results, "boxes") and results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()      # (n,4) x1,y1,x2,y2
        scores = results.boxes.conf.cpu().numpy()    # (n,)
        classes = results.boxes.cls.cpu().numpy().astype(int)  # (n,)
        for bbox, score, cls in zip(boxes, scores, classes):
            detections.append({
                "bbox": [float(b) for b in bbox],   # [x1,y1,x2,y2]
                "confidence": float(score),
                "class_id": int(cls),
                "label": model.names[int(cls)]
            })

    return {"detections": detections}
