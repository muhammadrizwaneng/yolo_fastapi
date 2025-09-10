# YOLOv8 FastAPI
Endpoints:
- GET / -> health
- POST /detect/image -> JSON detections (form field "file")
- POST /detect/image/annotated -> returns annotated JPEG

Run locally:
1. Activate venv
2. pip install -r requirements.txt
3. uvicorn app.main:app --reload --host 0.0.0.0 --port 8000