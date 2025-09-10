import cv2
import numpy as np
from io import BytesIO

def np_to_jpeg_bytes(np_img):
    """
    Convert RGB numpy image (H,W,3) to JPEG bytes.
    """
    # convert RGB -> BGR for OpenCV
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    is_success, buffer = cv2.imencode(".jpg", bgr)
    return buffer.tobytes()
