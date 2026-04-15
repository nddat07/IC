import cv2
import numpy as np

def crop_image(frame, bbox):
    x1, y1, x2, y2 = bbox

    h, w = frame.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    crop = frame[y1:y2, x1:x2]
    return crop

def resize_image(img, scale=2.0):
    return cv2.resize(
        img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def binarize_image(gray):
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )
    return binary

def morphological_process(binary):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (2, 2)
    )

    processed = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )
    return processed
