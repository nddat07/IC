import cv2, numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
from preprocess import preprocess_for_ocr
import easyocr
import os
import time
import re


model = YOLO("C:/signs_traffic(project)/models/runs/detect/train/weights/best.pt")
models = YOLO("C:/signs_traffic(project)/models/runs/detect/train2/weights/best.pt")   
reader = easyocr.Reader(['vi'])


def group_text_by_lines(ocr_result, y_threshold=25):
    lines = []

    for box, text, conf in ocr_result:
        if not text.strip():
            continue

        y_center = int((box[0][1] + box[2][1]) / 2)
        lines.append((y_center, text))

    lines.sort(key=lambda x: x[0])

    grouped = []
    current_line = []
    current_y = None

    for y, text in lines:
        if current_y is None or abs(y - current_y) < y_threshold:
            current_line.append(text)
            current_y = y
        else:
            grouped.append(" ".join(current_line))
            current_line = [text]
            current_y = y

    if current_line:
        grouped.append(" ".join(current_line))

    return grouped

def fix_time(text):
    text = re.sub(r'\b(\d{1,2})600\b', r'\1h00', text)
    text = re.sub(r'\b(\d{1,2})15\b', r'\1h15', text)
    text = re.sub(r'\b(\d{1,2})45\b', r'\1h45', text)
    text = re.sub(r'\b(\d{1,2})30\b', r'\1h30', text)

    return text

def fix_text(text):
    text = fix_time(text)

    replace_map = {
        "0": "O",
        "|": "1",
        ":": "h",
        "i": "1",
        "l": "1",
        "S": "5",
    }

    for w, c in replace_map.items():
        text = text.replace(w, c)

    return text

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.7)
    results2 = models(frame, conf=0.7)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            class_name = model.names[cls]

            if class_name != "Sup_Traffic_Signs":
                continue  

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            h, w = frame.shape[:2]
            pad = 15
            x1p = max(0, x1 - pad)
            y1p = max(0, y1 - pad)
            x2p = min(w, x2 + pad)
            y2p = min(h, y2 + pad)

            crop = frame[y1p:y2p, x1p:x2p]
            if crop.size == 0:
                continue

            crop = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3,3), 0)
            thresh = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31, 5
            )


            ocr_result = reader.readtext(
                thresh,
                allowlist="1234567890hH:- ")
            
            lines = group_text_by_lines(ocr_result)
            lines = [fix_text(line) for line in lines]
            text = "\n".join(lines)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if text.strip():
                y_offset = y2 + 50
                for line in text.split("\n"):
                    cv2.putText(
                        frame,
                        line,
                        (x1, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )
                    y_offset -= 22

    for r2 in results2:
        for box in r2.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])

            label = models.names[cls]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
            y_offset_2 = y1 - 5
            cv2.putText(
                frame,
                label,
                (x1, y_offset_2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2
            )


    cv2.imshow("Traffic Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  
        break

cap.release()
cv2.destroyAllWindows()
