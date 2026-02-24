"""
Wagon Recognition System
-------------------------
- YOLOv8 Tracking
- EasyOCR
- Digit-wise majority voting
- Multiple wagons per frame supported
- Order preserved
"""

import cv2
from ultralytics import YOLO
import easyocr
import re
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

# =============================
# CONFIGURATION
# =============================

VIDEO_PATH = "demo1.mp4"
OUTPUT_PATH = "result.mp4"
MODEL_PATH = "yolov8n.pt"   # Replace with your custom model if trained

OCR_CONFIDENCE = 0.5
MAX_MISSING = 15            # Frames before track considered disappeared
MIN_PREDICTIONS = 2         # Minimum detections before finalizing wagon

# =============================
# HELPER FUNCTIONS
# =============================

def is_wagon_number(text):
    clean_text = re.sub(r'[^0-9]', '', text)
    if len(clean_text) == 8:
        return True, clean_text
    return False, None


def digit_wise_vote(predictions):
    """
    Robust digit-wise majority voting for 8-digit wagon numbers
    """
    valid = [p for p in predictions if len(p) == 8 and p.isdigit()]
    if not valid:
        return None

    result = ""
    for i in range(8):
        digits = [p[i] for p in valid]
        most_common_digit = Counter(digits).most_common(1)[0][0]
        result += most_common_digit

    return result


# =============================
# MAIN FUNCTION
# =============================

def main():

    # Initialize models
    detector = YOLO(MODEL_PATH)
    reader = easyocr.Reader(['en'], gpu=False)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    wagon_tracks = {}
    final_wagons = []
    frame_index = 0

    print("Processing started...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = detector.track(frame, persist=True, verbose=False)

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:

                if box.id is None:
                    continue

                track_id = int(box.id[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                roi = frame[max(0, y1):min(height, y2),
                            max(0, x1):min(width, x2)]

                if roi.size == 0:
                    continue

                ocr_res = reader.readtext(roi)

                for (_, text, prob) in ocr_res:
                    if prob > OCR_CONFIDENCE:

                        is_number, clean_number = is_wagon_number(text)

                        if is_number:

                            if track_id not in wagon_tracks:
                                wagon_tracks[track_id] = {
                                    "predictions": [],
                                    "first_seen": frame_index,
                                    "last_seen": frame_index
                                }

                            wagon_tracks[track_id]["predictions"].append(clean_number)
                            wagon_tracks[track_id]["last_seen"] = frame_index

                            cv2.rectangle(frame, (x1, y1), (x2, y2),
                                          (0, 255, 0), 2)

                            cv2.putText(frame, clean_number,
                                        (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.8, (0, 255, 0), 2)

        # Finalize disappeared tracks
        to_delete = []

        for track_id, data in wagon_tracks.items():

            if frame_index - data["last_seen"] > MAX_MISSING:

                if len(data["predictions"]) >= MIN_PREDICTIONS:

                    final_number = digit_wise_vote(data["predictions"])

                    if final_number:
                        final_wagons.append(
                            (data["first_seen"], final_number)
                        )
                        print("FINAL WAGON:", final_number)

                to_delete.append(track_id)

        for tid in to_delete:
            del wagon_tracks[tid]

        out.write(frame)
        frame_index += 1

    cap.release()
    out.release()

    final_wagons.sort(key=lambda x: x[0])

    print("\n========== ORDERED WAGONS ==========")
    for _, wagon in final_wagons:
        print(wagon)

    print("\nProcessing complete.")
    print(f"Saved video to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()