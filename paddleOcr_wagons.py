import re
import argparse
import cv2
from paddleocr import PaddleOCR


def normalize_text(s: str) -> str:
    """Remove spaces and common separators."""
    return re.sub(r"[\s\-_/]", "", s).strip()


def is_wagon_number(s: str) -> bool:
    """Exactly 8 digits."""
    return bool(re.fullmatch(r"\d{8}", s))


def draw_detection(frame, poly, label, color):
    pts = poly.astype("int32").reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
    x, y = int(poly[0][0]), int(poly[0][1]) - 8
    y = max(20, y)
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser("Simple PaddleOCR (GPU) video -> results_raw_full.txt")
    ap.add_argument("--video", required=True, help="Path to input video (mp4/avi)")
    ap.add_argument("--out", default="results_raw_full.txt", help="Output txt file")
    ap.add_argument("--video_out", default="", help="Optional output video path (annotated mp4)")
    ap.add_argument("--gpu", action="store_true", help="Use GPU")
    ap.add_argument("--skip", type=int, default=1, help="Process every Nth frame (1 = every frame)")
    ap.add_argument("--conf", type=float, default=0.5, help="Min confidence threshold")
    ap.add_argument("--resize", type=float, default=1.0, help="Resize factor (e.g., 1.5 for small digits)")
    ap.add_argument("--roi", default="", help="ROI as x1,y1,x2,y2 (optional)")
    ap.add_argument("--lang", default="en", help="OCR language (keep 'en' for digits)")
    ap.add_argument("--max_frames", type=int, default=-1, help="Stop after N processed frames (-1 = all)")
    args = ap.parse_args()

    # ---- PaddleOCR init (simple) ----
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang=args.lang,
        device="gpu:0" if args.gpu else "cpu"
    )

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # ROI parse: "x1,y1,x2,y2"
    roi_box = None
    if args.roi:
        parts = [int(x.strip()) for x in args.roi.split(",")]
        if len(parts) != 4:
            raise ValueError("ROI must be 'x1,y1,x2,y2'")
        roi_box = tuple(parts)

    written = 0
    frame_id = 0
    processed = 0
    writer = None

    with open(args.out, "w", encoding="utf-8") as f:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1

            # optional resize
            if args.resize != 1.0:
                frame = cv2.resize(frame, None, fx=args.resize, fy=args.resize, interpolation=cv2.INTER_LINEAR)

            if args.video_out and writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.video_out, fourcc, fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create output video: {args.video_out}")

            # skip frames for speed
            if args.skip > 1 and (frame_id % args.skip != 0):
                if writer is not None:
                    writer.write(frame)
                continue

            processed += 1
            if args.max_frames != -1 and processed > args.max_frames:
                break

            # optional ROI crop
            work = frame
            roi_offset_x, roi_offset_y = 0, 0
            if roi_box:
                x1, y1, x2, y2 = roi_box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                work = frame[y1:y2, x1:x2].copy()
                roi_offset_x, roi_offset_y = x1, y1

            # OCR on frame (or ROI)
            results = ocr.predict(work)

            if results:
                rec_texts = results[0].get("rec_texts", [])
                rec_scores = results[0].get("rec_scores", [])
                rec_polys = results[0].get("rec_polys", [])
                for text, conf, poly in zip(rec_texts, rec_scores, rec_polys):
                    text_clean = normalize_text(text)

                    if conf < args.conf:
                        continue

                    is_match = is_wagon_number(text_clean)
                    if is_match:
                        f.write(f"Frame: {frame_id}, Clean: '{text_clean}', Confidence: {conf:.3f}\n")
                        written += 1

                    if writer is not None:
                        poly_draw = poly.copy()
                        poly_draw[:, 0] += roi_offset_x
                        poly_draw[:, 1] += roi_offset_y
                        color = (0, 220, 0) if is_match else (0, 200, 255)
                        draw_detection(frame, poly_draw, f"{text_clean} {conf:.2f}", color)

            if writer is not None:
                writer.write(frame)

            if frame_id % 200 == 0:
                print(f"[INFO] frame={frame_id}, processed={processed}, hits={written}")

    cap.release()
    if writer is not None:
        writer.release()
    print(f"[OK] Done. Saved {written} detections to: {args.out}")
    if args.video_out:
        print(f"[OK] Saved annotated video to: {args.video_out}")


if __name__ == "__main__":
    main()

