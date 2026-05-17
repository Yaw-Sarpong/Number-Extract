import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import cv2
import re
import csv
import sys
from pathlib import Path

import pytesseract

# ✅ If tesseract command is not found, uncomment and set this path:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def normalize_ghana(raw: str) -> str | None:
    raw = raw.strip().replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1").replace("|", "1")
    raw = re.sub(r"[^\d+]", "", raw)
    digits = re.sub(r"\D", "", raw)

    if raw.startswith("+233"):
        return "+233" + digits[3:] if len(digits) == 12 and digits.startswith("233") else None
    if digits.startswith("233"):
        return "+233" + digits[3:] if len(digits) == 12 else None
    if digits.startswith("0") and len(digits) == 10:
        return "+233" + digits[1:]
    return None

def extract_candidates(text: str):
    return re.findall(r"(?:\+?\d[\d\s\-]{7,}\d)", text)

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 31, 5)
    return thr

def ocr(img):
    return pytesseract.image_to_string(img, config="--oem 1 --psm 6")

def extract_from_video(video_path: str, sample_seconds: float):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * sample_seconds)))

    uniques = set()
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % step == 0:
            img = preprocess(frame)
            text = ocr(img)
            for cand in extract_candidates(text):
                norm = normalize_ghana(cand)
                if norm and len(norm) == 13:  # +233 + 9 digits
                    uniques.add(norm)

        idx += 1

    cap.release()
    return uniques

def write_csv(numbers, out_file):
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Phone Number"])
        for n in sorted(numbers):
            w.writerow([n])

def main():
    if len(sys.argv) < 2:
        print('Usage: python extract_ghana_contacts.py "video.mp4"')
        sys.exit(1)

    video = sys.argv[1]
    out = "Processed_Ghana_Contacts.csv"

    print("Pass 1: sampling every 1.0s...")
    nums1 = extract_from_video(video, 1.0)
    print("Unique found:", len(nums1))

    nums_final = nums1
    if len(nums1) < 450:
        print("Low count, Pass 2: sampling every 0.5s...")
        nums2 = extract_from_video(video, 0.5)
        print("Unique found:", len(nums2))
        nums_final = nums2 if len(nums2) > len(nums1) else nums1

    write_csv(nums_final, out)
    print(f"Saved: {out} | Total unique: {len(nums_final)}")

if __name__ == "__main__":
    main()


