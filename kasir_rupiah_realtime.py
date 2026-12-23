"""
Kasir Rupiah Realtime - deteksi nominal uang kertas dengan YOLO + OpenCV.

Instalasi (sekali saja, di laptop):
    pip install ultralytics opencv-python

Menjalankan:
    python kasir_rupiah_realtime.py --model best_yolov8n.pt               # webcam bawaan
    python kasir_rupiah_realtime.py --model best_yolov8n.pt --source 1    # webcam eksternal
    python kasir_rupiah_realtime.py --model best_yolov8n.pt --source video.mp4 --save demo.mp4

Tombol: q = keluar, s = simpan tangkapan layar.
"""
import argparse
import re
import time
from collections import Counter, deque

import cv2
from ultralytics import YOLO

WARNA = {  # BGR per nominal
    1000: (128, 128, 128), 2000: (200, 120, 60), 5000: (40, 120, 200),
    10000: (180, 60, 160), 20000: (60, 170, 60), 50000: (200, 140, 30), 100000: (40, 40, 220),
}


def nominal(label):
    """'Rp10000' -> 10000"""
    return int(re.sub(r"\D", "", label))


def rupiah(n):
    return "Rp" + f"{n:,}".replace(",", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best_yolov8n.pt")
    ap.add_argument("--source", default="0", help="indeks webcam (0, 1, ...) atau path video")
    ap.add_argument("--conf", type=float, default=0.609, help="ambang kepercayaan (puncak F1 validasi)")
    ap.add_argument("--iou", type=float, default=0.5, help="ambang IoU NMS")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stabil", type=int, default=5, help="jumlah frame berturut-turut agar total dianggap stabil")
    ap.add_argument("--save", default="", help="simpan video hasil, mis. demo.mp4")
    args = ap.parse_args()

    model = YOLO(args.model)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Sumber video tidak bisa dibuka: {args.source}")

    writer = None
    riwayat = deque(maxlen=args.stabil)   # isi uang (Counter) beberapa frame terakhir
    total_stabil = 0
    fps_halus = 0.0
    fps_log = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()

        hasil = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)[0]

        isi = Counter()
        for box in hasil.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = hasil.names[int(box.cls)]
            n = nominal(label)
            conf = float(box.conf)
            isi[n] += 1
            warna = WARNA.get(n, (0, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
            teks = f"{rupiah(n)} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, y1), warna, -1)
            cv2.putText(frame, teks, (x1 + 3, max(y1 - 5, th)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Stabilisasi: total hanya diperbarui jika isi uang sama pada N frame terakhir
        riwayat.append(tuple(sorted(isi.items())))
        if len(riwayat) == args.stabil and len(set(riwayat)) == 1:
            total_stabil = sum(n * k for n, k in isi.items())

        dt = time.perf_counter() - t0
        fps = 1.0 / dt if dt > 0 else 0.0
        fps_halus = fps if fps_halus == 0 else 0.9 * fps_halus + 0.1 * fps
        fps_log.append(fps)

        # Panel informasi
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {fps_halus:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Lembar: {sum(isi.values())}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"TOTAL: {rupiah(total_stabil)}", (frame.shape[1] - 330, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(frame)

        cv2.imshow("Kasir Rupiah Realtime (q = keluar, s = screenshot)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            nama = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(nama, frame)
            print("Tersimpan:", nama)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if len(fps_log) > 10:
        rata = sum(fps_log[10:]) / len(fps_log[10:])   # abaikan 10 frame pemanasan
        print(f"Rata-rata FPS (tanpa 10 frame awal): {rata:.1f} dari {len(fps_log) - 10} frame")


if __name__ == "__main__":
    main()
