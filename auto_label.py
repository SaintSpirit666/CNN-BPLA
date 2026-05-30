"""
auto_label.py — Автоматическая разметка данных с помощью модели-учителя
=======================================================================
Использует мощную модель (например, YOLOv8x) для разметки новых видео или изображений.
Результат можно использовать для дообучения маленьких моделей (дистилляция).

Запуск:
    python auto_label.py --teacher yolov8x.pt --source raw_video.mp4 --conf 0.6
"""

import argparse
import os
import shutil
from pathlib import Path
from ultralytics import YOLO
import cv2

def auto_label(teacher_path: str, source: str, output_dir: str, imgsz: int, conf: float):
    print(f"\n[AUTO-LABEL] Загрузка учителя: {teacher_path}")
    model = YOLO(teacher_path)

    source_path = Path(source)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Создаем структуру YOLO датасета
    img_out = out_path / "images"
    lbl_out = out_path / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    print(f"[AUTO-LABEL] Обработка: {source}")

    # Запуск предикта с сохранением txt (лейблов)
    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        save_txt=True,
        save=False,
        project=str(out_path),
        name="predict_temp",
        exist_ok=True
    )

    # YOLO сохраняет результаты в project/name/labels
    temp_labels = out_path / "predict_temp" / "labels"

    # Перемещаем изображения и лейблы в финальную структуру
    if source_path.is_dir():
        for img_p in source_path.glob("*"):
            if img_p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                shutil.copy2(img_p, img_out / img_p.name)
                lbl_p = temp_labels / f"{img_p.stem}.txt"
                if lbl_p.exists():
                    shutil.copy2(lbl_p, lbl_out / lbl_p.name)
                else:
                    # Создаем пустой файл для негатива, если ничего не найдено
                    (lbl_out / f"{img_p.stem}.txt").touch()
    else:
        # Для видео: нарезаем на кадры и размечаем
        cap = cv2.VideoCapture(source)
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            if frame_idx % 5 == 0: # Каждые 5 кадров для разнообразия
                stem = f"vid_{source_path.stem}_{frame_idx:06d}"
                img_p = img_out / f"{stem}.jpg"
                cv2.imwrite(str(img_p), frame)

                # Инференс для конкретного кадра
                res = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
                if len(res.boxes) > 0:
                    res.save_txt(str(lbl_out / f"{stem}.txt"))
                else:
                    # Создаем пустой файл для негатива, если ничего не найдено
                    (lbl_out / f"{stem}.txt").touch()
            frame_idx += 1
        cap.release()

    # Очистка временной папки
    if (out_path / "predict_temp").exists():
        shutil.rmtree(out_path / "predict_temp")

    print(f"\n[✓] Разметка завершена. Данные в: {out_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", type=str, required=True, help="Путь к модели-учителю")
    p.add_argument("--source",  type=str, required=True, help="Путь к изображениям или видео")
    p.add_argument("--output",  type=str, default="datasets/auto_labeled", help="Выходная папка")
    p.add_argument("--imgsz",   type=int, default=1280)
    p.add_argument("--conf",    type=float, default=0.5)
    args = p.parse_args()

    auto_label(args.teacher, args.source, args.output, args.imgsz, args.conf)
