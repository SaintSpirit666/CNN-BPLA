"""
track.py — Трекинг БПЛА: стандартный режим + SAHI для мелких объектов
======================================================================
Стандартный режим: YOLOv8 + BoTSORT (как было)
SAHI режим:        тайловая детекция → supervision ByteTrack
                   — находит дроны размером 5-15px которые стандарт пропускает

Установка SAHI:
    pip install sahi supervision

Запуск:
    # Стандартный (быстрее)
    python track.py --source video.mp4 --weights best.pt

    # SAHI режим (точнее для мелких дронов)
    python track.py --source video.mp4 --weights best.pt --sahi

    # SAHI с настройкой тайлов
    python track.py --source video.mp4 --weights best.pt --sahi --slice-size 512 --overlap 0.25
"""

import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO


# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ ФИЛЬТРОВ
# ══════════════════════════════════════════════════════════════════════════════

FILTER_CONFIG = {
    # Максимальная доля площади кадра
    # Дрон редко занимает > 8% кадра (если только не в упор)
    "max_area_ratio":   0.08,

    # Соотношение сторон: max/min стороны bbox
    # Дрон ≈ квадратный (1.0–1.8), человек высокий (2.5+)
    "max_aspect_ratio": 2.0,

    # Минимальная сторона bbox в пикселях
    # При 1280px дрон на горизонте — ~10-15px
    "min_box_px":       5,

    # Минимальная уверенность (второй барьер после conf модели)
    # Для 95% точности лучше держать повыше, чтобы избежать FP
    "min_conf":         0.45,
}


# ══════════════════════════════════════════════════════════════════════════════
# УТИЛИТЫ ОТРИСОВКИ
# ══════════════════════════════════════════════════════════════════════════════

def get_color(track_id: int) -> tuple:
    np.random.seed(int(track_id) % 256)
    return tuple(int(c) for c in np.random.randint(80, 230, 3))


def draw_trail(frame, trail: list, color: tuple, thickness: int = 2):
    for i in range(1, len(trail)):
        if trail[i - 1] is None or trail[i] is None:
            continue
        alpha = i / len(trail)
        c = tuple(int(ch * alpha) for ch in color)
        cv2.line(frame, trail[i - 1], trail[i], c, thickness)


def draw_box(frame, box, track_id, conf: float, label_prefix: str = "UAV"):
    x1, y1, x2, y2 = map(int, box)
    # Клампим к границам кадра
    H, W = frame.shape[:2]
    x1, x2 = max(0, x1), min(W - 1, x2)
    y1, y2 = max(0, y1), min(H - 1, y2)

    color = get_color(track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"{label_prefix} #{track_id}  {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    bg_y1 = max(0, y1 - th - 6)
    cv2.rectangle(frame, (x1, bg_y1), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, max(th, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_hud(frame, n_uav: int, mode: str = ""):
    color = (0, 220, 60) if n_uav == 0 else (0, 50, 255)
    text  = f"БПЛА: {n_uav}"
    if mode:
        text += f"  [{mode}]"
    cv2.putText(frame, text, (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)


# ══════════════════════════════════════════════════════════════════════════════
# ФИЛЬТР ЛОЖНЫХ СРАБАТЫВАНИЙ
# ══════════════════════════════════════════════════════════════════════════════

def is_valid_detection(
    box,
    frame_h: int,
    frame_w: int,
    conf: float = 1.0,
) -> tuple[bool, str]:
    """
    Проверяет bbox на соответствие характеристикам дрона.

    Исправления по сравнению с предыдущей версией:
    - Клампинг координат к границам кадра перед вычислениями
    - min_box_px проверяется по обеим сторонам независимо
    - Добавлена проверка минимальной уверенности
    - Проверка валидности самого bbox (w>0, h>0)
    """
    x1, y1, x2, y2 = (float(v) for v in box)

    # ── Клампинг к границам кадра ─────────────────────────────────────────
    x1 = max(0.0, min(x1, frame_w))
    y1 = max(0.0, min(y1, frame_h))
    x2 = max(0.0, min(x2, frame_w))
    y2 = max(0.0, min(y2, frame_h))

    w = x2 - x1
    h = y2 - y1

    # ── Валидность bbox ───────────────────────────────────────────────────
    if w <= 0 or h <= 0:
        return False, "вырожденный bbox"

    # ── Уверенность ──────────────────────────────────────────────────────
    if conf < FILTER_CONFIG["min_conf"]:
        return False, f"низкая уверенность ({conf:.2f})"

    # ── Минимальный размер ────────────────────────────────────────────────
    min_px = FILTER_CONFIG["min_box_px"]
    if w < min_px or h < min_px:
        return False, f"слишком мал ({w:.0f}×{h:.0f}px)"

    # ── Площадь относительно кадра ────────────────────────────────────────
    area_ratio = (w * h) / (frame_w * frame_h + 1e-9)
    if area_ratio > FILTER_CONFIG["max_area_ratio"]:
        return False, f"слишком крупный ({area_ratio*100:.1f}%)"

    # ── Соотношение сторон ────────────────────────────────────────────────
    aspect = max(w, h) / (min(w, h) + 1e-6)
    if aspect > FILTER_CONFIG["max_aspect_ratio"]:
        return False, f"не квадратный ({aspect:.1f})"

    return True, ""


# ══════════════════════════════════════════════════════════════════════════════
# РЕЖИМ 1: СТАНДАРТНЫЙ (YOLOv8 + BoTSORT)
# ══════════════════════════════════════════════════════════════════════════════

class StandardTracker:
    def __init__(self, weights, conf, iou, device, trail_len, tracker_cfg, augment=False):
        self.conf      = conf
        self.iou       = iou
        self.device    = device
        self.trail_len = trail_len
        self.tracker   = tracker_cfg
        self.augment   = augment
        self.trails    = defaultdict(list)
        self.last_dets = {}  # для интерполяции пропущенных кадров

        print(f"[INFO] Режим: стандартный | модель: {weights} | {device} | TTA: {augment}")
        self.model = YOLO(weights)

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list]:
        H, W = frame.shape[:2]
        results = self.model.track(
            frame,
            persist = True,
            conf    = self.conf,
            iou     = self.iou,
            tracker = self.tracker,
            device  = self.device,
            verbose = False,
            augment = self.augment,
            rect    = True,  # ускоряет инференс и может помочь с мелкими объектами
        )

        detections = []
        annotated  = frame.copy()

        for result in results:
            if result.boxes is None or result.boxes.id is None:
                continue

            boxes     = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().numpy()
            confs     = result.boxes.conf.cpu().numpy()

            for box, tid, cf in zip(boxes, track_ids, confs):
                valid, reason = is_valid_detection(box, H, W, float(cf))
                if not valid:
                    x1,y1,x2,y2 = map(int, box)
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),(90,90,90),1)
                    cv2.putText(annotated, f"skip:{reason[:18]}",
                                (x1, max(10, y1-3)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (90,90,90), 1)
                    continue

                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                trail = self.trails[tid]
                trail.append((cx, cy))
                if len(trail) > self.trail_len:
                    trail.pop(0)

                draw_trail(annotated, trail, get_color(tid))
                draw_box(annotated, box, tid, cf)
                detections.append({"id": int(tid), "box": box.tolist(),
                                    "conf": float(cf)})

        # Улучшенная интерполяция потерянных треков для мелких БПЛА
        current = {d["id"] for d in detections}
        for tid, cached in list(self.last_dets.items()):
            if tid not in current and cached["ttl"] > 0:
                box = cached["box"]
                x1,y1,x2,y2 = map(int,box)

                # Если объект был мелким (< 20px), даем больше TTL для поиска
                w, h = x2-x1, y2-y1
                is_small = max(w, h) < 20

                color = (150, 150, 150) # серый для интерполяции
                cv2.rectangle(annotated,(x1,y1),(x2,y2),color,1, cv2.LINE_AA)
                cv2.putText(annotated, f"LOST #{tid}",
                            (x1+2, max(10, y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                # Уменьшаем TTL. Мелкие объекты ищем дольше (т.к. они чаще мерцают)
                cached["ttl"] -= 0.5 if is_small else 1.0

        for d in detections:
            # Обновляем кэш. Для мелких объектов ставим базовый TTL выше.
            box = d["box"]
            is_small = max(box[2]-box[0], box[3]-box[1]) < 20
            self.last_dets[d["id"]] = {"box": d["box"], "ttl": 15 if is_small else 8}

        return annotated, detections


# ══════════════════════════════════════════════════════════════════════════════
# РЕЖИМ 2: SAHI (тайловая детекция + supervision ByteTrack)
# ══════════════════════════════════════════════════════════════════════════════

class SAHITracker:
    """
    SAHI (Slicing Aided Hyper Inference) разрезает кадр на перекрывающиеся
    тайлы, запускает детекцию в каждом, объединяет результаты через NMM.
    Находит дроны 5-15px которые стандартный режим пропускает.
    """

    def __init__(self, weights, conf, iou, device, trail_len,
                 slice_size: int = 640, overlap: float = 0.2):
        self.conf      = conf
        self.iou       = iou
        self.device    = device
        self.trail_len = trail_len
        self.trails    = defaultdict(list)
        self._next_id  = 1
        self._tracks   = {}   # id → {box, age, hits}

        print(f"[INFO] Режим: SAHI | slice={slice_size} overlap={overlap} | {device}")
        print("[INFO] Установка: pip install sahi supervision")

        try:
            from sahi import AutoDetectionModel
            self._det_model = AutoDetectionModel.from_pretrained(
                model_type         = "yolov8",
                model_path         = weights,
                confidence_threshold = conf,
                device             = device,
            )
            self._slice_size = slice_size
            self._overlap    = overlap

            # Supervision ByteTrack для сопровождения
            import supervision as sv
            self._tracker = sv.ByteTrack(
                track_activation_threshold = conf,
                lost_track_buffer          = 30,
                minimum_matching_threshold = 0.8,
                frame_rate                 = 25,
            )
            self._sv = sv
            print("[INFO] SAHI + supervision готовы")

        except ImportError as e:
            print(f"\n[!] {e}")
            print("    pip install sahi supervision")
            raise

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list]:
        from sahi.predict import get_sliced_prediction

        H, W = frame.shape[:2]

        # SAHI детекция
        result = get_sliced_prediction(
            frame,
            self._det_model,
            slice_height         = self._slice_size,
            slice_width          = self._slice_size,
            overlap_height_ratio = self._overlap,
            overlap_width_ratio  = self._overlap,
            verbose              = 0,
        )

        # Конвертируем в supervision Detections
        boxes_list, scores_list = [], []
        for pred in result.object_prediction_list:
            b = pred.bbox
            boxes_list.append([b.minx, b.miny, b.maxx, b.maxy])
            scores_list.append(pred.score.value)

        annotated  = frame.copy()
        detections = []

        if not boxes_list:
            draw_hud(annotated, 0, "SAHI")
            return annotated, detections

        boxes_arr  = np.array(boxes_list,  dtype=np.float32)
        scores_arr = np.array(scores_list, dtype=np.float32)
        cls_arr    = np.zeros(len(boxes_arr), dtype=int)

        sv_dets = self._sv.Detections(
            xyxy       = boxes_arr,
            confidence = scores_arr,
            class_id   = cls_arr,
        )

        # Фильтр ложных срабатываний
        valid_mask = []
        for i, (box, cf) in enumerate(zip(boxes_arr, scores_arr)):
            ok, _ = is_valid_detection(box, H, W, float(cf))
            valid_mask.append(ok)
        valid_mask = np.array(valid_mask)
        sv_dets = sv_dets[valid_mask]

        # ByteTrack
        tracked = self._tracker.update_with_detections(sv_dets)

        for i in range(len(tracked)):
            box = tracked.xyxy[i]
            tid = tracked.tracker_id[i]
            cf  = tracked.confidence[i] if tracked.confidence is not None else 0.5

            cx = int((box[0] + box[2]) / 2)
            cy = int((box[1] + box[3]) / 2)
            trail = self.trails[tid]
            trail.append((cx, cy))
            if len(trail) > self.trail_len:
                trail.pop(0)

            draw_trail(annotated, trail, get_color(tid))
            draw_box(annotated, box, tid, cf, "UAV")
            detections.append({"id": int(tid), "box": box.tolist(),
                                "conf": float(cf)})

        draw_hud(annotated, len(detections), "SAHI")
        return annotated, detections


# ══════════════════════════════════════════════════════════════════════════════
# ОСНОВНОЙ RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run(tracker, source, output: str, show: bool):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть: {source}")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = cv2.VideoWriter(output,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))

    print(f"[INFO] {source}  |  {W}×{H}  {fps:.1f}fps")
    print("[INFO] Q — выход")

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated, dets = tracker.process(frame)

        # Стандартный режим не рисует HUD сам
        if isinstance(tracker, StandardTracker):
            draw_hud(annotated, len(dets))

        writer.write(annotated)

        if show:
            cv2.imshow("АРГУС-БПЛА", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        idx += 1
        if idx % 60 == 0:
            print(f"  кадр {idx:5d} | БПЛА: {len(dets)}")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"\n[✓] Сохранено: {output}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="АРГУС-БПЛА трекер")
    p.add_argument("--source",     default="0")
    p.add_argument("--weights",    default="yolov8n.pt")
    p.add_argument("--conf",       type=float, default=0.327,
                   help="Оптимальный по F1-кривой (default: 0.327)")
    p.add_argument("--iou",        type=float, default=0.45)
    p.add_argument("--trail",      type=int,   default=60)
    p.add_argument("--output",     default="output_tracked.mp4")
    p.add_argument("--tracker",    default="botsort.yaml")
    p.add_argument("--no-show",    action="store_true")
    p.add_argument("--tta",        action="store_true", help="Включить TTA для повышения точности")

    # SAHI
    p.add_argument("--sahi",       action="store_true",
                   help="Включить SAHI тайловую детекцию (pip install sahi supervision)")
    p.add_argument("--slice-size", type=int,   default=640,
                   help="Размер тайла SAHI (default: 640)")
    p.add_argument("--overlap",    type=float, default=0.2,
                   help="Перекрытие тайлов 0.0-0.5 (default: 0.2)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    src  = int(args.source) if args.source.isdigit() else args.source
    dev  = "cuda" if torch.cuda.is_available() else "cpu"

    if args.sahi:
        tracker = SAHITracker(
            weights    = args.weights,
            conf       = args.conf,
            iou        = args.iou,
            device     = dev,
            trail_len  = args.trail,
            slice_size = args.slice_size,
            overlap    = args.overlap,
        )
    else:
        tracker = StandardTracker(
            weights     = args.weights,
            conf        = args.conf,
            iou         = args.iou,
            device      = dev,
            trail_len   = args.trail,
            tracker_cfg = args.tracker,
            augment     = args.tta,
        )

    run(tracker, src, args.output, show=not args.no_show)
