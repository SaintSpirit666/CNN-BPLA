"""
evaluate.py — Оценка качества модели и визуализация метрик
==========================================================
Запуск:
    python evaluate.py --weights runs/train/drone_yolov8/weights/best.pt
"""

import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def evaluate(weights: str, data: str, imgsz: int = 640, conf: float = 0.3, tta: bool = False):
    model = YOLO(weights)

    print(f"\n[INFO] Оценка модели: {weights} {'(TTA включен)' if tta else ''}")
    metrics = model.val(
        data=data,
        imgsz=imgsz,
        conf=conf,
        verbose=True,
        tta=tta  # Test-Time Augmentation
    )

    report = {
        "weights":      weights,
        "mAP50":        round(metrics.box.map50, 4),
        "mAP50_95":     round(metrics.box.map,   4),
        "Precision":    round(metrics.box.mp,     4),
        "Recall":       round(metrics.box.mr,     4),
        "F1":           round(
            2 * metrics.box.mp * metrics.box.mr /
            (metrics.box.mp + metrics.box.mr + 1e-9), 4
        ),
    }

    print("\n╔══════════════════════════════╗")
    print("║     РЕЗУЛЬТАТЫ ОЦЕНКИ       ║")
    print("╠══════════════════════════════╣")
    for k, v in report.items():
        if k != "weights":
            print(f"║  {k:<14}: {v:.4f}          ║")
    print("╚══════════════════════════════╝")

    # Сохраняем в JSON
    out_path = Path(weights).parent / "eval_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] Отчёт сохранён: {out_path}")

    return report


def benchmark_speed(weights: str, imgsz: int = 640):
    """Замер скорости инференса."""
    import torch, time
    from ultralytics import YOLO
    import numpy as np

    model = YOLO(weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy  = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Прогрев
    for _ in range(5):
        model(dummy, device=device, verbose=False)

    # Замер
    N = 100
    start = time.perf_counter()
    for _ in range(N):
        model(dummy, device=device, verbose=False)
    elapsed = time.perf_counter() - start

    fps = N / elapsed
    ms  = elapsed / N * 1000
    print(f"\n[SPEED] {fps:.1f} FPS  |  {ms:.2f} ms/кадр  |  устройство: {device}")
    return fps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, required=True,
                   help="Путь к весам best.pt")
    p.add_argument("--data",    type=str,
                   default="datasets/drone/data.yaml")
    p.add_argument("--imgsz",   type=int, default=1280)
    p.add_argument("--conf",    type=float, default=0.3)
    p.add_argument("--tta",     action="store_true",
                   help="Включить Test-Time Augmentation (+2-3%% к mAP)")
    p.add_argument("--speed",   action="store_true",
                   help="Замерить скорость инференса")
    args = p.parse_args()

    evaluate(args.weights, args.data, args.imgsz, args.conf, args.tta)
    if args.speed:
        benchmark_speed(args.weights, args.imgsz)
