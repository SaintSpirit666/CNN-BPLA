"""
train.py — YOLOv8 с защитой от переобучения и реестром изображений
====================================================================
Запуск:
    python train.py                        # обычное обучение
    python train.py --name drone_v2        # своё имя
    python train.py --reset-registry       # сброс реестра (начать с нуля)
    python train.py --list-runs            # история запусков
"""

import os, json, shutil, hashlib, argparse, datetime
from pathlib import Path
import torch, yaml
from ultralytics import YOLO
from overfit_guard import SmartOverfitGuard, GUARD_CONFIG

try:
    import albumentations as A
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ — меняйте только здесь
# ══════════════════════════════════════════════════════════════════════════════

TRAIN_CONFIG = {
    # Веса: "yolov8n.pt" для старта, или путь к best.pt для дообучения
    # Для точности 95% рекомендуется использовать P6 модели (напр. yolov8s-p6.yaml)
    "base_model":   "yolov8n.pt",

    # ── Датасеты — можно указать несколько, все перемешаются ──────────────────
    # Для val/test берётся первый датасет (наиболее чистый)
    "datasets": [
        {
            "train": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone\train\images",
            "val": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone\valid\images",
            "test": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone\test\images",
            "data_yaml": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone\data.yaml",
        },
        {
            "train": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_2\train\images",
            "val": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_2\valid\images",
            "test": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_2\test\images",
            "data_yaml": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_2\data.yaml",
        },
        {
            "train": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_3\train\images",
            "val": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_3\valid\images",
            "test": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_3\test\images",
            "data_yaml": r"C:\Users\user\Desktop\projects\BPLA\datasets\drone_3\data.yaml",
        },
        {
            "train": r"C:\Users\user\Desktop\projects\BPLA\datasets\hard_negatives\train\images",
            "val": r"C:\Users\user\Desktop\projects\BPLA\datasets\hard_negatives\valid\images",
            "data_yaml": r"C:\Users\user\Desktop\projects\BPLA\datasets\hard_negatives\data.yaml",
        },
    ],

    "epochs":        60,
    "imgsz":         1280,    # было 640 — вдвое больше, дрон занимает больше пикселей
    "batch":         -1,      # Авто-батч для безопасности 4GB VRAM (находит максимум)
    "lr0":           0.001,
    "lrf":           0.0001,
    "cos_lr":        True,    # косинусный scheduler — лучше обобщение
    "freeze":        20,      # начинаем с полной заморозки backbone
    "momentum":      0.937,
    "weight_decay":  0.0005,
    "hsv_h":         0.015,
    "hsv_s":         0.7,
    "hsv_v":         0.4,
    "flipud":        0.1,
    "fliplr":        0.5,
    "mosaic":        1.0,
    "mixup":         0.1,
    "copy_paste":    0.3,     # вставка дронов на разные фоны — −FP
    "label_smoothing": 0.1,    # помогает при нечеткой разметке и шуме
    "overlap_mask":  True,    # улучшает точность при наложении объектов
    "device":        "cuda" if torch.cuda.is_available() else "cpu",
    "workers":       4,
    "project":       "runs/train",
}

# YOLOv8 автоматически использует Albumentations (Blur, CLAHE, Noise и др.),
# если пакет установлен в окружении. Настройка вероятностей по умолчанию
# оптимальна для большинства сценариев БПЛА.

# Конфиг OverfitGuard — в overfit_guard.py (GUARD_CONFIG)

REGISTRY_DIR = Path("model_registry")


# ══════════════════════════════════════════════════════════════════════════════
# РЕЕСТР ИЗОБРАЖЕНИЙ
# ══════════════════════════════════════════════════════════════════════════════

def hash_image(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()

def load_registry(name: str) -> dict:
    p = REGISTRY_DIR / name / "registry.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"model": name, "seen": {}, "runs": []}

def save_registry(name: str, reg: dict):
    d = REGISTRY_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "registry.json", "w") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)


def _collect_images(img_dir: Path) -> list[Path]:
    """Все изображения из папки рекурсивно."""
    return sorted(
        p for p in img_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )


def _copy_pair(img_path: Path, out_img: Path, out_lbl: Path,
               ds_idx: int, i: int):
    """Копирует изображение + аннотацию с уникальным именем файла."""
    # Уникальное имя: ds{индекс датасета}_{порядковый номер}.ext
    stem = f"ds{ds_idx}_{i:06d}"
    shutil.copy2(img_path, out_img / (stem + img_path.suffix))

    lbl = img_path.parent.parent / "labels" / img_path.with_suffix(".txt").name
    if lbl.exists():
        shutil.copy2(lbl, out_lbl / (stem + ".txt"))


def build_filtered_dataset(model_name: str, registry: dict) -> tuple[str, int, int]:
    """
    Собирает все датасеты из TRAIN_CONFIG["datasets"], перемешивает,
    исключает уже виденные изображения (по MD5) и создаёт объединённый датасет.

    Структура выходной папки:
        filtered/
          train/images/  ← перемешанные фото из всех датасетов
          train/labels/
          val/images/    ← val из первого датасета
          val/labels/
          test/images/
          test/labels/
          data.yaml      ← абсолютные пути

    Возвращает (путь к data.yaml, всего фото, новых фото).
    """
    import random

    seen       = set(registry["seen"].values())
    new_hashes = {}

    out_dir = REGISTRY_DIR / model_name / "filtered"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets  = TRAIN_CONFIG["datasets"]
    total     = 0
    new_count = 0

    # ── Train: собираем из ВСЕХ датасетов и перемешиваем ──────────────────
    print(f"\n  Сбор train-изображений из {len(datasets)} датасетов...")
    all_train: list[tuple[Path, int]] = []  # (путь, индекс_датасета)

    for ds_idx, ds in enumerate(datasets):
        img_dir = Path(ds.get("train", ""))
        if not img_dir.exists():
            print(f"  [!] датасет {ds_idx+1} train: папка не найдена — {img_dir}")
            continue
        imgs = _collect_images(img_dir)
        print(f"  [OK] датасет {ds_idx+1} train: {len(imgs)} фото")
        all_train.extend((p, ds_idx) for p in imgs)
        total += len(imgs)

    # Перемешиваем с фиксированным seed для воспроизводимости
    random.seed(42)
    random.shuffle(all_train)

    out_train_img = out_dir / "train" / "images"
    out_train_lbl = out_dir / "train" / "labels"
    out_train_img.mkdir(parents=True, exist_ok=True)
    out_train_lbl.mkdir(parents=True, exist_ok=True)

    skipped = 0
    for i, (img_path, ds_idx) in enumerate(all_train):
        h = hash_image(img_path)
        if h in seen:
            skipped += 1
            continue
        new_count += 1
        new_hashes[str(img_path)] = h
        _copy_pair(img_path, out_train_img, out_train_lbl, ds_idx, i)

    print(f"\n  Train итого : {total}")
    print(f"  Новых       : {new_count}  (пропущено виденных: {skipped})")
    print(f"  Перемешано  : ✓  (seed=42, воспроизводимо)")

    # ── Val / Test: берём из ПЕРВОГО датасета (наиболее чистая валидация) ──
    first_ds = datasets[0]
    nc, names = 1, ["drone"]

    for split in ("val", "test"):
        img_dir = Path(first_ds.get(split, ""))
        if not img_dir.exists():
            print(f"  [!] {split}: папка не найдена — {img_dir}")
            continue
        imgs = _collect_images(img_dir)
        print(f"  [OK] {split}: {len(imgs)} фото (из датасета 1)")

        out_img = out_dir / split / "images"
        out_lbl = out_dir / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        for i, img_path in enumerate(imgs):
            _copy_pair(img_path, out_img, out_lbl, 0, i)

    # nc и names из data.yaml первого датасета
    try:
        with open(first_ds["data_yaml"]) as f:
            orig = yaml.safe_load(f)
            nc    = orig.get("nc",    1)
            names = orig.get("names", ["drone"])
    except Exception:
        pass

    # ── Записываем data.yaml с абсолютными путями ──────────────────────────
    new_yaml_cfg = {
        "path":  str(out_dir.resolve()),
        "train": str((out_dir / "train" / "images").resolve()),
        "val":   str((out_dir / "val"   / "images").resolve()),
        "test":  str((out_dir / "test"  / "images").resolve()),
        "nc":    nc,
        "names": names,
    }

    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(new_yaml_cfg, f, allow_unicode=True, default_flow_style=False)

    registry["_pending"] = new_hashes
    return str(yaml_path.resolve()), total, new_count


# ══════════════════════════════════════════════════════════════════════════════
# ЗАЩИТА ОТ ПЕРЕОБУЧЕНИЯ — SmartOverfitGuard (см. overfit_guard.py)
# ══════════════════════════════════════════════════════════════════════════════
# Импортирован выше: from overfit_guard import SmartOverfitGuard, GUARD_CONFIG
# ══════════════════════════════════════════════════════════════════════════════
# ГЕНЕРАЦИЯ ИМЕНИ МОДЕЛИ
# ══════════════════════════════════════════════════════════════════════════════

def make_name(base: str | None = None) -> str:
    date     = datetime.date.today().strftime("%Y%m%d")
    cfg_hash = hashlib.md5(
        json.dumps(TRAIN_CONFIG, sort_keys=True).encode()
    ).hexdigest()[:6]
    arch     = Path(TRAIN_CONFIG["base_model"]).stem   # "yolov8n" или "best"
    raw      = base or f"drone_{arch}"
    safe     = raw.replace("/","_").replace("\\","_").replace(" ","_")
    return f"{safe}_{date}_{cfg_hash}"


# ══════════════════════════════════════════════════════════════════════════════
# ПРОГРЕССИВНАЯ РАЗМОРОЗКА
# ══════════════════════════════════════════════════════════════════════════════

class ProgressiveUnfreeze:
    """
    Постепенно размораживает слои backbone в процессе обучения.

    Расписание (по умолчанию, эпохи):
      0-15  : freeze=20 — только detection head
      16-30 : freeze=10 — размораживаем верхние слои backbone
      31+   : freeze=0  — полная разморозка, тонкая настройка

    Это предотвращает катастрофическое забывание при дообучении.
    """

    SCHEDULE = [
        (0,  20),   # эпоха 0+   → заморозить 20 слоёв
        (15, 10),   # эпоха 15+  → заморозить 10 слоёв
        (30,  0),   # эпоха 30+  → разморозить всё
    ]

    def __init__(self):
        self._current_freeze = -1

    def on_train_epoch_start(self, trainer):
        epoch = trainer.epoch

        # Определяем нужный уровень заморозки
        target_freeze = self.SCHEDULE[0][1]
        for ep, frz in self.SCHEDULE:
            if epoch >= ep:
                target_freeze = frz

        if target_freeze == self._current_freeze:
            return

        # Применяем новую заморозку
        model = trainer.model
        frozen = 0
        for i, (name, param) in enumerate(model.named_parameters()):
            if i < target_freeze * 3:   # *3 — weight/bias/bn примерно
                param.requires_grad = False
                frozen += 1
            else:
                param.requires_grad = True

        self._current_freeze = target_freeze

        if target_freeze == 0:
            print(f"\n[ProgressiveUnfreeze] э.{epoch}: ПОЛНАЯ разморозка ✓")
        else:
            print(f"\n[ProgressiveUnfreeze] э.{epoch}: заморожено {target_freeze} слоёв")


# ══════════════════════════════════════════════════════════════════════════════
# ОСНОВНАЯ ФУНКЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

# YOLOv8 автоматически использует Albumentations, если они установлены.
# Мы можем настроить их через файл настроек или переопределив Trainer,
# но для стандартного использования достаточно их наличия в окружении.


def distill(teacher_model: str, unlabeled_dir: str, output_dir: str, imgsz: int = 1280):
    """
    Distillation Helper: Использование "учителя" для разметки новых данных.
    """
    print(f"\n[DISTILL] Учитель: {teacher_model} -> {unlabeled_dir}")
    teacher = YOLO(teacher_model)
    out_path = Path(output_dir)
    results = teacher.predict(
        source=unlabeled_dir,
        imgsz=imgsz,
        save_txt=True,
        conf=0.5,
        project=str(out_path.parent),
        name=out_path.name,
        exist_ok=True
    )
    print(f"[DISTILL] Разметка завершена. Псевдо-лейблы сохранены в {output_dir}")


def tune(model_name: str, data_yaml: str):
    """
    Запуск эволюции гиперпараметров (Genetic Algorithm).
    Помогает найти идеальные коэффициенты для конкретного датасета.
    """
    print(f"\n[TUNE] Запуск эволюции гиперпараметров...")
    model = YOLO(TRAIN_CONFIG["base_model"])
    model.tune(
        data   = data_yaml,
        epochs = 30,         # меньше эпох на итерацию
        iterations = 50,     # 50 итераций эволюции
        optimizer = "AdamW",
        plots  = True,
        save   = True,
        val    = True,
        imgsz  = TRAIN_CONFIG["imgsz"],
        project = f"{TRAIN_CONFIG['project']}/tune",
        name   = model_name,
    )


def train(model_name: str, reset_registry: bool = False, do_tune: bool = False):
    print(f"\n{'═'*58}")
    print(f"  Модель    : {model_name}")
    print(f"  Устройство: {TRAIN_CONFIG['device']}")
    print(f"{'═'*58}\n")

    # Реестр
    registry = load_registry(model_name) if not reset_registry \
               else {"model": model_name, "seen": {}, "runs": []}
    seen_n = len(registry["seen"])
    if seen_n:
        print(f"[РЕЕСТР] Загружено {seen_n} виденных изображений\n")

    # Фильтрация датасета
    print("[РЕЕСТР] Сканирование датасета...")
    data_yaml, total, new_n = build_filtered_dataset(model_name, registry)

    print(f"\n[РЕЕСТР] Всего изображений : {total} (из {len(TRAIN_CONFIG['datasets'])} датасетов)")
    print(f"[РЕЕСТР] Новых             : {new_n}")
    print(f"[РЕЕСТР] Уже виденных      : {total - new_n}")

    # Проверка баланса датасета (негативы vs позитивы)
    # Идеально: ~10-15% негативов для стабильной точности
    negatives = 0
    for ds in TRAIN_CONFIG["datasets"]:
        if "hard_negatives" in ds.get("train", ""):
            p = Path(ds["train"])
            if p.exists():
                negatives += len(list(p.glob("*.jpg")))

    if total > 0:
        neg_ratio = negatives / total
        print(f"[РЕЕСТР] Доля негативов    : {neg_ratio*100:.1f}%")
        if neg_ratio < 0.10:
            print(f"[⚠] МАЛО НЕГАТИВОВ ({neg_ratio*100:.1f}%). Рекомендуется ≥ 10% для борьбы с FP.")
        elif neg_ratio > 0.25:
            print(f"[!] МНОГО НЕГАТИВОВ ({neg_ratio*100:.1f}%). Возможна деградация Recall.")
    print()

    if new_n == 0 and total == 0:
        print("[!] Изображения не найдены. Проверьте пути в TRAIN_CONFIG['splits'].")
        return None

    if new_n == 0:
        print("[!] Все изображения уже использовались.")
        print("    Добавьте новые данные или запустите с --reset-registry")
        return None

    if new_n < 50:
        print(f"[!] Мало новых изображений ({new_n}). Рекомендуется ≥ 50.\n")

    # Модель + SmartOverfitGuard + прогрессивная разморозка
    guard    = SmartOverfitGuard(cfg=GUARD_CONFIG)
    unfreezer = ProgressiveUnfreeze()
    model    = YOLO(TRAIN_CONFIG["base_model"])
    model.add_callback("on_fit_epoch_end",    guard.on_fit_epoch_end)
    model.add_callback("on_train_epoch_start", unfreezer.on_train_epoch_start)

    if do_tune:
        tune(model_name, data_yaml)
        # После тюнинга можно либо выйти, либо продолжить с лучшими гиперпараметрами
        print("\n[TUNE] Тюнинг завершен. Результаты в папке runs/train/tune.")

    # Обучение
    results = model.train(
        data         = data_yaml,
        epochs       = TRAIN_CONFIG["epochs"],
        imgsz        = TRAIN_CONFIG["imgsz"],
        batch        = TRAIN_CONFIG["batch"],
        lr0          = TRAIN_CONFIG["lr0"],
        lrf          = TRAIN_CONFIG["lrf"],
        momentum     = TRAIN_CONFIG["momentum"],
        weight_decay = TRAIN_CONFIG["weight_decay"],
        hsv_h        = TRAIN_CONFIG["hsv_h"],
        hsv_s        = TRAIN_CONFIG["hsv_s"],
        hsv_v        = TRAIN_CONFIG["hsv_v"],
        flipud       = TRAIN_CONFIG["flipud"],
        fliplr       = TRAIN_CONFIG["fliplr"],
        mosaic       = TRAIN_CONFIG["mosaic"],
        mixup        = TRAIN_CONFIG["mixup"],
        device       = TRAIN_CONFIG["device"],
        workers      = TRAIN_CONFIG["workers"],
        project      = TRAIN_CONFIG["project"],
        label_smoothing = TRAIN_CONFIG.get("label_smoothing", 0.0),
        overlap_mask = TRAIN_CONFIG.get("overlap_mask", True),
        name         = model_name,
        exist_ok     = True,
        pretrained   = True,
        verbose      = True,
        freeze       = TRAIN_CONFIG.get("freeze", None),
        cos_lr       = TRAIN_CONFIG.get("cos_lr", False),    # косинусный LR scheduler
        copy_paste   = TRAIN_CONFIG.get("copy_paste", 0.0),  # аугментация вставкой дронов
    )

    guard.report()

    # Сохраняем финальный лог сигналов рядом с реестром
    try:
        import json
        sig_path = REGISTRY_DIR / model_name / "signals_log.json"
        with open(sig_path, "w") as f:
            json.dump(guard.signals_log, f, indent=2)
    except Exception:
        pass

    # Обновляем реестр
    pending = registry.pop("_pending", {})
    registry["seen"].update(pending)
    registry["runs"].append({
        "date":         datetime.datetime.now().isoformat(),
        "new_images":   new_n,
        "total_seen":   len(registry["seen"]),
        "stopped_early":guard.stopped,
        "stop_reason":  guard.reason,
        "save_dir":     str(results.save_dir),
    })
    save_registry(model_name, registry)
    print(f"[РЕЕСТР] Сохранено. Всего виденных: {len(registry['seen'])}")

    # Финальная валидация
    print("\n[INFO] Валидация...")
    metrics = model.val()
    print(f"  mAP50    : {metrics.box.map50:.4f}")
    print(f"  mAP50-95 : {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall   : {metrics.box.mr:.4f}")
    print(f"\n[✓] Веса: {results.save_dir}/weights/best.pt")

    return results.save_dir


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="YOLOv8 — обучение с защитой от переобучения")
    p.add_argument("--name",           type=str, default=None)
    p.add_argument("--tune",           action="store_true", help="Запустить тюнинг гиперпараметров")
    p.add_argument("--distill",        action="store_true", help="Запустить дистилляцию (разметку учителем)")
    p.add_argument("--teacher",        type=str, default=None, help="Путь к модели-учителю")
    p.add_argument("--unlabeled",      type=str, default=None, help="Путь к неразмеченным данным")
    p.add_argument("--weights",        type=str, default=None, help="Путь к весам (.pt)")
    p.add_argument("--data",           type=str, default=None, help="Путь к data.yaml")
    p.add_argument("--imgsz",          type=int, default=None, help="Размер изображения")
    p.add_argument("--epochs",         type=int, default=None)
    p.add_argument("--batch",          type=int, default=None)
    p.add_argument("--reset-registry", action="store_true")
    p.add_argument("--list-runs",      action="store_true")
    args = p.parse_args()

    # Переопределение конфига из CLI
    if args.weights: TRAIN_CONFIG["base_model"] = args.weights
    if args.imgsz:   TRAIN_CONFIG["imgsz"]      = args.imgsz
    if args.epochs:  TRAIN_CONFIG["epochs"]     = args.epochs
    if args.batch:   TRAIN_CONFIG["batch"]      = args.batch
    if args.data:
        # Если передан один data.yaml, подменяем список датасетов
        TRAIN_CONFIG["datasets"] = [{"data_yaml": args.data}]

    name = make_name(args.name)

    if args.list_runs:
        reg  = load_registry(name)
        runs = reg.get("runs", [])
        print(f"\nИстория — {name}:" if runs else f"Нет запусков для {name}")
        for i, r in enumerate(runs, 1):
            print(f"  [{i}] {r['date']}  новых={r['new_images']}  "
                  f"всего={r['total_seen']}  стоп={r['stopped_early']}")
    elif args.distill:
        if not args.teacher or not args.unlabeled:
            print("[!] Для дистилляции укажите --teacher и --unlabeled")
        else:
            out = f"datasets/distilled_{datetime.date.today().strftime('%Y%m%d')}"
            distill(args.teacher, args.unlabeled, out, imgsz=args.imgsz or 1280)
    else:
        train(name, reset_registry=args.reset_registry, do_tune=args.tune)
