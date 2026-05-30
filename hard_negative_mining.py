"""
hard_negative_mining.py — Сбор негативов + автозагрузка публичных фонов
========================================================================
Три источника негативных примеров:
  1. Ваши видео/фото — кадры где модель ошибается (авто или ручной режим)
  2. Публичные датасеты фонов — скачиваются автоматически с Roboflow
  3. Open Images — случайные сцены без дронов (опционально)

Целевой баланс: ~1400-2000 негативов при 14к дронов (10-15%)

Запуск:
    # Только из видео (авто)
    python hard_negative_mining.py --source video_1.mp4 --weights ...best.pt

    # Видео + публичные датасеты
    python hard_negative_mining.py --source video_1.mp4 --weights ...best.pt --download

    # Только скачать публичные (без видео)
    python hard_negative_mining.py --download --weights ...best.pt

    # Ручной режим
    python hard_negative_mining.py --source video_1.mp4 --weights ...best.pt --manual
"""

import argparse
import csv
import json
import os
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

CONFIG = {
    "output_dir":       r"C:\Users\user\Desktop\projects\BPLA\datasets\hard_negatives",
    "conf_threshold":   0.20,
    "max_area_ratio":   0.15,   # 15% — захватываем больше подозрительных
    "max_aspect_ratio": 1.8,   # чуть строже по форме
    "frame_stride":     3,     # каждые 3 кадра — больше охват
    "max_per_source":   800,
    "val_split":        0.15,

    # Целевое кол-во негативов из публичных датасетов
    # Увеличено для лучшего баланса (15-18% негативов)
    "target_public":    2500,
}

# Публичные датасеты фонов на Roboflow Universe (формат YOLOv8, открытые)
PUBLIC_DATASETS = [
    {
        "name":    "COCO-128 (разнообразные сцены)",
        "url":     "https://ultralytics.com/assets/coco128.zip",
        "format":  "coco128",
        "target":  200,
    },
    {
        "name":    "Open Images Backgrounds",
        "url":     "https://storage.googleapis.com/openimages/web/index.html",
        "format":  "openimages",
        "target":  0,   # скачиваем через fiftyone если доступно
    },
]

# Бесплатные стабильные источники фоновых изображений (без API-ключа)
FREE_SOURCES = [
    {
        "name":   "COCO val2017 — люди, улицы, здания (300 фото)",
        "type":   "coco_val",
        "target": 300,
    },
    {
        "name":   "INRIA Person Dataset — люди на улице (200 фото)",
        "type":   "inria",
        "target": 200,
    },
    {
        "name":   "Cityscape thumbnails — городские сцены (200 фото)",
        "type":   "cityscape_thumbs",
        "target": 200,
    },
]

# Прямые ссылки на COCO val2017 изображения (стабильно, без ключа)
# Формат: http://images.cocodataset.org/val2017/000000XXXXXX.jpg
# ID изображений из официальной выборки val2017
COCO_VAL_IDS = [
    139,153,785,872,1000,1268,1296,1353,1669,2006,2149,2153,2399,
    3845,4495,5001,5010,6723,7511,7816,9448,9769,10093,10764,11051,
    11479,11699,12062,12576,13004,13177,13291,14473,15335,16228,17029,
    17379,18150,18519,19109,20059,20664,21503,22077,22371,23709,24021,
    24401,24626,25136,26690,27574,28144,28635,29393,30056,30504,31097,
    32285,32736,33109,33571,34171,34873,36040,36539,37777,39551,40083,
    40141,40488,41888,42178,42276,42312,43501,43814,44699,46804,47740,
    48153,49269,50326,51462,52386,53626,54286,54593,55150,55299,55442,
    56137,56340,56654,57150,57597,57660,58705,59062,59643,60623,61171,
    61418,62030,63045,64462,64796,65485,66635,68409,69213,70129,70815,
    71052,72340,72795,73825,74977,75529,75641,76415,77097,77730,78266,
    78823,80010,80503,81526,82180,82418,82891,83174,84270,85084,85540,
    86408,87038,87533,88008,89532,90440,90714,91500,92203,93112,94190,
    94336,94852,95786,96549,97434,97725,98226,99109,99640,100149,100450,
    101022,101762,102331,103548,104572,105264,106294,107228,108503,109460,
    110042,111170,112654,113588,114183,115526,116208,117067,118035,119082,
    120420,121559,122745,124006,125211,127135,128508,129001,130009,131286,
    132153,133066,134034,135216,136339,137339,138514,139726,140753,142150,
    143332,144681,145612,146691,148009,149222,150417,151538,152707,153428,
    154781,155231,156832,158061,159722,160366,161045,162415,163172,164164,
    165547,166867,168061,169498,170908,171474,172071,173044,174082,175560,
    176435,177721,178028,179765,181429,182634,183716,184791,185250,186890,
    188153,189341,191091,192871,194579,195528,196141,197888,199184,200141,
    201271,202581,203863,205105,206908,208304,209470,210831,212226,214200,
    215021,216525,218149,219578,221085,222637,224200,225510,227576,228592,
    229643,231337,233771,235811,237561,238758,239274,241103,242611,244614,
    246164,247685,249569,251246,252799,254814,256667,258420,260267,262284,
    264028,265981,268205,271471,273825,276328,278848,280780,283113,285499,
]


# ══════════════════════════════════════════════════════════════════════════════
# УТИЛИТЫ
# ══════════════════════════════════════════════════════════════════════════════

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def is_false_positive(box, frame_h, frame_w, conf=1.0):
    """
    Улучшенная логика определения ложных срабатываний.
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1

    # 1. Слишком большие объекты (не дроны)
    area_ratio = (w * h) / (frame_w * frame_h)
    if area_ratio > CONFIG["max_area_ratio"]:
        return True

    # 2. Неестественные пропорции (высокие столбы, длинные провода)
    aspect = max(w, h) / (min(w, h) + 1e-6)
    if aspect > CONFIG["max_aspect_ratio"]:
        return True

    # 3. Очень мелкие шумы с низкой уверенностью
    if max(w, h) < 10 and conf < 0.4:
        return True

    return False


def save_negative(frame, out_img: Path, out_lbl: Path, name: str):
    """Сохраняет кадр как негатив с пустой аннотацией."""
    cv2.imwrite(str(out_img / f"{name}.jpg"), frame)
    (out_lbl / f"{name}.txt").touch()


def progress_bar(current, total, width=40):
    pct  = current / max(total, 1)
    done = int(pct * width)
    bar  = "█" * done + "░" * (width - done)
    print(f"\r  [{bar}] {current}/{total}", end="", flush=True)


def split_dest(out_dir: Path):
    """Возвращает (img_train, lbl_train, img_val, lbl_val)."""
    dirs = []
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = out_dir / split / sub
            d.mkdir(parents=True, exist_ok=True)
            dirs.append(d)
    return dirs[0], dirs[1], dirs[2], dirs[3]


# ══════════════════════════════════════════════════════════════════════════════
# ИСТОЧНИК 1 — ВАШИ ВИДЕО (АВТО)
# ══════════════════════════════════════════════════════════════════════════════

def mine_from_video(source_path: Path, model, device: str,
                    out_img_train, out_lbl_train,
                    out_img_val, out_lbl_val,
                    counter: list) -> int:
    is_image = source_path.suffix.lower() in IMG_EXTS
    saved = 0

    def handle_frame(frame):
        nonlocal saved
        if saved >= CONFIG["max_per_source"] or frame is None:
            return
        h, w = frame.shape[:2]
        results = model(frame, conf=CONFIG["conf_threshold"],
                        verbose=False, device=device)
        has_fp = False
        for r in results:
            if len(r.boxes) == 0: continue
            for box, cf in zip(r.boxes.xyxy.cpu().numpy(),
                               r.boxes.conf.cpu().numpy()):
                if is_false_positive(box.tolist(), h, w, float(cf)):
                    has_fp = True
                    break
        if has_fp:
            is_val = random.random() < CONFIG["val_split"]
            oi = out_img_val if is_val else out_img_train
            ol = out_lbl_val if is_val else out_lbl_train
            name = f"vid_{source_path.stem}_{counter[0]:06d}"
            save_negative(frame, oi, ol, name)
            counter[0] += 1
            saved += 1

    if is_image:
        handle_frame(cv2.imread(str(source_path)))
    else:
        cap = cv2.VideoCapture(str(source_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        i = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if i % CONFIG["frame_stride"] == 0:
                handle_frame(frame)
                progress_bar(i, total)
            i += 1
        cap.release()
        print()

    return saved


# ══════════════════════════════════════════════════════════════════════════════
# ИСТОЧНИК 1б — ВАШИ ВИДЕО (РУЧНОЙ)
# ══════════════════════════════════════════════════════════════════════════════

def mine_manual(source_path: Path, model, device: str,
                out_img_train, out_lbl_train,
                out_img_val, out_lbl_val,
                counter: list) -> int:
    cap = cv2.VideoCapture(str(source_path))
    saved = 0
    i = 0
    print("\n  S=сохранить  SPACE=пропустить  Q=выйти\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % CONFIG["frame_stride"] != 0:
            i += 1
            continue

        display = frame.copy()
        results = model(frame, conf=CONFIG["conf_threshold"],
                        verbose=False, device=device)
        for r in results:
            if len(r.boxes) == 0:
                continue
            for box, cf in zip(r.boxes.xyxy.cpu().numpy(),
                                r.boxes.conf.cpu().numpy()):
                fp = is_false_positive(box.tolist(), *frame.shape[:2], float(cf))
                color = (0, 0, 255) if fp else (0, 255, 0)
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, f"{'FP' if fp else 'UAV'} {cf:.2f}",
                            (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1)

        cv2.putText(display, f"S=save SPACE=skip Q=quit | saved:{saved}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("Hard Negative Mining", display)
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            is_val = random.random() < CONFIG["val_split"]
            oi = out_img_val if is_val else out_img_train
            ol = out_lbl_val if is_val else out_lbl_train
            name = f"manual_{source_path.stem}_{counter[0]:06d}"
            save_negative(frame, oi, ol, name)
            counter[0] += 1
            saved += 1
            print(f"  [+] {name} ({'val' if is_val else 'train'})")
        i += 1

    cap.release()
    cv2.destroyAllWindows()
    return saved


# ══════════════════════════════════════════════════════════════════════════════
# ИСТОЧНИК 2 — COCO-128 (автозагрузка, без ключа)
# ══════════════════════════════════════════════════════════════════════════════

def download_coco128(out_dir: Path, target: int, counter: list) -> int:
    """
    Скачивает COCO-128 (~6 MB) и берёт оттуда target случайных изображений
    как фоны (пустые аннотации — в них нет дронов).
    """
    cache = out_dir / "_cache" / "coco128"
    zip_path = cache / "coco128.zip"
    cache.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        print("  Скачивание COCO-128...")
        # Несколько зеркал на случай если одно недоступно
        urls = [
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
            "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip",
        ]
        downloaded = False
        for url in urls:
            try:
                print(f"  URL: {url}")
                import requests
                r = requests.get(url, stream=True, timeout=30,
                                 allow_redirects=True)
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                received = 0
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                        received += len(chunk)
                        if total:
                            progress_bar(received, total)
                print()
                downloaded = True
                break
            except Exception as e:
                print(f"\n  [!] {url}: {e}")
        if not downloaded:
            print("  [!] Не удалось скачать COCO-128, пробуем альтернативные источники")
            return 0

    # Распаковываем
    extract = cache / "extracted"
    if not extract.exists():
        print("  Распаковка...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract)

    # Находим все изображения
    all_imgs = list((extract).rglob("*.jpg")) + list((extract).rglob("*.png"))
    random.shuffle(all_imgs)
    selected = all_imgs[:target]

    out_img_train = out_dir / "train" / "images"
    out_lbl_train = out_dir / "train" / "labels"
    out_img_val   = out_dir / "val"   / "images"
    out_lbl_val   = out_dir / "val"   / "labels"

    saved = 0
    for img_path in selected:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        is_val = random.random() < CONFIG["val_split"]
        oi = out_img_val if is_val else out_img_train
        ol = out_lbl_val if is_val else out_lbl_train
        name = f"coco128_{counter[0]:06d}"
        save_negative(frame, oi, ol, name)
        counter[0] += 1
        saved += 1

    print(f"  [OK] COCO-128: {saved} изображений")
    return saved


# ══════════════════════════════════════════════════════════════════════════════
# ИСТОЧНИК 3 — ROBOFLOW ПУБЛИЧНЫЕ ДАТАСЕТЫ (с API-ключом)
# ══════════════════════════════════════════════════════════════════════════════

def download_coco_val(out_dir: Path, target: int, counter: list) -> int:
    """
    Скачивает случайные изображения из COCO val2017.
    Содержит людей, улицы, здания, транспорт — идеальные негативы.
    Без API-ключа, прямые ссылки от cocodataset.org.
    """
    import requests, json

    # Аннотации val2017 (~1 MB)
    ann_url  = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    cache    = out_dir / "_cache" / "coco_val"
    cache.mkdir(parents=True, exist_ok=True)
    ann_zip  = cache / "annotations.zip"
    ann_file = cache / "annotations" / "instances_val2017.json"

    if not ann_file.exists():
        print("  Скачивание COCO val2017 аннотаций (~241 MB)...")
        try:
            r = requests.get(ann_url, stream=True, timeout=60, allow_redirects=True)
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            received = 0
            with open(ann_zip, "wb") as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
                    received += len(chunk)
                    if total: progress_bar(received, total)
            print()
            with zipfile.ZipFile(ann_zip) as z:
                z.extractall(cache)
        except Exception as e:
            print(f"\n  [!] COCO val аннотации: {e}")
            return 0

    # Берём случайные image_id
    with open(ann_file) as f:
        data = json.load(f)
    imgs = random.sample(data["images"], min(target, len(data["images"])))

    out_img_train = out_dir / "train" / "images"
    out_lbl_train = out_dir / "train" / "labels"
    out_img_val   = out_dir / "val"   / "images"
    out_lbl_val   = out_dir / "val"   / "labels"

    saved = 0
    for img_info in imgs:
        url = img_info["coco_url"]
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            arr = np.frombuffer(r.content, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            is_val = random.random() < CONFIG["val_split"]
            oi = out_img_val if is_val else out_img_train
            ol = out_lbl_val if is_val else out_lbl_train
            name = f"coco_val_{counter[0]:06d}"
            save_negative(frame, oi, ol, name)
            counter[0] += 1
            saved += 1
            progress_bar(saved, target)
        except Exception:
            continue
    print()
    print(f"  [OK] COCO val2017: {saved} изображений")
    return saved


def download_via_requests(url: str, dest: Path) -> bool:
    """Скачивает файл с прогрессом."""
    import requests
    try:
        r = requests.get(url, stream=True, timeout=30, allow_redirects=True)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        received = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
                received += len(chunk)
                if total: progress_bar(received, total)
        print()
        return True
    except Exception as e:
        print(f"\n  [!] {e}")
        return False


def download_coco_val_direct(out_dir: Path, target: int,
                             counter: list) -> int:
    """
    Скачивает изображения COCO val2017 напрямую по известным ID.
    Без аннотаций — только фото → пустые label-файлы (фон).
    URL: http://images.cocodataset.org/val2017/000000XXXXXX.jpg
    """
    import requests

    ids = COCO_VAL_IDS.copy()
    random.shuffle(ids)
    ids = ids[:target]

    out_img_train = out_dir / "train" / "images"
    out_lbl_train = out_dir / "train" / "labels"
    out_img_val   = out_dir / "val"   / "images"
    out_lbl_val   = out_dir / "val"   / "labels"

    saved  = 0
    failed = 0

    for img_id in ids:
        url = f"http://images.cocodataset.org/val2017/{img_id:012d}.jpg"
        try:
            r = requests.get(url, timeout=15, allow_redirects=True)
            if r.status_code != 200:
                failed += 1
                continue
            arr   = np.frombuffer(r.content, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                failed += 1
                continue
            is_val = random.random() < CONFIG["val_split"]
            oi = out_img_val if is_val else out_img_train
            ol = out_lbl_val if is_val else out_lbl_train
            name = f"coco_direct_{counter[0]:06d}"
            save_negative(frame, oi, ol, name)
            counter[0] += 1
            saved += 1
            progress_bar(saved, target)
        except Exception:
            failed += 1
            continue

    print()
    if failed:
        print(f"  [!] Не удалось скачать: {failed} (нет интернета или timeout)")
    print(f"  [OK] COCO val2017 direct: {saved} изображений")
    return saved


# ══════════════════════════════════════════════════════════════════════════════
# DATA.YAML
# ══════════════════════════════════════════════════════════════════════════════

def write_data_yaml(out_dir: Path):
    import yaml
    cfg = {
        "path":  str(out_dir.resolve()),
        "train": str((out_dir / "train" / "images").resolve()),
        "val":   str((out_dir / "val"   / "images").resolve()),
        "test":  str((out_dir / "val"   / "images").resolve()),
        "nc":    1,
        "names": ["BPLA"],
    }
    with open(out_dir / "data.yaml", "w") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)


def print_summary(out_dir: Path, total: int):
    train_n = len(list((out_dir / "train" / "images").glob("*.jpg")))
    val_n   = len(list((out_dir / "val"   / "images").glob("*.jpg")))

    print(f"\n{'═'*56}")
    print(f"  Всего негативов : {total}")
    print(f"  Train           : {train_n}")
    print(f"  Val             : {val_n}")
    print(f"  Папка           : {out_dir}")
    print(f"{'═'*56}")
    print(f"""
Добавьте в train.py в TRAIN_CONFIG["datasets"]:

    {{
        "train":     r"{(out_dir / 'train' / 'images')}",
        "val":       r"{(out_dir / 'val'   / 'images')}",
        "test":      r"{(out_dir / 'val'   / 'images')}",
        "data_yaml": r"{out_dir / 'data.yaml'}",
    }},

Затем дообучите:
    python train.py --name drone_with_negatives
""")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Hard Negative Mining — БПЛА")
    ap.add_argument("--source",   type=str, default=None,
                    help="Видео, папка с видео или фото")
    ap.add_argument("--weights",  type=str, default=None,
                    help="Путь к best.pt (нужен если --source указан)")
    ap.add_argument("--download", action="store_true",
                    help="Скачать публичные датасеты фонов")
    ap.add_argument("--manual",   action="store_true",
                    help="Ручной режим для видео")
    ap.add_argument("--strip",    type=str, default=None,
                    help="Папка с датасетом Roboflow — взять фото, "
                         "очистить аннотации, добавить как негативы")
    ap.add_argument("--api-key",  type=str, default=None,
                    help="Roboflow API-ключ (для --download с Roboflow)")
    ap.add_argument("--output",   type=str, default=None)
    args = ap.parse_args()

    if not args.source and not args.download and not args.strip:
        ap.print_help()
        return

    # ── Режим --strip: взять фото из Roboflow-датасета, обнулить аннотации ──
    if args.strip:
        strip_dir = Path(args.strip)
        out_dir   = Path(args.output or CONFIG["output_dir"])
        out_img_train, out_lbl_train, out_img_val, out_lbl_val = split_dest(out_dir)
        counter = [len(list(out_img_train.glob("*.jpg"))) +
                   len(list(out_img_val.glob("*.jpg")))]

        print(f"[STRIP] Источник: {strip_dir}")
        all_imgs = [p for p in strip_dir.rglob("*")
                    if p.suffix.lower() in IMG_EXTS]
        print(f"[STRIP] Найдено изображений: {len(all_imgs)}")

        saved = 0
        for i, img_path in enumerate(all_imgs):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            is_val = random.random() < CONFIG["val_split"]
            oi = out_img_val if is_val else out_img_train
            ol = out_lbl_val if is_val else out_lbl_train
            name = f"strip_{strip_dir.name}_{counter[0]:06d}"
            save_negative(frame, oi, ol, name)  # пустой .txt = фон
            counter[0] += 1
            saved += 1
            if i % 50 == 0:
                progress_bar(saved, len(all_imgs))

        print()
        write_data_yaml(out_dir)
        train_n = len(list(out_img_train.glob("*.jpg")))
        val_n   = len(list(out_img_val.glob("*.jpg")))
        print(f"[✓] Добавлено: {saved}  |  Всего негативов: train={train_n} val={val_n}")
        print("  Аннотации очищены — все изображения стали чистым фоном.")
        return

    random.seed(None)   # случайный seed для разнообразия

    out_dir = Path(args.output or CONFIG["output_dir"])
    out_img_train, out_lbl_train, out_img_val, out_lbl_val = split_dest(out_dir)

    counter     = [0]
    total_saved = 0

    # ── Источник 1: ваши видео ─────────────────────────────────────────────
    if args.source:
        if not args.weights:
            print("[!] Укажите --weights для обработки видео")
            return

        import torch
        from ultralytics import YOLO

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Модель: {args.weights}  |  {device}")
        model = YOLO(args.weights)

        source = Path(args.source)
        sources = (
            [source] if source.is_file()
            else [f for f in source.rglob("*")
                  if f.suffix.lower() in IMG_EXTS | {".mp4", ".avi", ".mov", ".mkv"}]
        )
        print(f"[INFO] Источников: {len(sources)}\n")

        for src in sources:
            print(f"[→] {src.name}")
            if args.manual:
                n = mine_manual(src, model, device,
                                out_img_train, out_lbl_train,
                                out_img_val, out_lbl_val, counter)
            else:
                n = mine_from_video(src, model, device,
                                    out_img_train, out_lbl_train,
                                    out_img_val, out_lbl_val, counter)
            print(f"  Сохранено: {n}")
            total_saved += n

        print(f"\n[✓] Из видео: {total_saved}")

    # ── Источник 2: COCO-128 (всегда бесплатно, без ключа) ────────────────
    if args.download:
        print("\n[DOWNLOAD] Публичные датасеты фонов")
        print("─" * 40)

        step = 1
        total_steps = 4

        # 1. COCO-128 (~128 фото, ~6 MB, без ключа)
        print(f"\n[{step}/{total_steps}] COCO-128 (~6 MB, без ключа)...")
        n = download_coco128(out_dir, target=200, counter=counter)
        total_saved += n
        step += 1

        # 2. COCO val2017 — люди, улицы, здания (800 фото)
        # Увеличиваем долю людей для борьбы с FP на персонал
        print(f"\n[{step}/{total_steps}] COCO val2017 — городские сцены и ЛЮДИ (800 фото)...")
        n = download_coco_val(out_dir, target=800, counter=counter)
        total_saved += n
        step += 1

        # 3. COCO val2017 прямые ссылки (~800 фото)
        print(f"\n[{step}/{total_steps}] COCO val2017 direct — люди, здания, улицы...")
        n = download_coco_val_direct(out_dir, target=800, counter=counter)
        total_saved += n
        step += 1

        # 4. Ещё один блок COCO val для разнообразия (~500 фото)
        print(f"\n[{step}/{total_steps}] COCO val2017 — дополнительные сцены...")
        n = download_coco_val_direct(out_dir, target=500, counter=counter)
        total_saved += n
        step += 1

    # ── Итог ──────────────────────────────────────────────────────────────
    write_data_yaml(out_dir)
    print_summary(out_dir, total_saved)


if __name__ == "__main__":
    main()
