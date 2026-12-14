#!/usr/bin/env python3
"""Пакетное кадрирование портретов «по грудь» с одинаковым размером лица.

python portrait_crop.py SRC DST --width 600 --height 800 [опции]

Полностью локально: OpenCV YuNet (ONNX-файл рядом со скриптом) для лица,
rawpy/LibRaw для RAW, Pillow для остальных форматов.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from crop_outputs import Job, OutputConflict, OutputStore, open_output_store

try:
    import rawpy
except ImportError:  # RAW станет недоступен, остальное работает
    rawpy = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

RAW_EXT = {".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng",
           ".orf", ".rw2", ".raf", ".pef", ".srw", ".erf", ".kdc", ".mrw", ".3fr", ".iiq"}
PIL_EXT = {".jpg", ".jpeg", ".jpe", ".tif", ".tiff", ".bmp", ".png", ".webp"}
SUPPORTED = RAW_EXT | PIL_EXT

MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/" + MODEL_NAME)
DETECT_LONG_SIDE = 1280
SRGB = ImageCms.createProfile("sRGB")
SRGB_BYTES = ImageCms.ImageCmsProfile(SRGB).tobytes()


# ----------------------------------------------------------------- загрузка

def _pil_to_rgb(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im)
    icc = im.info.get("icc_profile")
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im, dtype=np.float32)
        a = a / (65535.0 if a.max() > 255 else 255.0) * 255.0
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8), "L")
    elif im.mode == "F":
        a = np.asarray(im, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255.0
        im = Image.fromarray(a.astype(np.uint8), "L")
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    if icc and im.mode in ("RGB", "RGBA", "CMYK", "L"):
        try:
            src = ImageCms.ImageCmsProfile(BytesIO(icc))
            im = ImageCms.profileToProfile(im, src, SRGB, outputMode="RGB")
        except Exception:
            pass  # битый профиль — просто конвертируем как есть
    return np.asarray(im.convert("RGB"))


def load_rgb(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in RAW_EXT:
        if rawpy is None:
            raise RuntimeError("rawpy не установлен")
        with rawpy.imread(str(path)) as raw:
            # поворот по метаданным камеры rawpy применяет сам
            return raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=False)
    with Image.open(path) as im:
        im.load()
        return _pil_to_rgb(im)


# ----------------------------------------------------------------- детекция

@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float
    eyes: tuple | None = None  # ((rx, ry), (lx, ly)) — правый/левый глаз в кадре
    mouth: tuple | None = None

    @property
    def area(self):
        return self.w * self.h

    def eye_center(self):
        if self.eyes:
            (ax, ay), (bx, by) = self.eyes
            return (ax + bx) / 2, (ay + by) / 2
        return self.x + self.w / 2, self.y + 0.40 * self.h

    def roll_deg(self):
        if not self.eyes:
            return 0.0
        (ax, ay), (bx, by) = sorted(self.eyes)  # слева направо по x
        return math.degrees(math.atan2(by - ay, bx - ax))


class Detector:
    def __init__(self, kind: str, model: Path, score: float):
        self.kind = kind
        if kind == "yunet":
            self.net = cv2.FaceDetectorYN.create(str(model), "", (320, 320), score, 0.3, 5000)
        else:
            base = cv2.data.haarcascades
            self.face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
            self.eye = cv2.CascadeClassifier(base + "haarcascade_eye.xml")

    def detect(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        k = min(1.0, DETECT_LONG_SIDE / max(h, w))
        small = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else rgb
        faces = self._detect(small)
        if not faces and k < 1:  # мелкие лица на больших кадрах
            faces, k = self._detect(rgb), 1.0
        s = 1.0 / k
        out = []
        for f in faces:
            out.append(Face(f.x * s, f.y * s, f.w * s, f.h * s, f.score,
                            tuple((px * s, py * s) for px, py in f.eyes) if f.eyes else None,
                            tuple((px * s, py * s) for px, py in f.mouth) if f.mouth else None))
        return out

    def _detect(self, rgb: np.ndarray) -> list[Face]:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        if self.kind == "yunet":
            self.net.setInputSize((w, h))
            _, res = self.net.detect(bgr)
            if res is None:
                return []
            return [Face(r[0], r[1], r[2], r[3], float(r[14]),
                         eyes=((r[4], r[5]), (r[6], r[7])),
                         mouth=((r[10], r[11]), (r[12], r[13]))) for r in res]
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        min_side = max(30, min(h, w) // 20)
        rects = self.face.detectMultiScale(gray, 1.1, 6, minSize=(min_side, min_side))
        out = []
        for (x, y, fw, fh) in rects:
            roi = gray[y:y + fh // 2, x:x + fw]
            eyes = self.eye.detectMultiScale(roi, 1.1, 6, minSize=(fw // 10, fw // 10))
            pts = None
            if len(eyes) >= 2:
                e = sorted(eyes, key=lambda r: -r[2] * r[3])[:2]
                pts = tuple((x + ex + ew / 2, y + ey + eh / 2) for ex, ey, ew, eh in e)
                if abs(pts[0][0] - pts[1][0]) < fw * 0.2:
                    pts = None  # два «глаза» друг над другом — мусор
            out.append(Face(x, y, fw, fh, 1.0, eyes=pts))
        return out


# ----------------------------------------------------------------- геометрия

@dataclass
class Result:
    src: str
    dst: str = ""
    status: str = "ok"          # ok | review | no_face | error
    faces: int = 0
    face_ratio: float = 0.0     # итоговая высота лица / высота кадра
    scale: float = 0.0          # >1 — кадр растянут (апскейл)
    rotation: float = 0.0
    notes: list = field(default_factory=list)


def rotate_image(rgb, deg, center):
    h, w = rgb.shape[:2]
    m = cv2.getRotationMatrix2D(center, deg, 1.0)
    rotated = cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, m


def crop_inside_rotated_source(box, transform, img_w, img_h):
    x, y, w, h = box
    corners = np.array([[(x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)]],
                       dtype=np.float64)
    source = cv2.transform(corners, cv2.invertAffineTransform(transform))[0]
    # Запас в два пикселя оставляет опору кубической интерполяции внутри исходника.
    return bool(np.all(source >= 2) and np.all(source <= (img_w - 3, img_h - 3)))


def plan_crop(face: Face, img_w, img_h, cfg, notes):
    """Возвращает (x0, y0, cw, ch) окна кадрирования и флаг «нужна проверка»."""
    aspect = cfg.width / cfg.height
    ex, ey = face.eye_center()
    face_h = face.h * cfg.face_scale
    ch = face_h / cfg.face_ratio
    cw = ch * aspect
    review = False

    # Исходник меньше нужного окна — уменьшаем окно (лицо станет крупнее), в пределах допуска.
    fit = min(img_w / cw, img_h / ch, 1.0)
    if fit < 1.0:
        if fit < 1.0 - cfg.max_shrink:
            notes.append(f"мало поля вокруг лица: окно уменьшено на {100 * (1 - fit):.0f}%")
            review = True
        else:
            notes.append(f"окно уменьшено на {100 * (1 - fit):.0f}%")
        cw, ch = cw * fit, ch * fit

    x0 = ex - cw / 2
    y0 = ey - cfg.eye_line * ch
    want_x0, want_y0 = x0, y0
    x0 = min(max(x0, 0), img_w - cw)
    y0 = min(max(y0, 0), img_h - ch)

    if abs(x0 - want_x0) > 0.12 * cw:
        notes.append("лицо смещено от центра по горизонтали (край снимка)")
        review = True
    # Голова: от верхней кромки bbox нужен запас под волосы/макушку.
    head_top = face.y - cfg.head_margin * face_h
    if y0 > head_top + 1:
        notes.append("рискуем срезать макушку (лицо у верхнего края снимка)")
        review = True
    if want_y0 - y0 > 0.10 * ch:
        notes.append("линия глаз опущена: снизу не хватает снимка до груди")
        review = True
    return (x0, y0, cw, ch), review


# ----------------------------------------------------------------- обработка

_DET: Detector | None = None
_CFG = None


def _init(cfg):
    global _DET, _CFG
    _CFG = cfg
    cv2.setNumThreads(1)
    _DET = Detector(cfg.detector, Path(cfg.model), cfg.min_score)


def process(job: Job) -> Result:
    cfg, det = _CFG, _DET
    r = Result(src=job.source)
    try:
        rgb = load_rgb(job.path)
        faces = det.detect(rgb)
        if not faces:  # возможно, битая EXIF-ориентация
            for code, label in ((cv2.ROTATE_90_CLOCKWISE, 90), (cv2.ROTATE_90_COUNTERCLOCKWISE, -90)):
                rot = cv2.rotate(rgb, code)
                faces = det.detect(rot)
                if faces:
                    rgb = rot
                    r.notes.append(f"снимок повёрнут на {label}° (ориентация в EXIF неверна?)")
                    break
        r.faces = len(faces)
        if not faces:
            r.status = "no_face"
            return r

        faces.sort(key=lambda f: -f.area)
        face = faces[0]
        if len(faces) > 1:
            if faces[1].area > 0.35 * face.area:
                r.notes.append(f"несколько лиц ({len(faces)}), взято крупнейшее")
                r.status = "review"
            else:
                r.notes.append(f"посторонние лица ({len(faces) - 1}) проигнорированы")

        transform = None
        roll = face.roll_deg()
        if cfg.straighten and abs(roll) > cfg.roll_threshold:
            if abs(roll) > 25:
                r.notes.append(f"сильный наклон головы {roll:.0f}°, не выравниваю")
            else:
                center = face.eye_center()
                rotated, matrix = rotate_image(rgb, roll, center)
                refound = det.detect(rotated)
                matched = min(refound, key=lambda f: math.dist(f.eye_center(), center), default=None)
                if matched is not None and math.dist(matched.eye_center(), center) <= 0.25 * min(face.w, face.h):
                    rgb, faces, face, transform = rotated, refound, matched, matrix
                    r.rotation = round(roll, 1)
                else:
                    r.notes.append("после выравнивания не удалось подтвердить выбранное лицо")
                    r.status = "review"

        ih, iw = rgb.shape[:2]
        (x0, y0, cw, ch), review = plan_crop(face, iw, ih, cfg, r.notes)
        if review:
            r.status = "review"

        x0i, y0i = int(round(x0)), int(round(y0))
        cwi, chi = min(int(round(cw)), iw - x0i), min(int(round(ch)), ih - y0i)
        box = (x0i, y0i, cwi, chi)
        if (x0i > face.x or y0i > face.y
                or x0i + cwi < face.x + face.w or y0i + chi < face.y + face.h):
            r.notes.append("окно кадра обрезает выбранное лицо")
            r.status = "review"
        if transform is not None and not crop_inside_rotated_source(box, transform, iw, ih):
            r.notes.append("после выравнивания окно захватывает заполненную кромку")
            r.status = "review"
        crop = rgb[y0i:y0i + chi, x0i:x0i + cwi]
        r.scale = round(cfg.height / chi, 2)
        if r.scale > cfg.max_upscale:
            r.notes.append(f"низкое разрешение: растяжение x{r.scale}")
            r.status = "review"
        out = Image.fromarray(crop).resize((cfg.width, cfg.height), Image.LANCZOS)
        r.face_ratio = round(face.h * cfg.face_scale / chi, 3)

        out.save(cfg.stage / job.name, "JPEG", quality=cfg.quality, subsampling=0, optimize=True,
                 icc_profile=SRGB_BYTES)

        if cfg.debug:
            save_debug(rgb, faces, face, box, cfg.stage / "_debug" / job.name)
    except Exception as e:  # один битый файл не должен ронять пакет
        r.status = "error"
        r.notes.append(f"{type(e).__name__}: {e}")
    return r


def save_debug(rgb, faces, face, box, dst: Path):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    t = max(2, max(img.shape[:2]) // 400)
    for f in faces:
        col = (0, 255, 0) if f is face else (0, 165, 255)
        cv2.rectangle(img, (int(f.x), int(f.y)), (int(f.x + f.w), int(f.y + f.h)), col, t)
        for p in (f.eyes or ()) + (f.mouth or ()):
            cv2.circle(img, (int(p[0]), int(p[1])), t * 2, (0, 0, 255), -1)
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), t * 2)
    k = min(1.0, 1200 / max(img.shape[:2]))
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    encoded, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not encoded:
        raise OSError(f"не удалось сохранить разметку: {dst.name}")
    dst.write_bytes(buffer.tobytes())


# ----------------------------------------------------------------- CLI

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="папка с исходниками")
    p.add_argument("dst", help="папка для результата")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--face-ratio", type=float, default=0.30,
                   help="высота лица (bbox детектора) / высота кадра; больше — крупнее лицо (0.30)")
    p.add_argument("--eye-line", type=float, default=0.38,
                   help="положение линии глаз от верха кадра, доля высоты (0.38)")
    p.add_argument("--head-margin", type=float, default=0.30,
                   help="минимальный запас над верхом bbox лица, в высотах лица (0.30)")
    p.add_argument("--max-shrink", type=float, default=0.15,
                   help="насколько можно уменьшить окно, если снимок мал, без отправки в review (0.15)")
    p.add_argument("--max-upscale", type=float, default=1.5,
                   help="допустимое растяжение кадра до целевого размера (1.5)")
    p.add_argument("--no-straighten", dest="straighten", action="store_false",
                   help="не выравнивать наклон головы по линии глаз")
    p.add_argument("--roll-threshold", type=float, default=3.0, help="порог выравнивания, градусы (3)")
    p.add_argument("--quality", type=int, default=92)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--detector", choices=("yunet", "haar"), default="yunet",
                   help="yunet (рекомендуется) или haar (запасной, менее точный)")
    p.add_argument("--model", default=str(Path(__file__).with_name(MODEL_NAME)))
    p.add_argument("--min-score", type=float, default=0.7, help="порог уверенности YuNet (0.7)")
    p.add_argument("--face-scale", type=float, default=None,
                   help="поправка размера bbox к единому масштабу (по умолчанию 1.0 для yunet, 0.85 для haar)")
    p.add_argument("--recursive", action="store_true", help="обходить подпапки")
    p.add_argument("--overwrite", action="store_true", help="перезаписывать существующие JPEG")
    p.add_argument("--debug", action="store_true", help="сохранять разметку в DST/_debug")
    a = p.parse_args(argv)
    if a.face_scale is None:
        a.face_scale = 1.0 if a.detector == "yunet" else 0.85
    return a


def main(argv=None):
    cfg = parse_args(argv)
    src, dst = Path(cfg.src), Path(cfg.dst)
    if not src.is_dir():
        sys.exit(f"нет папки {src}")
    if cfg.detector == "yunet" and not Path(cfg.model).is_file():
        sys.exit(f"нет модели {cfg.model}\nскачайте: curl -L -o {cfg.model} {MODEL_URL}")
    if src.resolve() == dst.resolve():
        sys.exit("SRC и DST должны различаться")
    dst.mkdir(parents=True, exist_ok=True)
    dst = dst.resolve()

    it = src.rglob("*") if cfg.recursive else src.iterdir()
    files = sorted(f for f in it if f.is_file() and f.suffix.lower() in SUPPORTED
                   and dst not in f.resolve().parents)
    try:
        with open_output_store(dst) as store:
            jobs = store.prepare(files, src, cfg.overwrite)
            print(f"файлов: {len(files)}, к обработке: {len(jobs)}, воркеров: {cfg.workers}")
            if jobs:
                run_batch(cfg, store, jobs)
    except OutputConflict as exc:
        sys.exit(str(exc))


def run_batch(cfg, store: OutputStore, jobs: list[Job]):
    results = []
    with store.stage_directory() as stage:
        cfg.stage = stage
        if cfg.debug:
            (cfg.stage / "_debug").mkdir()
        with ProcessPoolExecutor(cfg.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init, initargs=(cfg,)) as ex:
            futs = {ex.submit(process, job): job for job in jobs}
            bar = tqdm(total=len(futs), unit="фото") if tqdm else None
            for fu in as_completed(futs):
                result = fu.result()
                try:
                    result.dst = store.publish(futs[fu], result.status, cfg.stage, cfg.debug)
                except OSError as exc:
                    result.status = "error"
                    result.notes.append(f"{type(exc).__name__}: {exc}")
                results.append(result)
                if bar:
                    bar.update()
            if bar:
                bar.close()

    results.sort(key=lambda r: r.src)
    rep = store.dst / "report.csv"
    new = not rep.exists() or cfg.overwrite
    with open(rep, "w" if new else "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        if new:
            w.writerow(["file", "output", "status", "faces", "face_ratio", "scale", "rotation", "notes"])
        for r in results:
            w.writerow([r.src, r.dst, r.status, r.faces, r.face_ratio, r.scale, r.rotation,
                        " | ".join(r.notes)])

    from collections import Counter
    c = Counter(r.status for r in results)
    print("итог: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())) + f"\nотчёт: {rep}")
    for r in results:
        if r.status in ("error", "no_face"):
            print(f"  {r.status:8} {r.src}  {' | '.join(r.notes)}")


if __name__ == "__main__":
    main()
