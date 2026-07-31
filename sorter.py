#!/usr/bin/env python3
"""
GPU-accelerated photo sorter by face.

Pipeline:
  1. Detect faces + extract 512-d embeddings with InsightFace (buffalo_l) on CUDA
  2. Cluster embeddings with DBSCAN (cosine distance) - no need to know person count
  3. Copy (or symlink/move) photos into person_XX folders; photos with multiple
     faces land in every matching person's folder

Install:
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

  From scratch (order matters - insightface pulls in the CPU onnxruntime,
  which shadows onnxruntime-gpu, so install it last):
    pip install insightface scikit-learn opencv-python numpy tqdm
    pip uninstall -y onnxruntime
    pip install "onnxruntime-gpu[cuda,cudnn]"

Usage:
  python face_sorter.py --input ~/Photos --output ~/SortedPhotos
  python face_sorter.py --input ~/Photos --output ~/Sorted --eps 0.45 --mode symlink
"""

import argparse
import os
import shutil
import pickle
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize

import onnxruntime as ort
from insightface.app import FaceAnalysis

# pip's nvidia-* wheels aren't on the loader path; without this the CUDA
# provider fails to load and everything silently runs on CPU.
ort.preload_dlls()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def find_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def load_image(path: Path):
    """cv2.imread fails on non-ascii paths on Windows; use imdecode instead."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def extract_embeddings(image_paths, det_size=640, min_face=40, cache_file=None):
    """Run detection + embedding on GPU. Returns list of records:
    {path, bbox, embedding, det_score}"""
    if cache_file and Path(cache_file).exists():
        print(f"Loading cached embeddings from {cache_file}")
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(det_size, det_size))

    records = []
    for path in tqdm(image_paths, desc="Extracting faces"):
        img = load_image(path)
        if img is None:
            continue

        # Downscale huge images to keep VRAM + speed sane
        h, w = img.shape[:2]
        scale = 1.0
        if max(h, w) > 2500:
            scale = 2500 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        try:
            faces = app.get(img)
        except Exception as e:
            print(f"  skipped {path.name}: {e}")
            continue

        for face in faces:
            # bbox is in the (possibly downscaled) coords the detector saw, which
            # is the right space to judge how many real pixels it had to work with
            x1, y1, x2, y2 = face.bbox
            if (x2 - x1) < min_face or (y2 - y1) < min_face:
                continue  # too small to be reliable
            if face.det_score < 0.55:
                continue  # low-confidence detection
            records.append({
                "path": str(path),
                # ...but store it against the original image, since that's what
                # save_face_thumbnail re-reads off disk
                "bbox": (face.bbox / scale).tolist(),
                "embedding": face.normed_embedding.astype(np.float32),
                "det_score": float(face.det_score),
            })

    if cache_file:
        with open(cache_file, "wb") as f:
            pickle.dump(records, f)
        print(f"Cached {len(records)} face embeddings to {cache_file}")

    return records


def cluster_faces(records, eps=0.5, min_samples=2):
    """DBSCAN over cosine distance. eps ~0.4-0.6 works well for ArcFace
    embeddings; lower = stricter (may split one person), higher = looser
    (may merge lookalikes)."""
    if not records:
        return np.array([])
    X = normalize(np.stack([r["embedding"] for r in records]))
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine",
                    n_jobs=-1).fit_predict(X)
    return labels


def save_face_thumbnail(record, dest: Path):
    """Save a cropped face as the folder's cover image so you can see who's who."""
    img = load_image(Path(record["path"]))
    if img is None:
        return
    x1, y1, x2, y2 = [int(v) for v in record["bbox"]]
    pad = int((x2 - x1) * 0.3)
    h, w = img.shape[:2]
    crop = img[max(0, y1 - pad):min(h, y2 + pad),
               max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size:
        cv2.imwrite(str(dest), crop)


def place(src: Path, dest: Path, mode: str):
    if dest.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dest)
    elif mode == "symlink":
        os.symlink(src.resolve(), dest)
    elif mode == "move":
        shutil.move(str(src), str(dest))


def sort_photos(records, labels, output_dir: Path, mode="copy"):
    output_dir.mkdir(parents=True, exist_ok=True)

    # cluster label -> set of photo paths, plus best face per cluster for thumbnail
    cluster_photos = defaultdict(set)
    best_face = {}
    for rec, label in zip(records, labels):
        cluster_photos[label].add(rec["path"])
        if label != -1:
            if label not in best_face or rec["det_score"] > best_face[label]["det_score"]:
                best_face[label] = rec

    # Sort clusters by size so person_01 is the most common person
    sized = sorted(
        ((lbl, photos) for lbl, photos in cluster_photos.items() if lbl != -1),
        key=lambda kv: -len(kv[1]),
    )

    for i, (label, photos) in enumerate(sized, start=1):
        folder = output_dir / f"person_{i:02d}"
        folder.mkdir(exist_ok=True)
        save_face_thumbnail(best_face[label], folder / "_face.jpg")
        for p in photos:
            place(Path(p), folder / Path(p).name, mode)
        print(f"person_{i:02d}: {len(photos)} photos")

    # Unclustered faces (noise) -> unknown/
    if -1 in cluster_photos:
        unknown = output_dir / "unknown"
        unknown.mkdir(exist_ok=True)
        clustered_paths = {p for lbl, ps in cluster_photos.items()
                           if lbl != -1 for p in ps}
        only_unknown = cluster_photos[-1] - clustered_paths
        for p in only_unknown:
            place(Path(p), unknown / Path(p).name, mode)
        print(f"unknown: {len(only_unknown)} photos")


def main():
    ap = argparse.ArgumentParser(description="Sort photos into folders by face (GPU)")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--eps", type=float, default=0.5,
                    help="DBSCAN cosine distance threshold (0.4 strict - 0.6 loose)")
    ap.add_argument("--min-samples", type=int, default=2,
                    help="Min faces to form a person cluster")
    ap.add_argument("--min-face", type=int, default=40,
                    help="Ignore faces smaller than this many pixels")
    ap.add_argument("--det-size", type=int, default=640,
                    help="Detector input size; 1024 finds smaller faces, slower")
    ap.add_argument("--mode", choices=["copy", "symlink", "move"], default="copy")
    ap.add_argument("--cache", default="face_cache.pkl",
                    help="Embedding cache so re-runs with different eps are instant")
    args = ap.parse_args()

    images = find_images(args.input)
    print(f"Found {len(images)} images")

    records = extract_embeddings(images, det_size=args.det_size,
                                 min_face=args.min_face, cache_file=args.cache)
    print(f"Extracted {len(records)} faces")

    labels = cluster_faces(records, eps=args.eps, min_samples=args.min_samples)
    n_people = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"Found {n_people} distinct people")

    sort_photos(records, labels, args.output, mode=args.mode)
    print("Done.")


if __name__ == "__main__":
    main()