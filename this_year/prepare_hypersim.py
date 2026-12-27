"""
prepare_hypersim.py - Fast, resumable selective Hypersim downloader + sparse YOLO converter.

Optimizations for large-scale (~20,000 sparse images) downloads:
  - Reads each ZIP member in a SINGLE HTTP Range request (local header + payload together).
  - Extracts boxes from `semantic.hdf5` + `semantic_instance.hdf5` in memory (no huge HDF5 files saved).
  - Only downloads `tonemap.jpg` (+ optional `diffuse_reflectance.jpg` / `diffuse_illumination.jpg`)
    for frames that pass the sparse object filter (`--min_objs` .. `--max_objs`).
  - Caches per-scene results in `archive/hypersim/box_cache/{scene}.json` for instant resume.

Usage (from this_year/):
  python prepare_hypersim.py --scenes_per_split 400 50 50 --frame_stride 1 --max_objs 7 --save_gt --workers 12
"""

from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import os
import random
import shutil
import struct
import time
import urllib.parse
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import yaml
from PIL import Image

CDN_BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"

NYU40_NAMES: dict[int, str] = {
    1: "wall",
    2: "floor",
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    8: "door",
    9: "window",
    10: "bookshelf",
    11: "picture",
    12: "counter",
    13: "blinds",
    14: "desk",
    15: "shelves",
    16: "curtain",
    17: "dresser",
    18: "pillow",
    19: "mirror",
    20: "floor_mat",
    21: "clothes",
    22: "ceiling",
    23: "books",
    24: "refrigerator",
    25: "television",
    26: "paper",
    27: "towel",
    28: "shower_curtain",
    29: "box",
    30: "whiteboard",
    31: "person",
    32: "night_stand",
    33: "toilet",
    34: "sink",
    35: "lamp",
    36: "bathtub",
    37: "bag",
    38: "otherstructure",
    39: "otherfurniture",
    40: "otherprop",
}

DEFAULT_EXCLUDE_IDS = {0, 1, 2, 22, 38, 39, 40}


class SeekableHTTPFile(io.RawIOBase):
    """Minimal seekable read-only file backed by HTTPS Range requests (keep-alive)."""

    def __init__(self, url: str, timeout: int = 30, retries: int = 5):
        parsed = urllib.parse.urlparse(url)
        self.host = parsed.netloc
        self.path = parsed.path
        self.timeout = timeout
        self.retries = retries
        self.pos = 0
        self._conn: http.client.HTTPSConnection | None = None
        self.size = self._probe_size()

    def _get_conn(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def range_get(self, start: int, end: int) -> tuple[int, http.client.HTTPMessage, bytes]:
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                conn = self._get_conn()
                conn.request(
                    "GET",
                    self.path,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "curl/8.0",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
                data = resp.read()
                if resp.status in (200, 206):
                    return resp.status, resp.headers, data
                raise RuntimeError(f"HTTP {resp.status} for {self.path}")
            except Exception as e:
                last_err = e
                self._reset_conn()
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Range GET failed for {self.path} [{start}-{end}]: {last_err}")

    def _probe_size(self) -> int:
        status, headers, _ = self.range_get(0, 0)
        cr = headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.split("/")[-1])
        cl = headers.get("Content-Length")
        if cl is not None and status == 200:
            return int(cl)
        raise RuntimeError(f"Server did not return Content-Range for {self.path}")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            if size == 0:
                return b""
            end = min(self.size - 1, self.pos + size - 1)
        _, _, data = self.range_get(self.pos, end)
        self.pos += len(data)
        return data

    def close(self) -> None:
        self._reset_conn()
        super().close()


def read_zip_member_fast(http_file: SeekableHTTPFile, zf: zipfile.ZipFile, zinfo: zipfile.ZipInfo) -> bytes:
    """Fetch local header + compressed payload in a SINGLE HTTP Range request."""
    off = zinfo.header_offset
    # Over-fetch slightly (256 bytes) to cover local extra field without a second round-trip
    est_end = min(http_file.size - 1, off + 30 + len(zinfo.filename.encode("utf-8")) + 256 + zinfo.compress_size)
    _, _, buf = http_file.range_get(off, est_end)
    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
        return zf.read(zinfo)
    fname_len, extra_len = struct.unpack("<HH", buf[26:30])
    data_start = 30 + fname_len + extra_len
    data_end = data_start + zinfo.compress_size
    if data_end > len(buf):
        return zf.read(zinfo)
    raw = buf[data_start:data_end]
    if zinfo.compress_type == zipfile.ZIP_STORED:
        return raw
    if zinfo.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -zlib.MAX_WBITS)
    return zf.read(zinfo)


def extract_boxes_from_arrays(
    sem: np.ndarray,
    inst: np.ndarray,
    exclude_ids: set[int],
    min_side: int,
    min_pixels: int,
) -> list[list[float]]:
    """Fast vectorized extraction of [nyu40_id, cx, cy, bw, bh] from semantic & instance arrays."""
    H, W = inst.shape[:2]
    # Filter valid positive instance IDs
    valid = inst > 0
    if not valid.any():
        return []

    inst_flat = inst[valid]
    sem_flat = sem[valid]
    ys_all, xs_all = np.nonzero(valid)

    # Group by instance ID via argsort (much faster than looping np.where)
    order = np.argsort(inst_flat, kind="mergesort")
    inst_s = inst_flat[order]
    sem_s = sem_flat[order]
    ys_s = ys_all[order]
    xs_s = xs_all[order]

    change = np.flatnonzero(np.diff(inst_s)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [inst_s.size]))

    boxes: list[list[float]] = []
    for s, e in zip(starts, ends):
        if (e - s) < min_pixels:
            continue
        sv = sem_s[s:e]
        sv = sv[sv > 0]
        if sv.size == 0:
            continue
        nyu_id = int(np.bincount(sv).argmax())
        if nyu_id in exclude_ids or nyu_id not in NYU40_NAMES:
            continue
        xs = xs_s[s:e]
        ys = ys_s[s:e]
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        if (x2 - x1) < min_side or (y2 - y1) < min_side:
            continue
        cx = (x1 + x2) / (2.0 * W)
        cy = (y1 + y2) / (2.0 * H)
        bw = (x2 - x1) / float(W)
        bh = (y2 - y1) / float(H)
        boxes.append([nyu_id, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)])

    return boxes


def process_one_scene(
    scene: str,
    wanted_frames: list[tuple[str, int]],
    cache_dir: Path,
    box_cache_dir: Path,
    exclude_ids: set[int],
    min_objs: int,
    max_objs: int,
    min_side: int,
    min_pixels: int,
    save_gt: bool,
) -> tuple[str, int, int, int]:
    """
    Process one Hypersim scene:
      1. Reuse local cached HDF5s or box_cache JSON if available; otherwise fetch HDF5s in memory.
      2. Only download RGB + GT JPEGs for frames matching [min_objs, max_objs].
    Returns (scene, scanned, kept_sparse, jpegs_downloaded).
    """
    scene_dir = cache_dir / scene
    cache_json = box_cache_dir / f"{scene}.json"
    cached_boxes: dict[str, list[list[float]]] = {}
    if cache_json.exists():
        try:
            cached_boxes = json.loads(cache_json.read_text(encoding="utf-8"))
        except Exception:
            cached_boxes = {}

    # Check if we need remote access at all
    need_remote_hdf5 = []
    for cam, fid in wanted_frames:
        key = f"{cam}_{fid:04d}"
        if key in cached_boxes:
            continue
        fstr = f"{fid:04d}"
        sem_local = scene_dir / f"images/scene_{cam}_geometry_hdf5/frame.{fstr}.semantic.hdf5"
        inst_local = scene_dir / f"images/scene_{cam}_geometry_hdf5/frame.{fstr}.semantic_instance.hdf5"
        if sem_local.exists() and inst_local.exists():
            with h5py.File(sem_local, "r") as f1, h5py.File(inst_local, "r") as f2:
                cached_boxes[key] = extract_boxes_from_arrays(
                    f1["dataset"][:], f2["dataset"][:], exclude_ids, min_side, min_pixels
                )
        else:
            need_remote_hdf5.append((cam, fid, key))

    def missing_jpegs_for(cam: str, fid: int) -> list[tuple[str, Path]]:
        fstr = f"{fid:04d}"
        rels = [f"images/scene_{cam}_final_preview/frame.{fstr}.tonemap.jpg"]
        if save_gt:
            rels.extend([
                f"images/scene_{cam}_final_preview/frame.{fstr}.diffuse_reflectance.jpg",
                f"images/scene_{cam}_final_preview/frame.{fstr}.diffuse_illumination.jpg",
            ])
        out_list = []
        for rel in rels:
            dst = scene_dir / rel
            if not dst.exists() or dst.stat().st_size == 0:
                out_list.append((f"{scene}/{rel}", dst))
        return out_list

    # Also check if any already-known sparse frame is missing JPEGs
    need_jpegs_known = []
    for cam, fid in wanted_frames:
        key = f"{cam}_{fid:04d}"
        if key in cached_boxes and (min_objs <= len(cached_boxes[key]) <= max_objs):
            need_jpegs_known.extend(missing_jpegs_for(cam, fid))

    jpegs_dl = 0
    if need_remote_hdf5 or need_jpegs_known:
        url = f"{CDN_BASE}/{scene}.zip"
        with SeekableHTTPFile(url) as http_f:
            with zipfile.ZipFile(http_f, "r") as zf:
                info_map = {zi.filename: zi for zi in zf.infolist()}

                # Fetch missing JPEGs for already-known sparse frames
                for zname, dst in need_jpegs_known:
                    zi = info_map.get(zname)
                    if zi is None:
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(read_zip_member_fast(http_f, zf, zi))
                    jpegs_dl += 1

                # Fetch HDF5s in memory, filter on the fly, then fetch JPEGs only if sparse
                for cam, fid, key in need_remote_hdf5:
                    fstr = f"{fid:04d}"
                    sem_zi = info_map.get(f"{scene}/images/scene_{cam}_geometry_hdf5/frame.{fstr}.semantic.hdf5")
                    inst_zi = info_map.get(f"{scene}/images/scene_{cam}_geometry_hdf5/frame.{fstr}.semantic_instance.hdf5")
                    if sem_zi is None or inst_zi is None:
                        continue
                    sem_bytes = read_zip_member_fast(http_f, zf, sem_zi)
                    inst_bytes = read_zip_member_fast(http_f, zf, inst_zi)
                    with h5py.File(io.BytesIO(sem_bytes), "r") as f1, h5py.File(io.BytesIO(inst_bytes), "r") as f2:
                        boxes = extract_boxes_from_arrays(
                            f1["dataset"][:], f2["dataset"][:], exclude_ids, min_side, min_pixels
                        )
                    cached_boxes[key] = boxes
                    if min_objs <= len(boxes) <= max_objs:
                        for zname, dst in missing_jpegs_for(cam, fid):
                            zi = info_map.get(zname)
                            if zi is None:
                                continue
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(read_zip_member_fast(http_f, zf, zi))
                            jpegs_dl += 1

    # Save box cache for instant future resume / re-filtering
    box_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(cached_boxes), encoding="utf-8")

    scanned = sum(1 for cam, fid in wanted_frames if f"{cam}_{fid:04d}" in cached_boxes)
    kept = sum(
        1 for cam, fid in wanted_frames
        if f"{cam}_{fid:04d}" in cached_boxes and (min_objs <= len(cached_boxes[f"{cam}_{fid:04d}"]) <= max_objs)
    )
    return scene, scanned, kept, jpegs_dl


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_argparser() -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Fast selective Hypersim download + sparse YOLO converter")
    p.add_argument("--meta_csv", type=str,
                   default=str(here.parent / "archive" / "hypersim" / "metadata_images_split_scene_v1.csv"))
    p.add_argument("--cache_dir", type=str,
                   default=str(here.parent / "archive" / "hypersim" / "scenes"))
    p.add_argument("--box_cache_dir", type=str,
                   default=str(here.parent / "archive" / "hypersim" / "box_cache"))
    p.add_argument("--out", type=str,
                   default=str(here.parent / "dataset" / "hypersim_sparse_yolo"))
    p.add_argument("--scenes_per_split", type=int, nargs=3, default=(400, 50, 50),
                   metavar=("TRAIN", "VAL", "TEST"),
                   help="Max Hypersim scenes to process per official split (400 50 50 = all 456 scenes)")
    p.add_argument("--frame_stride", type=int, default=1,
                   help="Keep every N-th frame along each camera trajectory")
    p.add_argument("--topk", type=int, default=12,
                   help="Keep the top-K most frequent foreground NYU40 classes")
    p.add_argument("--min_objs", type=int, default=1)
    p.add_argument("--max_objs", type=int, default=7,
                   help="Maximum foreground objects per image (keeps scenes sparse)")
    p.add_argument("--min_side", type=int, default=16)
    p.add_argument("--min_pixels", type=int, default=150)
    p.add_argument("--exclude_arch", action="store_true",
                   help="Also exclude door (8) and window (9)")
    p.add_argument("--save_gt", action="store_true",
                   help="Also download diffuse_reflectance.jpg and diffuse_illumination.jpg previews")
    p.add_argument("--workers", type=int, default=12,
                   help="Parallel scene download threads")
    p.add_argument("--skip_download", action="store_true",
                   help="Skip downloading and only build YOLO output from cached files")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    meta_csv = Path(args.meta_csv)
    cache_dir = Path(args.cache_dir)
    box_cache_dir = Path(args.box_cache_dir)
    out = Path(args.out)

    exclude_ids = set(DEFAULT_EXCLUDE_IDS)
    if args.exclude_arch:
        exclude_ids.update({8, 9})

    # 1. Read official Hypersim split metadata
    scenes_by_split: dict[str, dict[str, list[tuple[str, int]]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    with meta_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["included_in_public_release"] != "True":
                continue
            sp = row["split_partition_name"]
            if sp not in scenes_by_split:
                continue
            fid = int(row["frame_id"])
            if fid % args.frame_stride != 0:
                continue
            scenes_by_split[sp][row["scene_name"]].append((row["camera_name"], fid))

    rng = random.Random(args.seed)
    selected: list[tuple[str, str, list[tuple[str, int]]]] = []
    for sp, count in zip(("train", "val", "test"), args.scenes_per_split):
        all_scenes = sorted(scenes_by_split[sp].keys())
        rng.shuffle(all_scenes)
        chosen = all_scenes[:count]
        for sc in chosen:
            selected.append((sp, sc, scenes_by_split[sp][sc]))
        print(f"Split {sp}: selected {len(chosen)}/{len(all_scenes)} scenes "
              f"({sum(len(scenes_by_split[sp][sc]) for sc in chosen)} frames @ stride={args.frame_stride})", flush=True)

    # 2. Parallel in-memory HDF5 scan + selective JPEG download
    if not args.skip_download:
        cache_dir.mkdir(parents=True, exist_ok=True)
        box_cache_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        tot_scanned = 0
        tot_kept = 0
        print(f"Processing {len(selected)} scenes with {args.workers} workers...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    process_one_scene,
                    sc, frames, cache_dir, box_cache_dir,
                    exclude_ids, args.min_objs, args.max_objs,
                    args.min_side, args.min_pixels, args.save_gt,
                ): (sp, sc)
                for sp, sc, frames in selected
            }
            done_cnt = 0
            for fut in as_completed(futs):
                sp, sc = futs[fut]
                done_cnt += 1
                try:
                    _, n_sc, n_kp, n_dl = fut.result()
                    tot_scanned += n_sc
                    tot_kept += n_kp
                    if done_cnt % 10 == 0 or done_cnt == len(selected):
                        print(
                            f"  [{done_cnt}/{len(selected)}] total scanned={tot_scanned}, "
                            f"sparse_kept={tot_kept} (last {sp}/{sc}: +{n_kp} sparse, {n_dl} jpgs) "
                            f"[{time.time()-t0:.1f}s]",
                            flush=True,
                        )
                except Exception as e:
                    print(f"  [{done_cnt}/{len(selected)}] {sp}/{sc}: FAILED ({e})", flush=True)

    # 3. Collect all sparse frames from box_cache
    parsed = []
    class_counts: Counter[int] = Counter()
    total_scanned = 0
    for sp, sc, frames in selected:
        cache_json = box_cache_dir / f"{sc}.json"
        if not cache_json.exists():
            continue
        sc_boxes = json.loads(cache_json.read_text(encoding="utf-8"))
        sc_dir = cache_dir / sc
        for cam, fid in frames:
            key = f"{cam}_{fid:04d}"
            if key not in sc_boxes:
                continue
            total_scanned += 1
            boxes = sc_boxes[key]
            if not (args.min_objs <= len(boxes) <= args.max_objs):
                continue
            fstr = f"{fid:04d}"
            rgb_p = sc_dir / f"images/scene_{cam}_final_preview/frame.{fstr}.tonemap.jpg"
            if not rgb_p.exists():
                continue
            for b in boxes:
                class_counts[int(b[0])] += 1
            parsed.append((sp, sc, cam, fid, rgb_p, boxes))

    if not parsed:
        raise SystemExit("No sparse frames matched! Try increasing --max_objs or checking downloads.")

    top_ids = [nid for nid, _ in class_counts.most_common(args.topk)]
    classes = [NYU40_NAMES[nid] for nid in top_ids]
    cid = {nid: i for i, nid in enumerate(top_ids)}
    print(f"Scanned {total_scanned} frames -> kept {len(parsed)} sparse frames ({args.min_objs}..{args.max_objs} objs)", flush=True)
    print("Selected classes:", classes, flush=True)

    # 4. Write YOLO dataset (clean old split dirs first)
    for s in ("train", "val", "test"):
        for sub in ("images", "labels", "gt_reflectance", "gt_illumination"):
            d = out / sub / s
            if d.exists():
                shutil.rmtree(d)
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
        if args.save_gt:
            (out / "gt_reflectance" / s).mkdir(parents=True, exist_ok=True)
            (out / "gt_illumination" / s).mkdir(parents=True, exist_ok=True)

    kept = Counter()
    box_cnt = {s: Counter() for s in ("train", "val", "test")}
    obj_hist = Counter()

    for sp, sc, cam, fid, rgb_p, boxes in parsed:
        lines = []
        for nyu_id, cx, cy, bw, bh in boxes:
            nyu_id = int(nyu_id)
            if nyu_id not in cid:
                continue
            lines.append(f"{cid[nyu_id]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if not (args.min_objs <= len(lines) <= args.max_objs):
            continue

        stem = f"{sc}_{cam}_{fid:04d}"
        link_or_copy(rgb_p, out / "images" / sp / f"{stem}.jpg")
        (out / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        if args.save_gt:
            fstr = f"{fid:04d}"
            r_p = cache_dir / sc / f"images/scene_{cam}_final_preview/frame.{fstr}.diffuse_reflectance.jpg"
            s_p = cache_dir / sc / f"images/scene_{cam}_final_preview/frame.{fstr}.diffuse_illumination.jpg"
            if r_p.exists():
                link_or_copy(r_p, out / "gt_reflectance" / sp / f"{stem}.jpg")
            if s_p.exists():
                link_or_copy(s_p, out / "gt_illumination" / sp / f"{stem}.jpg")

        kept[sp] += 1
        obj_hist[len(lines)] += 1
        for nyu_id, *_ in boxes:
            nyu_id = int(nyu_id)
            if nyu_id in cid:
                box_cnt[sp][NYU40_NAMES[nyu_id]] += 1

    data = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {i: c for i, c in enumerate(classes)},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    stats = {
        "scenes_per_split": list(args.scenes_per_split),
        "frame_stride": args.frame_stride,
        "min_objs": args.min_objs,
        "max_objs": args.max_objs,
        "classes": classes,
        "nyu40_ids": top_ids,
        "total_scanned_frames": total_scanned,
        "images_final": dict(kept),
        "objects_per_image_hist": dict(sorted(obj_hist.items())),
        "boxes_per_class": {s: dict(box_cnt[s]) for s in box_cnt},
    }
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Done! Final images per split:", dict(kept), flush=True)
    print("Objects-per-image distribution:", dict(sorted(obj_hist.items())), flush=True)
    print("Wrote:", out / "data.yaml", flush=True)


if __name__ == "__main__":
    main()
