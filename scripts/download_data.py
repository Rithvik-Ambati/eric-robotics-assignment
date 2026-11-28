"""Fetch only the images this project needs from three public datasets.

* ROADWork (CMU): cones, barriers, barricades. Single images are read out of
  the 10.6 GB ``images.zip`` with HTTP range requests, so the archive is never
  downloaded in full. By default they come from the dataset author's Hugging
  Face copy, which answered much faster than the CMU Figshare original.
* COCO 2017: images containing a stop sign.
* BDD100K: unlabelled driving frames used for pseudo-labelling.

Each source writes ``manifest_<source>.json`` in one common format that
``scripts/build_dataset.py`` consumes. Only the standard library is required.

    python scripts/download_data.py --out D:/datasets/navdet
"""

from __future__ import annotations

import argparse
import io
import json
import random
import struct
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROADWORK_IMAGES = "https://ndownloader.figshare.com/files/47217577"
ROADWORK_IMAGES_MIRROR = (
    "https://huggingface.co/datasets/anuragxel/roadwork-dataset/resolve/main/images.zip"
)
ROADWORK_ANNOTATIONS = "https://ndownloader.figshare.com/files/47217703"
COCO_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
BDD_REPO = "dgural/bdd100k"
USER_AGENT = "navdet-data-fetch/1.0"

ROADWORK_CLASSES = {"Cone": "cone", "Barrier": "barrier", "Barricade": "barrier"}
COCO_STOP_SIGN = 13


def request(url: str, headers: dict | None = None, retries: int = 5) -> bytes:
    """GET a URL with exponential back-off."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as response:
                if headers and "Range" in headers and response.status != 206:
                    raise OSError(f"server ignored the range request ({response.status})")
                return response.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_file(url: str, target: Path) -> Path:
    """Download a file once, writing through a temporary name."""
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as response, open(partial, "wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    partial.replace(target)
    return target


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file, enough for ``zipfile``."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        self.position = 0
        self._tail_start = max(0, self.size - (8 << 20))
        self._tail = self.read_range(self._tail_start, self.size)  # central directory

    def read_range(self, start: int, end: int) -> bytes:
        return request(self.url, {"Range": f"bytes={start}-{end - 1}"})

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = base + offset
        return self.position

    def read(self, count: int = -1) -> bytes:
        end = self.size if count is None or count < 0 else min(self.size, self.position + count)
        if end <= self.position:
            return b""
        if self.position >= self._tail_start:
            data = self._tail[self.position - self._tail_start : end - self._tail_start]
        else:
            data = self.read_range(self.position, end)
        self.position += len(data)
        return data


def read_member(remote: HttpFile, info: zipfile.ZipInfo) -> bytes:
    """Read one zip member with a single range request."""
    slack = 30 + len(info.filename.encode()) + 1024
    end = min(remote.size, info.header_offset + slack + info.compress_size)
    blob = remote.read_range(info.header_offset, end)
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    start = 30 + name_len + extra_len
    payload = blob[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    if zlib.crc32(payload) != info.CRC:
        raise OSError(f"CRC mismatch for {info.filename}")
    return payload


def parallel(jobs: list, worker, threads: int, label: str) -> list:
    """Run ``worker`` over ``jobs``; failed jobs are reported and skipped."""
    done, failed = [], 0
    started = time.time()
    with ThreadPoolExecutor(threads) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                done.append(future.result())
            except Exception as error:  # keep going, report at the end
                failed += 1
                if failed <= 5:
                    print(f"  {label}: failed {error}", flush=True)
            if index % 100 == 0 or index == len(jobs):
                rate = index / (time.time() - started)
                print(f"  {label}: {index}/{len(jobs)} ({rate:.1f}/s, {failed} failed)", flush=True)
    return done


def select_roadwork(annotation: dict, quota: int, negatives: int, seed: int) -> list[dict]:
    """Pick images that balance barrier images against cone-only images."""
    names = {c["id"]: c["name"] for c in annotation["categories"]}
    boxes: dict[int, list] = {}
    for item in annotation["annotations"]:
        label = ROADWORK_CLASSES.get(names[item["category_id"]])
        if label and not item.get("iscrowd"):
            x, y, w, h = item["bbox"]
            if w >= 4 and h >= 4:
                boxes.setdefault(item["image_id"], []).append(
                    {"label": label, "box": [x, y, x + w, y + h]}
                )
    rng = random.Random(seed)
    images = sorted(annotation["images"], key=lambda i: i["file_name"])
    rng.shuffle(images)
    with_barrier = [i for i in images if any(b["label"] == "barrier" for b in boxes.get(i["id"], []))]
    barrier_ids = {i["id"] for i in with_barrier}
    cone_only = [i for i in images if i["id"] in boxes and i["id"] not in barrier_ids]
    empty = [i for i in images if i["id"] not in boxes]

    chosen = with_barrier[: quota // 2]
    chosen += cone_only[: quota - len(chosen)]
    chosen += empty[:negatives]
    return [{**image, "boxes": boxes.get(image["id"], [])} for image in chosen]


def download_roadwork(out: Path, args) -> None:
    archive = fetch_file(ROADWORK_ANNOTATIONS, out / "raw" / "roadwork_annotations.zip")
    selections = []
    with zipfile.ZipFile(archive) as zf:
        for split, quota, negatives in (
            ("train", args.roadwork_train, args.roadwork_train // 20),
            ("val", args.roadwork_val, args.roadwork_val // 20),
        ):
            with zf.open(f"annotations/instances_{split}_gps_split.json") as handle:
                picked = select_roadwork(json.load(handle), quota, negatives, args.seed)
            selections += [(split, image) for image in picked]

    url = args.roadwork_url
    print(f"reading the ROADWork zip index from {urllib.parse.urlparse(url).netloc}", flush=True)
    remote = HttpFile(url)
    with zipfile.ZipFile(remote) as zf:
        members = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
    selections = [(s, i) for s, i in selections if i["file_name"] in members]
    total = sum(members[i["file_name"]].compress_size for _, i in selections)
    print(f"ROADWork: {len(selections)} images, {total / 1e9:.2f} GB", flush=True)

    folder = out / "images" / "roadwork"
    folder.mkdir(parents=True, exist_ok=True)

    def worker(job):
        split, image = job
        target = folder / image["file_name"]
        if not target.exists():
            data = read_member(remote, members[image["file_name"]])
            partial = target.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(target)
        return {
            "file": str(target.relative_to(out).as_posix()),
            "width": image["width"],
            "height": image["height"],
            "source": "roadwork",
            "split": split,
            "boxes": image["boxes"],
        }

    records = parallel(selections, worker, args.threads, "roadwork")
    write_manifest(out, "roadwork", records)


def download_coco(out: Path, args) -> None:
    archive = fetch_file(COCO_ANNOTATIONS, out / "raw" / "coco_annotations.zip")
    folder = out / "images" / "coco"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    with zipfile.ZipFile(archive) as zf:
        for split, quota in (("train", args.coco_train), ("val", args.coco_val)):
            with zf.open(f"annotations/instances_{split}2017.json") as handle:
                data = json.load(handle)
            boxes: dict[int, list] = {}
            crowd: set[int] = set()
            for item in data["annotations"]:
                if item["category_id"] == COCO_STOP_SIGN:
                    if item.get("iscrowd"):
                        crowd.add(item["image_id"])
                        continue
                    x, y, w, h = item["bbox"]
                    boxes.setdefault(item["image_id"], []).append(
                        {"label": "stop_sign", "box": [x, y, x + w, y + h]}
                    )
            images = sorted((i for i in data["images"] if i["id"] in boxes and i["id"] not in crowd),
                            key=lambda i: i["id"])
            random.Random(args.seed).shuffle(images)
            jobs += [(split, i, boxes[i["id"]]) for i in images[:quota]]

    def worker(job):
        split, image, image_boxes = job
        target = folder / image["file_name"]
        if not target.exists():
            url = f"http://images.cocodataset.org/{split}2017/{image['file_name']}"
            target.write_bytes(request(url))
        return {
            "file": str(target.relative_to(out).as_posix()),
            "width": image["width"],
            "height": image["height"],
            "source": "coco",
            "split": split,
            "boxes": image_boxes,
            "license_id": image.get("license"),
            "flickr_url": image.get("flickr_url"),
        }

    print(f"COCO: {len(jobs)} stop-sign images", flush=True)
    write_manifest(out, "coco", parallel(jobs, worker, args.threads, "coco"))


def download_bdd(out: Path, args) -> None:
    listing = json.loads(request(f"https://huggingface.co/api/datasets/{BDD_REPO}"))
    names = sorted(s["rfilename"] for s in listing["siblings"] if s["rfilename"].endswith(".jpg"))
    random.Random(args.seed).shuffle(names)
    folder = out / "images" / "bdd"
    folder.mkdir(parents=True, exist_ok=True)

    def worker(name):
        target = folder / Path(name).name
        if not target.exists():
            url = f"https://huggingface.co/datasets/{BDD_REPO}/resolve/main/{urllib.parse.quote(name)}"
            target.write_bytes(request(url))
        return {
            "file": str(target.relative_to(out).as_posix()),
            "width": 1280,
            "height": 720,
            "source": "bdd",
            "split": "unlabelled",
            "boxes": [],
        }

    selected = names[: args.bdd]
    print(f"BDD100K: {len(selected)} frames", flush=True)
    write_manifest(out, "bdd", parallel(selected, worker, args.threads, "bdd"))


def write_manifest(out: Path, name: str, records: list[dict]) -> None:
    records.sort(key=lambda r: r["file"])
    path = out / f"manifest_{name}.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    print(f"wrote {path} ({len(records)} images)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--sources", nargs="+", default=["roadwork", "coco", "bdd"],
                        choices=["roadwork", "coco", "bdd"])
    parser.add_argument("--roadwork-train", type=int, default=1400)
    parser.add_argument("--roadwork-val", type=int, default=350)
    parser.add_argument("--roadwork-url", default=ROADWORK_IMAGES_MIRROR,
                        help=f"images.zip location (CMU original: {ROADWORK_IMAGES})")
    parser.add_argument("--coco-train", type=int, default=600)
    parser.add_argument("--coco-val", type=int, default=69)
    parser.add_argument("--bdd", type=int, default=400)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    handlers = {"roadwork": download_roadwork, "coco": download_coco, "bdd": download_bdd}
    for source in args.sources:
        handlers[source](args.out, args)


if __name__ == "__main__":
    main()
