"""Copy a few redistributable validation images for the dashboard.

Images are chosen from their human annotations only (several clearly visible
objects, one frame per city), never from what the model detects on them. Only
ROADWork images (Open Data Commons Attribution) and COCO images under CC BY or
CC BY-SA are copied, each with a credit line.

    python scripts/make_samples.py --data data
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
COCO_LICENSES = {4: "CC BY 2.0", 5: "CC BY-SA 2.0"}


def score(record: dict) -> float:
    """Reward clearly visible annotated objects, with barriers counted double."""
    visible = Counter(
        b["label"] for b in record["boxes"]
        if b["box"][3] - b["box"][1] >= 0.05 * record["height"])
    return min(visible["cone"], 5) + 2 * min(visible["barrier"], 3) + 3 * min(visible["stop_sign"], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--roadwork", type=int, default=7)
    parser.add_argument("--coco", type=int, default=2)
    args = parser.parse_args()

    out = ROOT / "assets" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    horizon = ROOT / "results" / "horizon.json"
    roadwork_pitch = json.loads(horizon.read_text())["pitch_deg"] if horizon.exists() else None
    index = []
    for source, wanted in (("roadwork", args.roadwork), ("coco", args.coco)):
        records = json.loads((args.data / f"manifest_{source}.json").read_text(encoding="utf-8"))
        records = [r for r in records if r["split"] == "val"]
        if source == "coco":
            records = [r for r in records if r.get("license_id") in COCO_LICENSES]
        records.sort(key=lambda r: (-score(r), r["file"]))
        places: Counter = Counter()
        chosen = []
        # First one frame per city, then a second round if more are needed.
        for limit in (1, 2, len(records)):
            for record in records:
                place = Path(record["file"]).stem.split("_")[0] if source == "roadwork" else record["file"]
                if len(chosen) < wanted and record not in chosen and places[place] < limit:
                    places[place] += 1
                    chosen.append(record)
        for number, record in enumerate(chosen, 1):
            name = f"{source}_{number}.jpg"
            image = cv2.imread(str(args.data / record["file"]))
            scale = min(1.0, 1280 / max(image.shape[:2]))
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / name), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if source == "roadwork":
                credit = ("ROADWork dataset (Ghosh et al., Carnegie Mellon University), "
                          f"ODC-By. Original file {Path(record['file']).name}.")
            else:
                credit = (f"COCO 2017 val, {COCO_LICENSES[record['license_id']]}. "
                          f"Source: {record['flickr_url']}")
            entry = {"id": name[:-4], "file": name, "source": source,
                     "title": f"{source} sample {number}", "credit": credit}
            if source == "roadwork" and roadwork_pitch is not None:
                # Camera preset from scripts/fit_horizon.py (training images).
                entry["camera"] = {"pitch_deg": round(roadwork_pitch * 2) / 2}
            index.append(entry)
    (out / "samples.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    credits = "\n".join(f"- `{e['file']}`: {e['credit']}" for e in index)
    (out / "CREDITS.md").write_text(f"# Sample image credits\n\nImages were resized.\n\n{credits}\n",
                                    encoding="utf-8")
    print(f"wrote {len(index)} samples to {out}")


if __name__ == "__main__":
    main()
