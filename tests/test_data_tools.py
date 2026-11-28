"""Checks for partial-zip reading and dataset selection (no network needed)."""

import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from download_data import read_member, select_roadwork  # noqa: E402


class FakeRemote:
    def __init__(self, blob: bytes):
        self.blob, self.size = blob, len(blob)

    def read_range(self, start, end):
        return self.blob[start:end]


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_single_member_read(compression):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        archive.writestr("images/a.jpg", b"abc" * 1000)
        archive.writestr("images/b.jpg", b"xyz" * 500)
    remote = FakeRemote(buffer.getvalue())
    with zipfile.ZipFile(buffer) as archive:
        for info in archive.infolist():
            assert read_member(remote, info) == archive.read(info.filename)


def test_selection_maps_classes_and_balances_barriers():
    annotation = {
        "categories": [{"id": 1, "name": "Cone"}, {"id": 2, "name": "Barricade"},
                       {"id": 3, "name": "Drum"}],
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in range(30)],
        "annotations": [
            {"image_id": i, "category_id": 1 if i < 20 else (2 if i < 25 else 3), "bbox": [1, 2, 10, 20]}
            for i in range(30)
        ],
    }
    chosen = select_roadwork(annotation, quota=10, negatives=2, seed=0)
    labels = [b["label"] for image in chosen for b in image["boxes"]]
    assert set(labels) == {"cone", "barrier"}  # drums are not mapped
    assert labels.count("barrier") == 5  # barricades count as barriers
    assert sum(not image["boxes"] for image in chosen) == 2
    assert chosen[0]["boxes"][0]["box"] == [1, 2, 11, 22]
