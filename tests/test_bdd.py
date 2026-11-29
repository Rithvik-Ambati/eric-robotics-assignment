"""BDD100K split, training selection, scoring and review edits (no data needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bdd_data  # noqa: E402
import eval_bdd  # noqa: E402
from review_labels import apply_change  # noqa: E402

SIGN = [100.0, 100.0, 140.0, 140.0]


def test_related_frames_stay_in_one_split():
    names = [f"{group:08x}-{clip}.jpg" for group in range(400) for clip in ("a", "b")]
    splits = [bdd_data.assign_split(n, set()) for n in names]
    assert all(splits[i] == splits[i + 1] for i in range(0, len(splits), 2))
    assert 0.2 < splits.count("test") / len(splits) < 0.4


def test_groups_used_in_earlier_training_are_never_tested():
    names = [f"{group:08x}-a.jpg" for group in range(200)]
    tested = next(n for n in names if bdd_data.assign_split(n, set()) == "test")
    assert bdd_data.assign_split(tested, {bdd_data.group_of(tested)}) == "train"


def test_overlapping_candidates_keep_the_first_box():
    merged = bdd_data.merge_candidates([
        {"box": SIGN, "sources": ["red human sign box"]},
        {"box": [101, 101, 141, 141], "sources": ["teacher"]},
        {"box": [300, 300, 340, 340], "sources": ["model"]},
    ])
    assert [m["box"] for m in merged] == [SIGN, [300, 300, 340, 340]]
    assert merged[0]["sources"] == ["red human sign box", "teacher"]


@pytest.mark.parametrize("ours, coco, expected", [
    ([("cone", 0.8, [0, 0, 20, 40])], [], "positive"),
    ([("cone", 0.8, [0, 0, 20, 40]), ("barrier", 0.3, [50, 0, 90, 40])], [], "skip"),
    ([], [("stop sign", 0.9, SIGN)], "positive"),
    ([], [("stop sign", 0.3, SIGN)], "skip"),
    ([], [("stop sign", 0.9, [500, 500, 540, 540])], "skip"),  # no human sign there
    ([("stop_sign", 0.6, SIGN)], [], "hard_negative"),
    ([], [], "sign_negative"),
    ([("cone", 0.2, [0, 0, 20, 40])], [], "skip"),
])
def test_training_frame_choice(ours, coco, expected):
    kind, boxes = bdd_data.choose_training({"signs": [SIGN]}, ours, coco)
    assert kind == expected
    assert bool(boxes) == (expected == "positive")


def test_matching_ignores_unsure_regions_and_tiny_objects():
    truth = {"a": [[0, 0, 40, 40], [200, 0, 205, 5]]}
    ignored = {"a": [[100, 0, 140, 40]]}
    detections = {"a": [
        (0.9, [0, 0, 40, 40]),      # hit
        (0.8, [101, 1, 139, 39]),   # inside an unsure region
        (0.7, [200, 0, 205, 5]),    # tiny
        (0.6, [0, 0, 40, 40]),      # duplicate of a found object
        (0.5, [300, 0, 340, 40]),   # nothing there
    ]}
    scored, total = eval_bdd.match(detections, truth, ignored, min_side=12)
    assert total == 1
    assert [(s, hit) for s, hit, _, _ in scored] == [(0.9, True), (0.6, False), (0.5, False)]


def test_average_precision_known_values():
    hit, miss = (0, True), (0, False)
    assert eval_bdd.average_precision([hit, hit], 2) == pytest.approx(1.0)
    assert eval_bdd.average_precision([miss, hit], 1) == pytest.approx(0.5)
    assert eval_bdd.average_precision([hit, miss, hit], 4) == pytest.approx(0.25 + 0.25 * 2 / 3)
    assert eval_bdd.average_precision([], 0) is None


def review():
    return {
        "proposed_by": "m.pt", "min_side_px": 12, "test_frames": ["a", "b"],
        "signs": [{"key": "a#0", "image": "a", "box": SIGN, "answer": None},
                  {"key": "b#0", "image": "b", "box": SIGN, "answer": None}],
        "frames": [{"image": "a", "origin": "model", "boxes": [], "done": False}],
    }


def test_only_yes_answers_become_labels():
    state = review()
    apply_change(state, {"kind": "sign", "key": "a#0", "answer": "yes"})
    apply_change(state, {"kind": "frame", "image": "a", "done": True,
                         "boxes": [{"label": "cone", "box": [1, 2, 20, 40]}]})
    labels = eval_bdd.freeze_labels(state)
    assert labels["stop_signs"]["boxes"] == {"a": [SIGN]}
    assert labels["stop_signs"]["unsure"] == {"b": [SIGN]}  # unanswered is not scored
    assert labels["stop_signs"]["unanswered"] == 1
    assert labels["work_zone"]["frames"]["a"]["boxes"][0]["box"] == [1.0, 2.0, 20.0, 40.0]


@pytest.mark.parametrize("change", [
    {"kind": "sign", "key": "zzz", "answer": "yes"},
    {"kind": "sign", "key": "a#0", "answer": "maybe"},
    {"kind": "frame", "image": "a", "boxes": [{"label": "car", "box": [0, 0, 1, 1]}]},
    {"kind": "frame", "image": "a", "boxes": [{"label": "cone", "box": [5, 5, 1, 1]}]},
    {"kind": "other"},
])
def test_bad_edits_are_rejected_without_changing_anything(change):
    state = review()
    with pytest.raises(ValueError):
        apply_change(state, change)
    assert state == review()
