"""Tests of the learned M3 detector around the network: export modes, targets, decoding, hybrid tracking.

None of them needs PyTorch or trained weights. The network is a function that draws the maps a
perfect (or a deliberately poor) one would give.
"""

import ast
import json
import math
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pytest
from test_tracking_and_ledge import LOOKS, Camera, body_scene, draw_body, track

from smash_vl.dataset.builder import VodEntry
from smash_vl.geometry import ScreenGeometry
from smash_vl.m3 import pseudo_label, train_detector
from smash_vl.m3.pseudo_label import (
    ConsensusRules,
    VodSource,
    assign_splits,
    check_splits,
    export_training_set,
    judge,
)
from smash_vl.m3.train_detector import Target, TrainConfig, augment, encode_targets, load_split, score_detections
from smash_vl.readers import learned_tracking
from smash_vl.readers.learned_tracking import (
    Detection,
    HybridFighterTracker,
    HybridTrackingReader,
    LearnedDetector,
    ModelMeta,
    body_markers,
    decode_maps,
    stage_from_ledges,
)
from smash_vl.readers.tracking import MarkerDetection, StageGeometry, detect_tags
from smash_vl.schema import Observation

FPS = 30.0
MEAN, STD = train_detector.MEAN, train_detector.STD


def meta(*classes, stride=8):
    return ModelMeta((640, 384), stride, classes or ("fighter",), MEAN, STD)


def maps_of(encoded):
    """What a perfect network would answer."""
    return np.concatenate([encoded["heat"], encoded["boxes"]])[None]


def body_target(x, y, width=100.0, **options):
    return Target(0, (x - width / 2, y, x + width / 2, y + 1.15 * width), (x, y), **options)


# --------------------------------------------------------------------- export: one picture


def rows(*, stage=True, width=800.0, p1=(500, 330), p2=(760, 330)):
    value = {
        "left_ledge": [240, 431], "right_ledge": [240 + width, 431], "deck_y": 431, "stage_width_px": width,
        "visible": {"left": True, "right": True},
    }  # fmt: skip
    deck = Observation(
        0, 0.0, None, "global", "stage_ledges", value if stage else None, 0.95 if stage else None,
        "ok" if stage else "unknown", "", "m", meta={"duplicate_frame": False, "extrapolated_s": 0.0},
    )  # fmt: skip
    fighters = {
        side: Observation(
            0, 0.0, None, side, "fighter_pos", {"x": x, "y": y, "offscreen": False}, 0.9, "ok", "", "m",
            meta={"kind": "tag", "label": 1.0},
        )
        for side, (x, y) in (("left", p1), ("right", p2))
    }  # fmt: skip
    return deck, fighters


def test_fighters_mode_needs_no_stage_but_clear_tags():
    deck, fighters = rows(stage=False)
    assert judge(deck, fighters) == (None, "stage unknown")
    labels, why = judge(deck, fighters, mode="fighters", width=1000.0)
    assert why == "ok" and [x.name for x in labels] == ["p1_fighter", "p2_fighter"]
    assert labels[0].point == (500, 330) and labels[0].box[2] - labels[0].box[0] == 125
    # A known stage beats the guess, and without either a common width is used.
    assert judge(*rows(), mode="fighters", width=1000.0)[0][0].box == (450, 330, 550, 445)
    assert judge(deck, fighters, mode="fighters")[0][0].box[2] == 500 + 0.5 * 0.125 * pseudo_label.GUESSED_WIDTH
    for spoil in (
        lambda f: setattr(f["left"], "value", None),
        lambda f: f["left"].meta.update(label=0.4),
        lambda f: setattr(f["right"], "confidence", 0.6),
        lambda f: f["right"].meta.update(source="learned_body"),
        lambda f: f["right"].value.update(offscreen=True),
        lambda f: f["left"].value.update(x=370, y=620),  # behind the HUD
    ):
        deck, fighters = rows(stage=False)
        spoil(fighters)
        assert judge(deck, fighters, mode="fighters")[0] is None
    with pytest.raises(ValueError, match="mode"):
        judge(deck, fighters, mode="ledges")


def test_stage_mode_needs_no_fighters():
    deck, fighters = rows()
    for row in fighters.values():
        row.value, row.status = None, "unknown"
    assert judge(deck, fighters) == (None, "fighter not seen")
    labels, _ = judge(deck, fighters, mode="stage")
    assert [x.name for x in labels] == ["left_ledge", "right_ledge"]
    lines = pseudo_label.yolo_lines(labels, pseudo_label.STAGE_CLASSES)
    assert [line.split()[0] for line in lines] == ["0", "1"]
    assert judge(rows(stage=False)[0], fighters, mode="stage")[0] is None


def test_a_tag_must_prove_itself_without_a_stage():
    def run(places, motion=None, size=14.0, segment=lambda n: 1):
        proof, out = pseudo_label._TagProof(), []
        for n, x in enumerate(places):
            row = rows(p1=(x, 330))[1]["left"]
            row.t = n / FPS
            row.meta |= {"size": size, "segment": segment(n)}
            out.append(proof.push(row, motion, 900.0, ConsensusRules()))
        return out

    walk = [500 + 3.0 * n for n in range(60)]
    assert run(walk) == [False] * 3 + [True] * 57
    assert not any(run([500.0] * 60))
    assert not any(run(walk, size=11.0))  # crystals, not a triangle
    pan = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0]])  # the camera moves, and the "tag" with the scenery
    assert not any(run(walk, pan))
    assert run(walk, segment=lambda n: n // 30)[30:33] == [False] * 3  # a new segment starts from nothing
    # Somebody who walked and then stands still is trusted for `still_s` only.
    stop = run([500 + 3.0 * min(n, 20) for n in range(80)])
    assert all(stop[3:60]) and not any(stop[66:])


def test_splits_with_test_and_groups():
    ids = [f"set_{k:02d}" for k in range(20)]
    first = assign_splits(ids, test_fraction=0.1)
    assert sorted(first.values()).count("test") == 2 and sorted(first.values()).count("val") == 4
    # The same videos are in `val` as without a test split.
    assert {v for v, s in assign_splits(ids).items() if s == "val"} == {v for v, s in first.items() if s == "val"}
    groups = {v: f"event_{k // 4}" for k, v in enumerate(ids)}
    grouped = assign_splits(ids, test_fraction=0.2, groups=groups)
    assert all(len({grouped[v] for v in ids if groups[v] == g}) == 1 for g in groups.values())
    assert set(grouped.values()) == {"train", "val", "test"}
    # A newcomer joins its group, whatever its own hash says.
    assert assign_splits(["new"], fixed=grouped, groups=groups | {"new": "event_2"})["new"] == grouped["set_08"]
    with pytest.raises(ValueError, match="event_0"):
        assign_splits([], fixed={"set_00": "train", "set_01": "val"}, groups=groups)
    assert set(assign_splits(["a", "b", "c"], test_fraction=0.1).values()) == {"train", "val", "test"}
    with pytest.raises(ValueError, match="test_fraction"):
        assign_splits(ids, test_fraction=0.9)


def test_manifest_gives_group_and_test_split(tmp_path):
    entry = {"vod_id": "a", "path_or_url": "v.mp4", "crop": "0,0,1280,720", "split": "test", "group": "major_1"}
    path = tmp_path / "vods.json"
    path.write_text(json.dumps([entry]))
    source = pseudo_label.sources_from_manifest(path, mode="fighters")[0]
    assert (source.split, source.group) == ("test", "major_1")
    with pytest.raises(ValueError, match="reserved"):
        pseudo_label.sources_from_manifest(path)
    path.write_text(json.dumps([entry | {"split": "gold"}]))
    with pytest.raises(ValueError, match="reserved"):
        pseudo_label.sources_from_manifest(path, mode="fighters")
    with pytest.raises(ValueError, match="group"):
        VodEntry("a", "v.mp4", group="some / path")


# --------------------------------------------------------------------- export: whole sets


def write_video(path, k, *, deck):
    """Fighters with bodies and tags. Without `deck` only noise is behind them, and no stage is found."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720))
    out.set(cv2.VIDEOWRITER_PROP_QUALITY, 98)
    camera = Camera(1.0)
    for n in range(24):
        tips = (450 + 5 * n + 9 * k, 322.0), (830 - 5 * n, 312.0)
        img = body_scene(n, camera, *tips, True)
        if not deck:
            img[400:540] = cv2.GaussianBlur(img[150:290], (0, 0), 3)
        out.write(img)
    out.release()


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sets")
    paths = {f"set_{k}": folder / f"set_{k}.avi" for k in range(4)}
    for k, path in enumerate(paths.values()):
        write_video(path, k, deck=k != 1)
    return paths


def sources(sets, **groups):
    return [VodSource(name, path, ScreenGeometry.full(), group=groups.get(name)) for name, path in sets.items()]


QUICK = ConsensusRules(min_gap_s=0.2)


@pytest.fixture(scope="module")
def fighters_export(sets, tmp_path_factory):
    out = tmp_path_factory.mktemp("export") / "fighters"
    state = export_training_set(sources(sets, set_0="cup", set_1="cup"), out, rules=QUICK, mode="fighters")
    return out, state


def coco_of(root, folder):
    return json.loads((root / "coco" / f"instances_{folder}.json").read_text())


def check_coco(root, folder, classes):
    coco = coco_of(root, folder)
    assert [(c["id"], c["name"]) for c in coco["categories"]] == list(enumerate(classes, 1))
    ids = [i["id"] for i in coco["images"]]
    assert len(set(ids)) == len(ids) and len({a["id"] for a in coco["annotations"]}) == len(coco["annotations"])
    for image in coco["images"]:
        picture = cv2.imread(str(root / "images" / folder / image["file_name"]))
        assert picture.shape == (image["height"], image["width"], 3)
    for note in coco["annotations"]:
        x, y, w, h = note["bbox"]
        assert note["image_id"] in ids and 1 <= note["category_id"] <= len(classes) and note["iscrowd"] == 0
        assert x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= 1280.01 and y + h <= 720.01
        assert note["area"] == pytest.approx(w * h, rel=0.01) and len(note["keypoints"]) == 3
    return coco


def test_fighters_export(fighters_export, sets):
    out, state = fighters_export
    vods = state["vods"]
    assert state["settings"]["classes"] == ["fighter"] and state["settings"]["mode"] == "fighters"
    assert all(info["kept"] >= 2 for info in vods.values()), vods
    # The set without a stage gives pictures too, and says that its box sizes are guessed.
    assert len(vods["set_1"]["guessed_size"]) == vods["set_1"]["kept"] + vods["set_1"]["zoom_copies"]
    assert vods["set_2"]["guessed_size"] == [] and vods["set_3"]["guessed_size"] == []

    found = check_splits(out)
    assert set.union(*found.values()) == set(sets) and all(found.values())
    assert sum(len(v) for v in found.values()) == len(sets)
    assert vods["set_0"]["split"] == vods["set_1"]["split"]  # one broadcast

    seen, groups = {}, {}
    for folder in pseudo_label.FOLDERS_WITH_TEST:
        coco = check_coco(out, folder, ["fighter"])
        for image in coco["images"]:
            assert vods[image["vod_id"]]["split"] == folder.removesuffix("_zoom")
            assert ("__z" in image["file_name"]) == folder.endswith("_zoom") or folder == "train"
            groups.setdefault(image["group"], set()).add(folder.removesuffix("_zoom"))
            seen[image["vod_id"]] = seen.get(image["vod_id"], 0) + 1
        by_id = {i["id"]: i["vod_id"] for i in coco["images"]}
        for note in coco["annotations"]:
            assert note["attributes"]["size_known"] == (by_id[note["image_id"]] != "set_1")
        if not folder.endswith("_zoom") and folder != "train":
            assert len(coco["annotations"]) == 2 * len(coco["images"])
    assert set(seen) == set(sets) and all(len(s) == 1 for s in groups.values()) and "cup" in groups
    assert not (out / "coco" / "train.json").exists()
    yaml = (out / "dataset.yaml").read_text()
    assert "test: images/test " in yaml and "  0: fighter\n" in yaml and "ledge:" not in yaml


def test_close_zoom_copies_have_no_tag(fighters_export):
    out, _ = fighters_export
    copies = sorted(out.glob("images/*/*__z*.jpg"))
    assert len(copies) >= 4
    for path in copies:
        assert not [d for d in detect_tags(cv2.imread(str(path))) if d.label >= 0.35], path.name
    originals = [p for p in out.glob("images/*/*.jpg") if "__z" not in p.name]
    assert all(len([d for d in detect_tags(cv2.imread(str(p))) if d.label >= 0.35]) == 2 for p in originals)


def test_a_torn_group_is_found(fighters_export, tmp_path):
    out, state = fighters_export
    vods = {v: {"split": i["split"], "group": "one"} for v, i in state["vods"].items()}
    copy = tmp_path / "copy"
    for path in [*out.glob("images/*/*.jpg"), *out.glob("labels/*/*.txt")]:
        to = copy / path.relative_to(out)
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(b"")
    (copy / "export.json").write_text(json.dumps({"vods": vods}))
    with pytest.raises(ValueError, match="groups in both"):
        check_splits(copy)


def test_stage_export(sets, tmp_path, monkeypatch):
    out = tmp_path / "stage"
    chosen = [s for s in sources(sets) if s.vod_id != "set_1"]
    # The clips last 0.8 s, which is too short to trust a lock.
    state = export_training_set(chosen[:1], tmp_path / "new", rules=QUICK, mode="stage")
    assert state["vods"]["set_0"]["kept"] == 0 and state["vods"]["set_0"]["reasons"]["stage lock too new"] > 10
    monkeypatch.setattr(pseudo_label, "LOCK_S", 0.1)
    state = export_training_set(chosen, out, rules=QUICK, mode="stage")
    assert all(info["kept"] >= 2 for info in state["vods"].values()) and all(check_splits(out).values())
    for folder in ("train", "val", "test"):
        coco = check_coco(out, folder, ["ledge_left", "ledge_right"])
        plain = {i["id"] for i in coco["images"] if "__z" not in i["file_name"]}
        for note in coco["annotations"]:
            if note["image_id"] in plain:
                want = 240 if note["category_id"] == 1 else 1040
                assert note["keypoints"][0] == pytest.approx(want, abs=8) and note["keypoints"][2] == 2
    zoomed = [cv2.imread(str(p)) for p in out.glob("images/*/*__z*.jpg")]
    assert zoomed and not [d for img in zoomed for d in detect_tags(img) if d.label >= 0.35]


def test_modes_do_not_mix(fighters_export, sets, tmp_path):
    out, _ = fighters_export
    with pytest.raises(ValueError, match="other settings"):
        export_training_set(sources(sets), out, rules=QUICK, mode="stage")
    with pytest.raises(ValueError, match="already in group"):
        export_training_set(sources(sets, set_0="other"), out, rules=QUICK, mode="fighters")
    for options in ({"mode": "both"}, {"mode": "stage", "merge_fighters": True}, {"test_fraction": 0.1}):
        with pytest.raises(ValueError):
            export_training_set(sources(sets), tmp_path / "x", **options)
    assert not (tmp_path / "x").exists()


# ----------------------------------------------------------------- targets and decoding


@pytest.mark.parametrize("stride", [4, 8])
def test_targets_and_decoding_are_inverse(stride):
    m = meta("fighter", "ledge_left", "ledge_right", stride=stride)
    want = [
        body_target(401.3, 222.7), body_target(470.0, 231.0, 130.0), body_target(3.0, 40.0),
        Target(1, (200, 391, 280, 471), (240.0, 431.0)), Target(2, (1000, 391, 1080, 471), (1040.0, 431.0)),
    ]  # fmt: skip
    found = decode_maps(maps_of(encode_targets(want, m)), m, min_score=0.9)
    assert len(found) == len(want)
    for t in want:
        d = min(found, key=lambda d: math.dist((d.x, d.y), t.point))
        assert d.name == m.classes[t.kind] and d.score == 1.0
        assert (d.x, d.y) == pytest.approx(t.point, abs=0.01) and d.box == pytest.approx(t.box, abs=0.01)


def test_unknown_size_and_hidden_points_are_not_learned():
    m = meta()
    guessed = encode_targets([body_target(400, 200, size_known=False)], m)
    c, r = int(400 / 16), int(200 / 15)
    assert guessed["use"][:, r, c].tolist() == [0, 0, 1, 1] and guessed["heat"][0, r, c] == 1
    cut = encode_targets([Target(0, (600, 0, 700, 80), None)], m)
    assert cut["heat"].max() == 0 and cut["use"].max() == 0
    assert cut["care"][0, 0:5, 38:43].max() == 0 and cut["care"].sum() == m.grid[0] * m.grid[1] - 6 * 7


def test_peaks():
    m = meta()
    maps = np.zeros((1, 5, 48, 80), np.float32)
    maps[0, 1:3] = np.log(6.0)
    maps[0, 3:] = 0.5
    maps[0, 0, 20, 30], maps[0, 0, 20, 31], maps[0, 0, 21, 30] = 0.9, 0.8, 0.7  # one peak and its slope
    maps[0, 0, 20, 34] = 0.6  # a second fighter, two thirds of a body away
    maps[0, 0, 40, 60:62] = 0.5  # a flat top is one object
    maps[0, 0, 5, 5] = 0.29
    maps[0, 0, 6, 70] = np.nan
    found = decode_maps(maps, m)
    assert [round(d.score, 2) for d in found] == [0.9, 0.6, 0.5]
    assert (found[0].x, found[0].y) == pytest.approx((30.5 * 16, 20.5 * 15)) and found[0].w == pytest.approx(96)
    assert len(decode_maps(maps, m, apart=0.8)) == 2 and len(decode_maps(maps, m, top_k=1)) == 1
    assert len(decode_maps(maps, m, min_score=0.2)) == 4
    with pytest.raises(ValueError, match="does not fit"):
        decode_maps(maps[:, :, :40], m)


def test_augmented_labels_stay_on_their_objects():
    m = meta("ledge_left", "ledge_right")
    picture = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(picture, (300, 400), 9, (255, 255, 255), -1)
    cv2.circle(picture, (980, 400), 9, (0, 0, 255), -1)
    targets = [Target(k, (x - 40, 360, x + 40, 440), (float(x), 400.0)) for k, x in enumerate((300, 980))]
    kinds = set()
    for seed in range(20):
        out, moved = augment(picture, targets, m.classes, np.random.default_rng(seed))
        kinds.add(moved[0].kind)
        by_kind = {t.kind: t for t in moved}
        assert by_kind[0].point[0] < by_kind[1].point[0]  # left stays left, also in the mirror
        for t, bright in zip(moved, (lambda p: p.min(), lambda p: int(p[2]) - int(p[0]))):
            assert t.box[0] < t.point[0] < t.box[2]
            x, y = (int(v) for v in t.point)
            if 5 < x < 1275 and 5 < y < 715:
                assert bright(out[y, x]) > 90
    assert kinds == {0, 1}


def test_color_aug_deterministic_refuses_color_keyed_and_preserves_targets():
    m = meta("fighter", "ledge_left", "ledge_right")
    pic = np.zeros((720, 1280, 3), np.uint8)
    pic[:, :, 1] = 180  # green stage background
    pic[:, :, 2] = 60
    targets = [
        Target(0, (560, 260, 640, 380), (600.0, 260.0)),
        Target(1, (200, 400, 280, 480), (240.0, 440.0)),
        Target(2, (1000, 400, 1080, 480), (1040.0, 440.0)),
    ]
    # Deterministic given same RNG seed, and preserves exact target positions relative to color_aug=False.
    out_plain, moved_plain = augment(pic, targets, m.classes, np.random.default_rng(11), color_aug=False)
    out_aug1, moved_aug1 = augment(pic, targets, m.classes, np.random.default_rng(11), color_aug=True)
    out_aug2, moved_aug2 = augment(pic, targets, m.classes, np.random.default_rng(11), color_aug=True)
    assert np.array_equal(out_aug1, out_aug2)
    assert moved_aug1 == moved_aug2 == moved_plain
    # Across several seeds, color_aug must actually alter image colors compared to color_aug=False.
    changed = any(
        not np.array_equal(
            augment(pic, targets, m.classes, np.random.default_rng(s), color_aug=False)[0],
            augment(pic, targets, m.classes, np.random.default_rng(s), color_aug=True)[0],
        )
        for s in range(10)
    )
    assert changed
    # Must refuse color-keyed fighter classes.
    with pytest.raises(ValueError, match="color-keyed"):
        augment(pic, targets[:1], ("fighter_red", "fighter_blue"), np.random.default_rng(0), color_aug=True)


def test_scores():
    truth = [[body_target(400, 200), body_target(800, 200)], [body_target(500, 300, size_known=False)]]

    def at(x, y, score, w=100.0):
        return Detection("fighter", score, x, y, w, 1.15 * w)

    perfect = [[at(400, 200, 0.9), at(800, 200, 0.8)], [at(500, 300, 0.7, w=30.0)]]
    got = score_detections(perfect, truth, ["fighter"])
    assert got["ap_point"] == got["ap50"] == got["pck_15"] == 1.0  # the guessed size is not held against it
    worse = [[at(420, 200, 0.9), at(400, 600, 0.95)], []]
    got = score_detections(worse, truth, ["fighter"])
    assert got["pck_15"] == 0.0 and got["pck_30"] == pytest.approx(1 / 3)
    assert got["ap_point"] == pytest.approx(0.5 / 3) and got["classes"]["fighter"]["objects"] == 3
    # A second answer for the same object is wrong; one for a cut-off object is not judged.
    assert score_detections([[at(400, 200, 0.9), at(405, 200, 0.95)]], [truth[0][:1]], ["fighter"])["ap_point"] == 1.0
    assert score_detections([[at(400, 200, 0.5), at(405, 200, 0.9), at(800, 200, 0.4)]], truth[:1], ["fighter"])[
        "ap_point"
    ] == pytest.approx((1 + 2 / 3) / 2)
    cut = [Target(0, (600, 0, 700, 80), None), body_target(200, 300)]
    assert score_detections([[at(650, 5, 0.9), at(200, 300, 0.8)]], [cut], ["fighter"])["ap_point"] == 1.0
    assert score_detections([[]], [[]], ["fighter"])["ap_point"] is None


def test_trainer_reads_the_export(fighters_export):
    out, _ = fighters_export
    folders = ("train", "val", "val_zoom", "test", "test_zoom")
    splits = {f: load_split(out, f) for f in folders}
    train_detector.check_apart(splits)
    assert splits["train"].classes == ("fighter",) and len(splits["train"].sha256) == 64
    m = meta()
    data = train_detector.PictureSet(splits["train"].samples, m, seed=1, augmented=True)
    a, again = data[0], data[0]
    assert all(np.array_equal(a[k], again[k]) for k in a) and a["image"].shape == (3, 384, 640)
    data.epoch = 1
    assert not np.array_equal(a["image"], data[0]["image"])
    leaky = splits | {"val": splits["train"]}
    with pytest.raises(ValueError, match="sets in both train and val"):
        train_detector.check_apart(leaky)


def test_trainer_imports_without_torch_or_agpl_code():
    """In a fresh interpreter in which importing any of these fails."""
    code = (
        "import sys\n"
        "for name in ('torch', 'torchvision', 'onnx', 'onnxruntime', 'ultralytics'): sys.modules[name] = None\n"
        "import smash_vl.m3.train_detector as t, smash_vl.readers.learned_tracking\n"
        "t.TrainConfig()\n"
        "try: t.main(['--help'])\n"
        "except SystemExit as stop: assert stop.code == 0\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "--export-onnx" in done.stdout, done.stderr
    assert "ultralytics" not in imported_names(train_detector)
    with pytest.raises(ValueError, match="stride"):
        TrainConfig(stride=16)


# ------------------------------------------------------------------------------ models


def imported_names(module):
    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names]
    return {part for name in names for part in name.split(".")}


def test_learned_reader_imports_no_telemetry_and_no_training_code():
    forbidden = {"eval", "truth", "card", "fight", "torch", "torchvision", "ultralytics", "m3"}
    assert not imported_names(learned_tracking) & forbidden


def _varint(n):
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def _field(number, value):
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    value = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def tiny_onnx(path):
    """A real ONNX file, written by hand: one 1x1 convolution with stride 8, five maps from RGB."""

    def tensor(name, array):
        dims = b"".join(_field(1, n) for n in array.shape)
        return _field(5, dims + _field(2, 1) + _field(8, name) + _field(9, array.astype("<f4").tobytes()))

    def value(number, name, shape):
        dims = b"".join(_field(1, _field(1, n)) for n in shape)
        return _field(number, _field(1, name) + _field(2, _field(1, _field(1, 1) + _field(2, dims))))

    def ints(name, values):
        return _field(5, _field(1, name) + b"".join(_field(8, v) for v in values) + _field(20, 7))

    weight = np.zeros((5, 3, 1, 1), np.float32)
    weight[0, 0] = 1.0  # the score is the red channel
    bias = np.float32([0, math.log(6), math.log(7), 0.5, 0.5])
    node = b"".join(_field(1, n) for n in ("image", "w", "b")) + _field(2, "maps") + _field(4, "Conv")
    node += ints("kernel_shape", [1, 1]) + ints("strides", [8, 8])
    graph = _field(1, node) + _field(2, "g") + tensor("w", weight) + tensor("b", bias)
    graph += value(11, "image", (1, 3, 384, 640)) + value(12, "maps", (1, 5, 48, 80))
    path.write_bytes(_field(1, 7) + _field(7, graph) + _field(8, _field(2, 13)))


def meta_json(**changes):
    scale = {"channels": "RGB", "scale": "1/255", "mean": [0, 0, 0], "std": [1, 1, 1]}
    return {
        "format": learned_tracking.FORMAT, "input_size": [640, 384], "stride": 8, "classes": ["fighter"],
        "normalization": scale,
    } | changes  # fmt: skip


def test_onnx_file_runs_in_opencv(tmp_path):
    path = tmp_path / "model.onnx"
    tiny_onnx(path)
    (tmp_path / "model_meta.json").write_text(json.dumps(meta_json()))
    before = cv2.getNumThreads()
    detector = LearnedDetector.from_onnx(path, threads=2)
    picture = np.zeros((720, 1280, 3), np.uint8)
    picture[290:315, 470:500] = (0, 0, 255)  # red in BGR: also checks the order of the channels
    (found,) = detector.fighters(picture)
    assert found.kind == "body" and found.source == "learned_body" and found.side is None
    assert math.dist((found.x, found.y), (485, 302)) < 20 and found.size == pytest.approx(96, abs=0.1)
    assert found.quality == pytest.approx(1.0, abs=0.01) and cv2.getNumThreads() == before
    assert detector.version.startswith("learned-")

    (tmp_path / "model_meta.json").write_text(json.dumps(meta_json(onnx_sha256="0" * 64)))
    with pytest.raises(ValueError, match="another model"):
        LearnedDetector.from_onnx(path)
    (tmp_path / "model_meta.json").write_text(json.dumps(meta_json(format="yolo")))
    with pytest.raises(ValueError, match="format"):
        LearnedDetector.from_onnx(path)
    with pytest.raises(ValueError, match="unknown classes"):
        ModelMeta.from_dict(meta_json(classes=["person"]))


def test_stage_from_two_ledges_only():
    left, right = (Detection(f"ledge_{s}", 0.9, x, 430.0, 80.0, 80.0) for s, x in (("left", 240.0), ("right", 1040.0)))
    stage = stage_from_ledges([left, right, Detection("ledge_left", 0.4, 700.0, 300.0, 80.0, 80.0)])
    assert stage.status == "ok" and stage.stage_width_px == 800 and stage.relative(240, 430) == (-1.0, 0.0)
    assert stage_from_ledges([left]).why == "only one ledge detected"
    crossed = [Detection("ledge_left", 0.9, 900.0, 430.0, 80.0, 80.0), right]
    assert stage_from_ledges(crossed).status == stage_from_ledges([]).status == "unknown"


# ------------------------------------------------------------------------------ hybrid


class Scene:
    """Pictures with a known answer. The "network" returns the maps for the bodies in the picture."""

    def __init__(self, looks=LOOKS):
        self.pictures, self.truth, self.answers, self.looks, self.calls = [], [], {}, looks, 0

    def add(self, camera, p1, p2, *, tags=(True, True), seen=None, extra=()):
        n = len(self.pictures)
        img = camera.view()
        for side, tip in (("right", p2), ("left", p1)):
            if tip is not None:
                draw_body(img, camera, tip, self.looks[side], n)
        shown = [tip if tag else None for tip, tag in zip((p1, p2), tags)]
        named = body_scene(n, camera, *shown, True) if any(tags) else img
        for tip in shown:  # copy the tags alone, so that bodies are drawn once
            if tip is not None:
                x, y = (int(round(v)) for v in camera(*tip))
                box = np.s_[max(0, y - 44) : max(0, y + 1), max(0, x - 42) : x + 42]
                img[box] = named[box]
        self.pictures.append(img)
        self.truth.append([None if p is None else camera(*p) for p in (p1, p2)])
        bodies = [p for p in self.truth[-1] if p is not None] if seen is None else list(seen)
        targets = [body_target(*p, 100.0 * camera.zoom) for p in [*bodies, *extra]]
        self.answers[self.key(img)] = maps_of(encode_targets(targets, meta()))

    @staticmethod
    def key(img):
        return hash(learned_tracking.preprocess(img, meta()).tobytes())

    def network(self, blob):
        self.calls += 1
        return self.answers[hash(blob.tobytes())]

    def read(self, pictures=None, **options):
        reader = HybridTrackingReader(
            ScreenGeometry.full(), fighters=LearnedDetector(self.network, meta()), **options
        )
        frames = ((n, n / FPS, p) for n, p in enumerate(self.pictures if pictures is None else pictures))
        got = list(reader.observe(frames, source_id="clip"))
        return {"stage": got[0::3], "left": got[1::3], "right": got[2::3]}

    def error(self, out, side, n, of=None):
        value, k = out[side][n].value, ("left", "right").index(of or side)
        return math.dist((value["x"], value["y"]), self.truth[n][k])

    def check_names(self, out, frames, tol=12.0):
        """No answer is nearer to the other fighter, and each lies on its own."""
        for n in frames:
            for side in ("left", "right"):
                if out[side][n].value is not None:
                    assert self.error(out, side, n) <= tol, (side, n, out[side][n].meta)


def is_learned(row):
    return row.value is not None and row.meta.get("source") == "learned_body"


@pytest.fixture(scope="module")
def close_zoom_scene():
    scene, hidden = Scene(), range(30, 80)
    for n in range(95):
        zoom = float(np.interp(n, [0, 20, 32, 76, 88], [1.0, 1.0, 1.45, 1.45, 1.0]))
        tips = (520 + 90 * np.sin(n / 7), 322.0), (790 + 80 * np.cos(n / 6), 300 + 20 * np.sin(n / 5))
        scene.add(Camera(zoom), *tips, tags=(n not in hidden,) * 2)
    return scene, hidden, scene.read()


def test_close_zoom_is_handed_to_the_detector_and_back(close_zoom_scene):
    scene, hidden, out = close_zoom_scene
    for side in ("left", "right"):
        got = out[side]
        assert all(is_learned(got[n]) for n in hidden), [n for n in hidden if not is_learned(got[n])]
        for n in hidden:
            row = got[n]
            assert row.status == "weak" and "tag not in view" in row.why and row.meta["unseen_tag_s"] > 0
            assert row.model_version == got[0].model_version and "+learned" in row.model_version
        # The tag takes over in the very picture in which it is back, on the same segment.
        back = got[hidden.stop]
        assert back.status == "ok" and back.meta["kind"] == "tag" and scene.error(out, side, hidden.stop) < 3
        assert {r.meta["segment"] for r in got if r.value} == {1}
    scene.check_names(out, range(5, 95), tol=3.0)
    # The network ran only where a tag was missing, or not confirmed yet.
    assert scene.calls <= len(hidden) + 5
    # Without the detector, tags alone leave the hole open.
    plain = track(scene.pictures, fighter_tracker=learned_tracking.FighterTracker(follow_bodies=False))
    assert all(plain[side][n].value is None for side in ("left", "right") for n in hidden)
    assert all(plain[s][n].value == out[s][n].value for s in ("left", "right") for n in range(hidden.start))


def test_hybrid_is_causal(close_zoom_scene):
    scene, _, out = close_zoom_scene
    for cut in (31, 55):
        first = scene.read(scene.pictures[:cut])
        for name in ("stage", "left", "right"):
            assert [r.to_dict() for r in first[name]] == [r.to_dict() for r in out[name][:cut]]


def test_repeated_pictures_are_no_evidence(close_zoom_scene):
    scene, _, _ = close_zoom_scene
    pictures = scene.pictures[:50]
    calls = scene.calls
    single = scene.read(pictures)
    calls, before = scene.calls - calls, scene.calls
    frames = [(2 * n + k, n / FPS + 0.01 * k, p) for n, p in enumerate(pictures) for k in (0, 1)]
    reader = HybridTrackingReader(ScreenGeometry.full(), fighters=LearnedDetector(scene.network, meta()))
    got = list(reader.observe(frames))
    assert scene.calls - before == calls
    for k, name in enumerate(("stage", "left", "right")):
        mine = got[k::3]
        assert [r.meta["duplicate_frame"] for r in mine[:4]] == [False, True, False, True]
        assert [r.value for r in mine[0::2]] == [r.value for r in single[name]]
        assert [r.value for r in mine[1::2]] == [r.value for r in single[name]]


def crossing(looks=LOOKS, *, merged=(), back=None, start=(-190, -150)):
    """The fighters run through each other while both tags are hidden, from frame 20 on."""
    scene = Scene(looks)
    for n in range(80):
        along = float(np.interp(n, [0, 26, 56, 80], [*start, 150, 190]))
        tips = (640 + along, 322.0), (640 - along, 312.0)
        shown = back is not None and n >= back
        seen = [Camera(1.3)(*tips[0])] if n in merged else None
        scene.add(Camera(1.3), *tips, tags=(n < 20 or shown,) * 2, seen=seen)
    return scene


@pytest.mark.parametrize("merged", [(), range(38, 45)])
def test_names_survive_a_crossing_without_tags(merged):
    scene = crossing(merged=merged)
    out = scene.read()
    scene.check_names(out, range(5, 38))
    scene.check_names(out, range(45, 80))
    for n in range(38, 45):  # in the contact itself, within half a body
        scene.check_names(out, [n], tol=65.0)
    for side in ("left", "right"):
        assert all(is_learned(out[side][n]) for n in [*range(20, 34), *range(56, 80)])


def test_a_mirror_match_is_not_guessed():
    """Same looks: after the contact nothing says who is who, until a tag does."""
    scene = crossing({"left": LOOKS["left"], "right": LOOKS["left"]}, back=70)
    out = scene.read()
    for side in ("left", "right"):
        assert all(is_learned(out[side][n]) for n in range(20, 32))
        assert all(out[side][n].value is None for n in range(48, 70))
        assert "which is which" in out[side][60].why and out[side][60].confidence is None
        assert out[side][74].status == "ok"
    scene.check_names(out, range(5, 80))


@pytest.mark.parametrize("beyond", [-150, 150])
def test_one_tag_after_a_mirror_contact_names_both(beyond):
    """They meet, look like one body, then turn back or run through. A track can only guess one of the two."""
    scene = Scene({"left": LOOKS["left"], "right": LOOKS["left"]})
    for n in range(66):
        along = float(np.interp(n, [0, 20, 32, 44, 66], [-190, -150, -10, beyond, 1.2 * beyond]))
        tips = (640 + along, 322.0), (640 - along, 312.0)
        seen = [Camera(1.3)(640, 317)] if abs(along) < 35 else None
        scene.add(Camera(1.3), *tips, tags=(n < 18, n < 18 or n >= 50), seen=seen)
    out = scene.read()
    assert out["right"][53].status == "ok"
    assert all(is_learned(out["left"][n]) for n in range(53, 66))
    scene.check_names(out, range(5, 66))


def test_one_hidden_tag_does_not_take_the_other_body():
    scene = Scene()
    for n in range(60):  # P1 vanishes, as at a KO, while P2 keeps its tag
        p1 = (520 + 2.0 * n, 322.0) if n < 30 else None
        scene.add(Camera(1.0), p1, (760 - 2.0 * n, 312.0), tags=(n < 20, True))
    out = scene.read()
    assert all(is_learned(out["left"][n]) for n in range(20, 30))
    assert all(r.value is None for r in out["left"][30:])
    assert all(r.status == "ok" for r in out["right"][5:])


def test_a_lost_body_is_found_again():
    def scene_with(looks):
        scene = Scene(looks)
        for n in range(80):  # the network misses P1 for a second
            tips = (480 + 60 * np.sin(n / 9), 322.0), (820.0 + 40 * np.sin(n / 7), 312.0)
            seen = [Camera(1.2)(*tips[1])] if 30 <= n < 60 else None
            scene.add(Camera(1.2), *tips, tags=(n < 20,) * 2, seen=seen)
        return scene, scene.read()

    scene, out = scene_with(LOOKS)
    assert all(out["left"][n].value is None for n in range(30, 60))  # never filled in
    assert all(is_learned(out["left"][n]) for n in range(60, 80))
    assert all(is_learned(out["right"][n]) for n in range(20, 80))
    scene.check_names(out, range(5, 80), tol=3.0)
    scene, out = scene_with({"left": LOOKS["left"], "right": LOOKS["left"]})
    assert all(out["left"][n].value is None for n in range(30, 60))
    assert all(is_learned(out["left"][n]) for n in range(62, 80))  # the other one is known to be elsewhere
    scene.check_names(out, range(5, 80), tol=3.0)


def test_nobody_is_named_before_the_first_tag():
    scene = Scene()
    for n in range(15):
        scene.add(Camera(1.0), (500.0 + n, 322.0), (800.0 - n, 312.0), tags=(False, False))
    out = scene.read()
    assert not [r for side in ("left", "right") for r in out[side] if r.value is not None]
    assert scene.calls == 0


def test_names_last_only_so_long_without_a_tag():
    scene = Scene()
    for n in range(60):
        scene.add(Camera(1.2), (500 + 2.0 * n, 322.0), (800 - 1.0 * n, 312.0), tags=(n < 15,) * 2)
    out = scene.read(max_hidden_s=1.0)
    for side in ("left", "right"):
        assert all(is_learned(out[side][n]) for n in range(15, 44))
        assert all(out[side][n].value is None for n in range(46, 60))


def test_hybrid_tracker_options():
    with pytest.raises(ValueError, match="follow_bodies"):
        HybridFighterTracker(lambda p: [], learned_tracking.FighterTracker())
    stage_only = LearnedDetector(lambda b: b, meta("ledge_left", "ledge_right"))
    with pytest.raises(ValueError, match="no fighter class"):
        HybridTrackingReader(ScreenGeometry.full(), fighters=stage_only)
    with pytest.raises(ValueError, match="both ledge classes"):
        HybridTrackingReader(ScreenGeometry.full(), stage=LearnedDetector(lambda b: b, meta("fighter")))
    with pytest.raises(ValueError, match="at least one"):
        HybridTrackingReader(ScreenGeometry.full())
    named = body_markers([Detection("p2_fighter", 0.8, 10.0, 20.0, 90.0, 100.0)])
    assert named == [MarkerDetection(10.0, 20.0, "right", "body", 0.8, size=90.0, source="learned_body")]


def test_detected_ledges_fill_in_for_an_unknown_deck():
    m = meta("ledge_left", "ledge_right")
    ledges = [Target(k, (x - 40, 390, x + 40, 470), (x, 430.0)) for k, x in enumerate((250.0, 1030.0))]
    answer = maps_of(encode_targets(ledges, m))
    noise = np.random.default_rng(0).integers(60, 100, (6, 45, 80, 3), dtype=np.uint8)
    frames = [(n, n / FPS, cv2.resize(p, (1280, 720), interpolation=cv2.INTER_CUBIC)) for n, p in enumerate(noise)]
    reader = HybridTrackingReader(ScreenGeometry.full(), stage=LearnedDetector(lambda b: answer, m))
    decks = list(reader.observe(frames))[0::3]
    assert all(r.status == "ok" and r.why == "both ledges detected" for r in decks)
    assert decks[0].value["left_ledge"] == pytest.approx([250, 430], abs=0.1)
    assert decks[0].model_version == "stage-ledges-v2+learned"
    # The deck that M3 v2 finds itself is preferred while the detector, asked each time, sees nothing else.
    calls = []
    clear = [Camera(1.0).view()] * 1 + [Camera(1.0, dx=n).view() for n in range(1, 12)]
    detector = LearnedDetector(lambda b: calls.append(1) or np.zeros((1, 6, 48, 80), np.float32), m)
    reader = HybridTrackingReader(ScreenGeometry.full(), stage=detector)
    decks = list(reader.observe((n, n / FPS, p) for n, p in enumerate(clear)))[0::3]
    assert decks[-1].status == "ok" and decks[-1].why == "ok" and len(calls) == len(clear)
    assert "no ledge detected" in decks[0].why
    assert StageGeometry.unknown().status == "unknown"


def test_command_line(tmp_path, sets):
    tiny_onnx(tmp_path / "fighters.onnx")
    (tmp_path / "fighters_meta.json").write_text(json.dumps(meta_json()))
    out = tmp_path / "rows.jsonl"
    args = [str(sets["set_0"]), "--fighters", str(tmp_path / "fighters.onnx"), "--out", str(out), "--source-id", "s"]
    assert learned_tracking.main(args) == 0
    got = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(got) == 3 * 24 and {r["source_id"] for r in got} == {"s"}
    assert got[-1]["value"] is not None and got[-1]["field"] == "fighter_pos"
    with pytest.raises(SystemExit):
        learned_tracking.main([str(sets["set_0"]), "--out", str(out)])


@pytest.mark.parametrize("beyond", [-150, 150])
def test_colours_put_the_names_right_after_a_contact(beyond):
    """As with the mirror match, but the looks differ, and no tag ever comes back."""
    scene = Scene()
    for n in range(66):
        along = float(np.interp(n, [0, 20, 32, 44, 66], [-190, -150, -10, beyond, 1.2 * beyond]))
        tips = (640 + along, 322.0), (640 - along, 312.0)
        seen = [Camera(1.3)(640, 317)] if abs(along) < 35 else None
        scene.add(Camera(1.3), *tips, tags=(n < 18,) * 2, seen=seen)
    out = scene.read()
    assert all(is_learned(out[side][n]) for side in ("left", "right") for n in range(46, 66))
    scene.check_names(out, [*range(5, 30), *range(36, 66)])
