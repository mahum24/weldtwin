import pandas as pd

from weldtwin import dataset


def test_source_key_strips_augmentation_and_format():
    assert dataset.source_key("c23_jpg.rf.05ff78024b481ae4fada24ef439ebd97.jpg") == "c23"
    assert dataset.source_key("Hot-crack_jpeg.rf.deadbeef0123.txt") == "Hot-crack"
    assert dataset.source_key("plain.jpg") == "plain"


def test_source_key_groups_augmented_copies():
    names = [
        "shot_jpg.rf.aaaaaaaaaaaa.jpg",
        "shot_jpg.rf.bbbbbbbbbbbb.jpg",
        "shot_jpg.rf.cccccccccccc.jpg",
    ]
    assert len({dataset.source_key(n) for n in names}) == 1


def test_to_pixels_rounds_and_clamps():
    assert dataset.to_pixels(0.5, 0.5, 1.0, 1.0, 640, 640) == (0, 0, 640, 640)
    assert dataset.to_pixels(0.0, 0.0, 0.2, 0.2, 100, 100) == (0, 0, 10, 10)
    assert dataset.to_pixels(1.0, 1.0, 0.2, 0.2, 100, 100) == (90, 90, 100, 100)


def test_split_assignment_moves_crossing_sources_into_train():
    frame = pd.DataFrame(
        {
            "source": ["a", "a", "b", "c"],
            "published_split": ["train", "test", "test", "valid"],
        }
    )
    out = dataset.split_assignment(frame)
    assert out.loc[out["source"] == "a", "split"].tolist() == ["train", "train"]
    assert out.loc[out["source"] == "b", "split"].tolist() == ["test"]
    assert out.loc[out["source"] == "c", "split"].tolist() == ["valid"]


def test_leak_report_counts_only_crossing_sources():
    frame = pd.DataFrame(
        {
            "source": ["a", "a", "b", "b"],
            "published_split": ["train", "test", "train", "train"],
            "file": ["a1", "a2", "b1", "b2"],
        }
    )
    out = dataset.leak_report(frame)
    assert out["sources"] == 2
    assert out["sources_crossing_split"] == 1
    assert out["files_involved"] == ["a1", "a2"]
