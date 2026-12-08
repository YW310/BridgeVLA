import json
from collections import Counter

import pytest

from finetune.OHT.cli import main as data_cli
from finetune.OHT.data import real_replay
from finetune.OHT.data.real_episodes import DATASET_PATH, episode_records
from finetune.OHT.data.real_rgbd import FIXED_CAMERAS


@pytest.fixture
def real_export(tmp_path):
    root = tmp_path / "export"
    cohorts = ("manual", "manual", "manual", "augmentation", "dagger", "manual", "manual", "manual")
    parents = {1: "session-0", 2: "session-1", 3: "session-2", 4: "session-1"}
    receipts = []
    for index, cohort in enumerate(cohorts):
        source = f"session-{index}"
        metadata = root / DATASET_PATH / "provenance" / f"episode_{index:06d}" / "metadata.json"
        metadata.parent.mkdir(parents=True)
        parent = parents.get(index, "manual")
        reference = {"source": {"episode": parent}}
        metadata.write_text(json.dumps({"replay": reference, "dagger": reference}), encoding="utf-8")
        receipts.append(dict(episode=source, episode_index=index, group=cohort, rows=20,
                             cameras=[dict(camera=c) for c in FIXED_CAMERAS],
                             parquet=f"data/{index}.parquet", parquet_sha256=f"file-{index}",
                             raw_index_sha256=f"raw-{index}"))
    report = dict(status="converted", episodes=len(receipts), groups=Counter(cohorts), receipts=receipts)
    (root / "conversion_report.json").write_text(json.dumps(report), encoding="utf-8")
    (root / "SHA256SUMS").write_text("", encoding="utf-8")
    return root


@pytest.mark.parametrize(("single_holdout", "split_counts"), [
    (False, {"train": 6, "val": 1, "test": 1}),
    (True, {"train": 6, "test": 2}),
])
def test_real_episode_split_keeps_transitive_replay_lineage(real_export, single_holdout, split_counts):
    records = episode_records(real_export, seed=0, single_holdout=single_holdout)

    assert Counter(row["split"] for row in records) == split_counts
    relatives = records[:5]
    assert [row["source_parent"] for row in relatives] == [
        "session-0", "session-0", "session-1", "session-2", "session-1",
    ]
    assert {row["source_root"] for row in relatives} == {"session-0"}
    assert len({row["group"] for row in relatives}) == 1
    assert len({row["split"] for row in relatives}) == 1
    assert all(row["group"] != relatives[0]["group"] for row in records[5:])


def test_real_build_single_holdout_caps_and_completes_two_splits(real_export, tmp_path, monkeypatch):
    def build_episode(record, **kwargs):
        row = dict(episode_index=record["episode_index"], split=record["split"])
        return record, [row], ("profile", {"data_config": {}}), {}

    monkeypatch.setattr(real_replay, "_build_episode", build_episode)
    output = tmp_path / "replay"
    data_cli([
        "build-real", "--root", str(real_export), "--output", str(output),
        "--single-holdout", "--episodes-per-split", "1",
    ])

    complete = json.loads((output / "complete.json").read_text())
    assert complete["split_episode_counts"] == {"train": 1, "test": 1}
    assert complete["split_counts"] == {"train": 1, "test": 1}
    assert complete["samples"] == 2
