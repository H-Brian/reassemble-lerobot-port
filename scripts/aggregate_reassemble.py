#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Aggregate the per-shard REASSEMBLE LeRobot datasets into one, merging sidecars.

The shard porters (``port_reassemble.py``) each produced an independent LeRobot
dataset plus per-episode sidecars (events npz, audio wav) and a local
``meta/splits.json``. ``aggregate_datasets`` concatenates shards in ``repo_ids``
order with episodes kept in their existing order, so the global episode index of
shard ``k`` local episode ``i`` is ``sum(episodes of shards < k) + i``. We use that
to move each sidecar to its global index and to build a unified ``meta/splits.json``.

Sidecars are MOVED (not copied) — same filesystem, instant, no extra disk — since
the shard datasets are discarded afterwards.
"""

import argparse
import json
import shutil
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.aggregate import aggregate_datasets

DEFAULT_CACHE = Path.home() / ".cache/huggingface/lerobot"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--shard-prefix", required=True, help="e.g. lvjonok/reassemble_s")
    p.add_argument("--aggr-repo-id", required=True, help="e.g. lvjonok/reassemble")
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = p.parse_args()

    repo_ids = [f"{args.shard_prefix}{k}" for k in range(args.num_shards)]
    roots = [args.cache / rid for rid in repo_ids]
    aggr_root = args.cache / args.aggr_repo_id
    for rid, root in zip(repo_ids, roots, strict=True):
        n = json.loads((root / "meta/info.json").read_text())["total_episodes"]
        print(f"{rid}: {n} episodes")

    print("=== aggregate_datasets ===")
    aggregate_datasets(repo_ids, args.aggr_repo_id, roots=roots, aggr_root=aggr_root)

    print("=== merge sidecars + splits.json ===")
    (aggr_root / "events").mkdir(parents=True, exist_ok=True)
    (aggr_root / "audio").mkdir(parents=True, exist_ok=True)
    combined_splits: dict[str, dict] = {}
    offset = 0
    for rid, root in zip(repo_ids, roots, strict=True):
        n = json.loads((root / "meta/info.json").read_text())["total_episodes"]
        local_splits = {}
        sp = root / "meta/splits.json"
        if sp.exists():
            local_splits = json.loads(sp.read_text())
        for i in range(n):
            g = offset + i
            ev = root / "events" / f"episode_{i:06d}.npz"
            if ev.exists():
                shutil.move(str(ev), str(aggr_root / "events" / f"episode_{g:06d}.npz"))
            ad = root / "audio" / f"episode_{i:06d}"
            if ad.is_dir():
                shutil.move(str(ad), str(aggr_root / "audio" / f"episode_{g:06d}"))
            combined_splits[str(g)] = local_splits.get(str(i), {"recording": "?", "split": "unassigned"})
        offset += n
    (aggr_root / "meta" / "splits.json").write_text(json.dumps(combined_splits, indent=2))

    print("=== validate ===")
    ds = LeRobotDataset(args.aggr_repo_id, root=aggr_root)
    n_events = len(list((aggr_root / "events").glob("*.npz")))
    n_audio = len([d for d in (aggr_root / "audio").iterdir() if d.is_dir()])
    print(f"episodes={ds.num_episodes} frames={ds.num_frames} events_sidecars={n_events} audio_sidecars={n_audio}")
    assert ds.num_episodes == offset, f"episode mismatch {ds.num_episodes} != {offset}"
    train = sum(1 for v in combined_splits.values() if v["split"] == "train")
    test = sum(1 for v in combined_splits.values() if v["split"] == "test")
    print(f"splits: train={train} test={test} other={len(combined_splits) - train - test}")
    print(f"DONE -> {aggr_root}")


if __name__ == "__main__":
    main()
