"""Turn tournament set VODs into a structured dataset of individual games."""

from smash_vl.dataset.builder import (
    DatasetConfig,
    VodEntry,
    build_dataset,
    download_vod,
    load_vod_manifest,
    process_vod,
    read_observations,
)
from smash_vl.dataset.segment import GameSegment, GameSegmenter, GameSegments, segment_games

__all__ = [
    "DatasetConfig",
    "GameSegment",
    "GameSegmenter",
    "GameSegments",
    "VodEntry",
    "build_dataset",
    "download_vod",
    "load_vod_manifest",
    "process_vod",
    "read_observations",
    "segment_games",
]
