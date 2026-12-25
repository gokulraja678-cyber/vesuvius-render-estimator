"""Unit tests for estimate_render_download.py (zero external dependencies)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from estimate_render_download import (
    collect_touched_chunks,
    estimate_render_download,
    load_zarr_meta,
    parse_dtype_itemsize,
)


class TestEstimateRenderDownload(unittest.TestCase):
    def test_parse_dtype_itemsize(self) -> None:
        self.assertEqual(parse_dtype_itemsize("|u1"), 1)
        self.assertEqual(parse_dtype_itemsize("<u2"), 2)
        self.assertEqual(parse_dtype_itemsize("<f4"), 4)
        with self.assertRaises(ValueError):
            parse_dtype_itemsize("invalid")

    def test_chunk_walk_and_boundary_clamping(self) -> None:
        touched = collect_touched_chunks(
            [(128.0, 10.0, 10.0)],
            [(1.0, 0.0, 0.0)],
            num_slices=28,
            shape=(256, 256, 256),
            chunk_shape=(128, 128, 128),
        )
        self.assertEqual(touched, {(0, 0, 0), (1, 0, 0)})

        edge = collect_touched_chunks(
            [(0.0, 255.0, 255.0)],
            [(1.0, 0.0, 0.0)],
            num_slices=28,
            shape=(256, 256, 256),
            chunk_shape=(128, 128, 128),
        )
        self.assertEqual(edge, {(0, 1, 1)})

    def test_local_zarr_v2_uncompressed_exact_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vol = root / "vol.zarr"
            lvl = vol / "0"
            lvl.mkdir(parents=True)
            (lvl / ".zarray").write_text(
                json.dumps(
                    {
                        "zarr_format": 2,
                        "shape": [512, 512, 512],
                        "chunks": [128, 128, 128],
                        "dtype": "|u1",
                        "dimension_separator": "/",
                        "compressor": None,
                    }
                ),
                encoding="utf-8",
            )
            seg = root / "seg.json"
            seg.write_text(
                json.dumps(
                    {
                        "points_zyx": [[128, 50, 50], [300, 300, 300]],
                        "normals_zyx": [[1, 0, 0], [0, 1, 0]],
                    }
                ),
                encoding="utf-8",
            )
            cache = root / "cache"
            cached_file = cache / "0" / "0" / "0" / "0"
            cached_file.parent.mkdir(parents=True)
            cached_file.write_bytes(b"placeholder")

            est = estimate_render_download(
                volume=str(vol),
                segmentation=str(seg),
                num_slices=28,
                group_idx=0,
                cache_dir=str(cache),
            )
            self.assertEqual(est.total_chunks, 3)
            self.assertEqual(est.cached_chunks, 1)
            self.assertEqual(est.missing_chunks, 2)
            self.assertEqual(est.est_compressed_low_bytes, 2 * 128**3)
            self.assertEqual(est.est_compressed_high_bytes, 2 * 128**3)

    def test_local_zarr_v3_sharded_inner_subchunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vol = root / "sharded.zarr"
            lvl = vol / "0"
            lvl.mkdir(parents=True)
            (lvl / "zarr.json").write_text(
                json.dumps(
                    {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [2048, 2048, 2048],
                        "data_type": "uint8",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1024, 1024, 1024]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "codecs": [
                            {
                                "name": "sharding_indexed",
                                "configuration": {
                                    "chunk_shape": [64, 64, 64],
                                    "codecs": [{"name": "bytes"}, {"name": "vc-delta3d"}],
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            seg = root / "seg.json"
            seg.write_text(
                json.dumps(
                    {
                        "points_zyx": [[64, 10, 10]],
                        "normals_zyx": [[1, 0, 0]],
                    }
                ),
                encoding="utf-8",
            )
            meta = load_zarr_meta(str(vol), group_idx=0)
            self.assertEqual(meta.zarr_format, 3)
            self.assertEqual(meta.outer_shard_shape, (1024, 1024, 1024))
            self.assertEqual(meta.chunks, (64, 64, 64))
            self.assertEqual(meta.compressor, "vc-delta3d")

            est = estimate_render_download(volume=str(vol), segmentation=str(seg), num_slices=28)
            self.assertEqual(est.total_chunks, 2)  # sub-chunks (0,0,0) and (1,0,0)
            self.assertEqual(est.outer_shards_touched, 1)  # both sit inside outer shard (0,0,0)
            self.assertEqual(est.total_raw_bytes, 2 * 64**3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
