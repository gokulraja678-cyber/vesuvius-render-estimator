"""Unit tests for estimate_render_download.py (zero external dependencies)."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from estimate_render_download import (
    EMPTY_SHARD_SENTINEL,
    ShardIndexSpec,
    collect_touched_chunks,
    crc32c,
    estimate_render_download,
    load_zarr_meta,
    parse_dtype_itemsize,
    parse_shard_index,
)


class TestEstimateRenderDownload(unittest.TestCase):
    def test_parse_dtype_itemsize(self) -> None:
        self.assertEqual(parse_dtype_itemsize("|u1"), 1)
        self.assertEqual(parse_dtype_itemsize("<u2"), 2)
        self.assertEqual(parse_dtype_itemsize("<f4"), 4)
        with self.assertRaises(ValueError):
            parse_dtype_itemsize("invalid")

    def test_crc32c_standard_vector(self) -> None:
        # Standard Castagnoli check value for ASCII "123456789"
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)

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
            self.assertEqual(est.exact_wire_bytes, 2 * 128**3)
            self.assertEqual(est.est_compressed_low_bytes, 2 * 128**3)

    def test_parse_shard_index_and_crc_reject(self) -> None:
        spec = ShardIndexSpec(index_location="end", endian="little", has_crc32c=True)
        # 2x2x2 = 8 entries
        entries = [(0, 1000)] + [(EMPTY_SHARD_SENTINEL, EMPTY_SHARD_SENTINEL)] * 7
        payload = b"".join(struct.pack("<QQ", o, n) for o, n in entries)
        raw = payload + struct.pack("<I", crc32c(payload))
        parsed, ok = parse_shard_index(raw, (2, 2, 2), spec)
        self.assertTrue(ok)
        self.assertEqual(parsed[0], (0, 1000))
        self.assertEqual(parsed[1], (EMPTY_SHARD_SENTINEL, EMPTY_SHARD_SENTINEL))

        # Corrupt 1 byte -> must raise ValueError on CRC mismatch
        bad = bytes([raw[0] ^ 0xFF]) + raw[1:]
        with self.assertRaises(ValueError):
            parse_shard_index(bad, (2, 2, 2), spec)

    def test_local_zarr_v3_sharded_exact_byte_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vol = root / "sharded.zarr"
            lvl = vol / "0"
            (lvl / "c" / "0" / "0").mkdir(parents=True)
            (lvl / "zarr.json").write_text(
                json.dumps(
                    {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [256, 256, 256],
                        "data_type": "uint8",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [128, 128, 128]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "codecs": [
                            {
                                "name": "sharding_indexed",
                                "configuration": {
                                    "chunk_shape": [64, 64, 64],
                                    "codecs": [{"name": "bytes"}, {"name": "vc-delta3d"}],
                                    "index_codecs": [
                                        {"name": "bytes", "configuration": {"endian": "little"}},
                                        {"name": "crc32c"},
                                    ],
                                    "index_location": "end",
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # Build local shard 0/0/0 with 2x2x2=8 sub-chunks; local (0,0,0)=500B, (1,0,0)=700B
            fake_payload = b"A" * 500 + b"B" * 700 + b"C" * 300
            entries = [(EMPTY_SHARD_SENTINEL, EMPTY_SHARD_SENTINEL)] * 8
            entries[0] = (0, 500)       # (z=0, y=0, x=0)
            entries[4] = (500, 700)     # (z=1, y=0, x=0) -> flat_idx = 1*4 + 0*2 + 0 = 4
            entries[1] = (1200, 300)    # untouched sub-chunk
            idx_payload = b"".join(struct.pack("<QQ", o, n) for o, n in entries)
            shard_bytes = fake_payload + idx_payload + struct.pack("<I", crc32c(idx_payload))
            (lvl / "c" / "0" / "0" / "0").write_bytes(shard_bytes)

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
            self.assertEqual(meta.outer_shard_shape, (128, 128, 128))
            self.assertEqual(meta.chunks, (64, 64, 64))
            self.assertIsNotNone(meta.shard_index)

            est = estimate_render_download(
                volume=str(vol),
                segmentation=str(seg),
                num_slices=28,
                read_shard_index=True,
            )
            self.assertEqual(est.total_chunks, 2)
            self.assertEqual(est.outer_shards_touched, 1)
            self.assertEqual(est.present_subchunks, 2)
            self.assertEqual(est.empty_subchunks, 0)
            self.assertEqual(est.exact_payload_bytes, 1200)
            self.assertEqual(est.exact_index_bytes, 8 * 16 + 4)
            self.assertEqual(est.exact_wire_bytes, 1200 + 8 * 16 + 4)
            self.assertEqual(est.crc32c_verified, 1)

    def test_densify_quad_centers_catches_interior_chunk(self) -> None:
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in base python")
        from estimate_render_download import _densify_quad_centers

        # Corners straddle chunk 0 (x=50) and chunk 2 (x=150), skipping chunk 1 (x=64..127)
        x = np.array([[50.0, 150.0], [50.0, 150.0]])
        y = np.array([[10.0, 10.0], [20.0, 20.0]])
        z = np.array([[10.0, 10.0], [10.0, 10.0]])
        valid = np.ones((2, 2), dtype=bool)
        nz = np.ones((2, 2))
        ny = np.zeros((2, 2))
        nx = np.zeros((2, 2))
        _, _, ex, _, _, _ = _densify_quad_centers(z, y, x, valid, nz, ny, nx)
        self.assertTrue(np.any((ex >= 64.0) & (ex < 128.0)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
