# vesuvius-render-estimator

Read-only CLI estimator for **Vesuvius Challenge** `vc_render_tifxyz` downloads (**0 voxel bytes downloaded**).

Built in response to [`ScrollPrize/villa#2478`](https://github.com/ScrollPrize/villa/issues/2478) (*"Would a small download estimate before `vc_render_tifxyz` be welcome?"*), acknowledging `@LynnHenry` (original proposal), `@BuckdaddyStudio` (standalone Intelligent Render Preflight submissions), and auto-closed `PR #2581`.

## Features
- Reads **only** Zarr metadata JSON (`.zarray` v2 or `zarr.json` v3) locally or over public `https://` — **zero voxel body downloads**.
- **Exact Zarr v3 `sharding_indexed` byte-size reading (`--read-shard-index`):** fetches only tiny shard index tails (e.g. `64 KiB` per `1024³` shard via HTTP `Range` requests), **verifies CRC32C (Castagnoli)** on every shard index, counts present vs empty sub-chunks, and reports exact compressed byte-range payload sizes vs full outer shards!
- **Quad-interior dense sampling (`--dense-grid`):** adds center & edge-midpoint samples for every valid 2×2 `.tifxyz` grid quad so downsampled (`scale=0.05`, ~20-voxel spacing) surfaces don't miss interior chunks.
- **Exact uncompressed sizing** when `compressor` is `None`, plus optional `--sample-head N` HTTP `HEAD` sampling on unsharded HTTP Zarr stores.
- **No C++ build required:** reads binary `.tifxyz` surfaces via `vc_reader.tifxyz` when installed, or falls back cleanly to `tifffile` + `numpy`.
- **Valid-masked normals:** masks `-1.0` invalid sentinels before finite-difference normal estimation, then walks `±num_slices / 2`.
- **Read-only local cache check** (`~/.VC3D/remote_cache` dot/slash layouts) and `--json` output.

## Install
```bash
python3 -m venv .venv
source .venv/bin/activate
# Optional: only required for binary LZW-compressed .tifxyz without vc_reader
pip install -r requirements.txt
```

## Usage
```bash
# Uncompressed Zarr v2 (128^3 chunks) with dense quad-interior sampling
python3 estimate_render_download.py \
  --volume https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr \
  --segmentation /path/to/20230702185753-on-20230205180739-7.91um.tifxyz \
  --num-slices 28 --dense-grid --sample-head 8 --cache-dir ~/.VC3D/remote_cache

# Sharded Zarr v3 (vc-delta3d) with dense sampling + EXACT CRC32C-verified shard-index byte sizing
python3 estimate_render_download.py \
  --volume https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
  --segmentation /path/to/20230702185753-on-20230205180739-7.91um.tifxyz \
  --num-slices 28 --dense-grid --read-shard-index --workers 8 --cache-dir ~/.VC3D/remote_cache
```

## Verified Real Scroll Runs (`PHercParis4`, `20230702185753`)
Segment metadata: `(776, 559)` float32, `381,378` valid vertices (`scale: [0.05, 0.05]`), sentinel `-1.0`. Zero voxel bytes downloaded.

| Volume | Mode | Touch Count | Exact Wire Size | ETA @ 10 / 100 Mbps |
| :--- | :--- | :--- | :--- | :--- |
| `20230205180739-7.910um-54keV-masked.zarr` (v2, `128³`, uncompressed) | Vertex-only | `6,174` chunks | `12.06 GiB` (`HEAD` `~2.00 MiB/chunk`) | `172.6m` / `17.3m` |
| `20230205180739-7.910um-54keV-masked.zarr` (v2, `128³`, uncompressed) | **`--dense-grid`** | **`6,274` chunks** (`+100` caught) | **`12.25 GiB`** | `175.4m` / `17.5m` |
| `...fast-q1-c64-v0.3.2.vcd3d.zarr` (v3 sharded, `64³` / `1024³`, `vc-delta3d`) | Vertex-only | `31,553` sub-chunks (`76` shards) | `2.56 GiB` (`76/76` CRC32C OK) | `36.6m` / `3.7m` |
| `...fast-q1-c64-v0.3.2.vcd3d.zarr` (v3 sharded, `64³` / `1024³`, `vc-delta3d`) | **`--dense-grid`** | **`32,471` sub-chunks** (`+918` caught, `32,142` present / `329` empty) | **`2.63 GiB`** (`2.63 GiB` + `4.75 MiB` idx, **76/76 CRC32C OK**, `3.02×` ratio — saves **`21.06 GiB` / `88.9%`** vs `23.70 GiB` full shards!) | **`37.7m` / `3.8m`** |

## Tests
```bash
python3 -m unittest discover -s . -p "test_*.py" -v
# Ran 7 tests in 0.083s — OK
```

## Known Limitations
- `--dense-grid` catches midpoint/edge-midpoint interior chunks on curved `scale=0.05` quads, though extreme sparse triangles wider than ~128 voxels should still be validated against a full `vc_render_tifxyz` byte trace.
- Direct `s3://` metadata requires `fsspec`/`s3fs` or `vc_reader`; use the public `https://` mirror or local Zarr path otherwise.
- Tested with `tifffile`/`numpy` on macOS Apple M1; native `vc_reader` integration is not yet run.
- `--read-shard-index` checks full-shard cache presence (`~/.VC3D/remote_cache`), not partial sub-chunk range caches.

## License
MIT — see [LICENSE](LICENSE).
