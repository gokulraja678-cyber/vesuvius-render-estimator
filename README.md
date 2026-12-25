# vesuvius-render-estimator

Read-only CLI estimator for **Vesuvius Challenge** `vc_render_tifxyz` downloads (**0 voxel bytes downloaded**).

Built in response to [`ScrollPrize/villa#2478`](https://github.com/ScrollPrize/villa/issues/2478) (*"Would a small download estimate before `vc_render_tifxyz` be welcome?"*), acknowledging `@LynnHenry` (original proposal), `@BuckdaddyStudio` (standalone Intelligent Render Preflight submissions), and auto-closed `PR #2581`.

## Features
- Reads **only** Zarr metadata JSON (`.zarray` v2 or `zarr.json` v3) locally or over public `https://` — **zero voxel body downloads**.
- **Exact Zarr v3 `sharding_indexed` byte-size reading (`--read-shard-index`):** fetches only tiny shard index tails (e.g. `64 KiB` per `1024³` shard via HTTP `Range` requests), **verifies CRC32C (Castagnoli)** on every shard index, counts present vs empty sub-chunks, and reports exact compressed byte-range payload sizes vs full outer shards!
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
# Uncompressed Zarr v2 (128^3 chunks) with HTTP HEAD verification
python3 estimate_render_download.py \
  --volume https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr \
  --segmentation /path/to/20230702185753-on-20230205180739-7.91um.tifxyz \
  --num-slices 28 --sample-head 8 --cache-dir ~/.VC3D/remote_cache

# Sharded Zarr v3 (vc-delta3d) with EXACT CRC32C-verified shard-index byte sizing
python3 estimate_render_download.py \
  --volume https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
  --segmentation /path/to/20230702185753-on-20230205180739-7.91um.tifxyz \
  --num-slices 28 --read-shard-index --workers 8 --cache-dir ~/.VC3D/remote_cache
```

## Verified Real Scroll Runs (`PHercParis4`, `20230702185753`)
Segment metadata: `(776, 559)` float32, `381,378` valid vertices (`scale: [0.05, 0.05]`), sentinel `-1.0`. Zero voxel bytes downloaded.

| Volume | Format / Codec | Touch Count | Exact Wire Size | ETA @ 10 / 100 Mbps |
| :--- | :--- | :--- | :--- | :--- |
| `20230205180739-7.910um-54keV-masked.zarr` | Zarr v2, `128³`, uncompressed | `6,174` chunks | **`12.06 GiB`** (`HEAD` `~2.00 MiB/chunk`) | `172.6m` / `17.3m` |
| `20230205180739-7.910um-54keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr` | Zarr v3 sharded, `64³` inner / `1024³` outer, `vc-delta3d` | `31,553` sub-chunks (`31,233` present, `320` empty) across `76` shards | **`2.56 GiB`** (`2.55 GiB` payloads + `4.75 MiB` indexes, **76/76 CRC32C OK**, `3.02×` ratio — saves **`21.14 GiB` / `89.2%`** vs `23.70 GiB` full shards!) | **`36.6m` / `3.7m`** |

## Tests
```bash
python3 -m unittest discover -s . -p "test_*.py" -v
# Ran 6 tests in 0.007s — OK
```

## Known Limitations
- Stored `.tifxyz` grids at `scale=0.05` space vertices ~20 voxels apart; dense triangle-interior rasterization can touch slightly more boundary chunks than vertex-only normal walks.
- Direct `s3://` metadata requires `fsspec`/`s3fs` or `vc_reader`; use the public `https://` mirror or local Zarr path otherwise.
- Tested with `tifffile`/`numpy` on macOS Apple M1; native `vc_reader` integration and comparison against a full `vc_render_tifxyz` byte trace are not yet run.
- `--read-shard-index` checks full-shard cache presence (`~/.VC3D/remote_cache`), not partial sub-chunk range caches.

## License
MIT — see [LICENSE](LICENSE).
