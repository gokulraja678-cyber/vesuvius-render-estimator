# vesuvius-render-estimator

Read-only CLI estimator for **Vesuvius Challenge** `vc_render_tifxyz` downloads (**0 voxel bytes downloaded**).

Built in response to [`ScrollPrize/villa#2478`](https://github.com/ScrollPrize/villa/issues/2478) (*"Would a small download estimate before `vc_render_tifxyz` be welcome?"*), acknowledging `@LynnHenry` (original proposal), `@BuckdaddyStudio` (standalone Intelligent Render Preflight submissions), and auto-closed `PR #2581`.

## Features
- Reads **only** Zarr metadata JSON (`.zarray` v2 or `zarr.json` v3) locally or over public `https://` — zero voxel body downloads.
- **Zarr v3 `sharding_indexed` aware:** separates inner sub-chunks (e.g. `64³` `vc-delta3d`) from outer shards (e.g. `1024³`), preventing 10× overestimation on modern `vcd3d.zarr` volumes.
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
python3 estimate_render_download.py \
  --volume https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr \
  --segmentation /path/to/20230702185753-on-20230205180739-7.91um.tifxyz \
  --num-slices 28 \
  --sample-head 8 \
  --cache-dir ~/.VC3D/remote_cache
```

## Verified Real Scroll Runs (`PHercParis4`, `20230702185753`)
Segment metadata: `(776, 559)` float32, `381,378` valid vertices (`scale: [0.05, 0.05]`), sentinel `-1.0`.

| Volume | Format / Codec | Touch Count | Raw Size | Wire Estimate |
| :--- | :--- | :--- | :--- | :--- |
| `20230205180739-7.910um-54keV-masked.zarr` | Zarr v2, `128³`, uncompressed | `6,174` chunks | `12.06 GiB` | **`12.06 GiB` exact** (`HEAD` `~2.00 MiB/chunk`) |
| `20230205180739-7.910um-54keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr` | Zarr v3 sharded, `64³` inner / `1024³` outer, `vc-delta3d` | `31,553` sub-chunks (`76` outer shards) | `7.70 GiB` sub-chunk (`76.00 GiB` full shards) | `2.70 – 6.16 GiB` (heuristic range-read est.) |

## Tests
```bash
python3 -m unittest discover -s . -p "test_*.py" -v
```

## Known Limitations
- Stored `.tifxyz` grids at `scale=0.05` space vertices ~20 voxels apart; dense triangle-interior rasterization can touch slightly more boundary chunks than vertex-only normal walks.
- Direct `s3://` metadata requires `fsspec`/`s3fs` or `vc_reader`; use the public `https://` mirror or local Zarr path otherwise.
- Zarr v3 `sharding_indexed` byte-range sizes use a heuristic until inner shard-index (`crc32c` tail) byte-range decoding is added.
- Tested with `tifffile`/`numpy` on macOS Apple M1; native `vc_reader` integration and comparison against a full `vc_render_tifxyz` byte trace are not yet verified.

## License
MIT — see [LICENSE](LICENSE).
