"""Read-only download estimator for Vesuvius `vc_render_tifxyz` (Issue #2478).

Estimates how many level-0 Zarr chunks — and exact wire bytes / ETAs — rendering
a `.tifxyz` surface segment will touch along its normals (±num_slices / 2) WITHOUT
downloading any voxel chunk bodies.

Supports:
  - Zarr v2 (`.zarray`) and Zarr v3 (`zarr.json`), including `sharding_indexed`
    inner sub-chunk reporting AND **exact byte-size reading** (`--read-shard-index`)
    via tiny HTTP `Range` requests on shard index tables (CRC32C verified!).
  - Real binary `.tifxyz` directories via `vc_reader.tifxyz` (when installed) OR
    pure Python `tifffile` + `numpy` fallback (no C++ build required).
  - Portable JSON surface fixtures (`{"points_zyx": [...], "normals_zyx": [...]}`).
  - Optional read-only cache check (e.g. `~/.VC3D/remote_cache`) and HTTP `HEAD` sampling.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import struct
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

DTYPE_ITEMSIZE_RE = re.compile(r"[<>|=]?[a-zA-Z](\d+)")
CONTENT_RANGE_TOTAL_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)")
SPEED_MBPS_PRESETS = (10, 50, 100, 500)
EMPTY_SHARD_SENTINEL = 0xFFFFFFFFFFFFFFFF
_CRC32C_POLY = 0x82F63B78


def _make_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ _CRC32C_POLY
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    """Pure-stdlib CRC32C (Castagnoli) checksum for Zarr v3 shard index verification."""
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


@dataclass(frozen=True)
class ShardIndexSpec:
    index_location: str  # "end" or "start"
    endian: str  # "little" or "big"
    has_crc32c: bool


@dataclass(frozen=True)
class ZarrArrayMeta:
    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]
    outer_shard_shape: tuple[int, int, int] | None
    shard_index: ShardIndexSpec | None
    dtype: str
    itemsize: int
    dimension_separator: str
    compressor: str | None
    zarr_format: int
    source: str


@dataclass(frozen=True)
class RenderEstimate:
    volume: str
    segmentation: str
    group_idx: int
    num_slices: int
    zarr_format: int
    compressor: str | None
    volume_shape: tuple[int, int, int]
    chunk_shape: tuple[int, int, int]
    outer_shard_shape: tuple[int, int, int] | None
    outer_shards_touched: int | None
    outer_shards_raw_bytes: int | None
    dtype: str
    total_chunks: int
    cached_chunks: int
    missing_chunks: int
    bytes_per_chunk_raw: int
    total_raw_bytes: int
    missing_raw_bytes: int
    exact_wire_bytes: int | None
    exact_payload_bytes: int | None
    exact_index_bytes: int | None
    exact_full_shards_bytes: int | None
    present_subchunks: int | None
    empty_subchunks: int | None
    shards_indexed_ok: int | None
    shards_indexed_failed: int | None
    crc32c_verified: int | None
    est_compressed_low_bytes: int
    est_compressed_high_bytes: int
    sampled_compressed_avg_bytes: int | None
    eta_minutes_by_mbps: dict[str, float]
    eta_basis: str
    cache_dir_checked: str | None


def parse_dtype_itemsize(dtype_str: str) -> int:
    m = DTYPE_ITEMSIZE_RE.fullmatch(str(dtype_str).strip())
    if not m:
        raise ValueError(f"Unsupported Zarr dtype string: {dtype_str!r}")
    return int(m.group(1))


def load_zarr_meta(volume_path: str, group_idx: int = 0) -> ZarrArrayMeta:
    """Read ONLY Zarr metadata JSON (`.zarray` or v3 `zarr.json`) — zero voxel bytes."""
    clean = volume_path.rstrip("/")
    is_http = clean.startswith("http://") or clean.startswith("https://")
    if clean.startswith("s3://"):
        raise ValueError(
            "Direct s3:// metadata needs fsspec/s3fs or ScrollPrize/villa's vc_reader. "
            "Pass the public https:// OME-Zarr URL or a local path."
        )

    candidates = [
        f"{clean}/{group_idx}/.zarray",
        f"{clean}/.zarray",
        f"{clean}/{group_idx}/zarr.json",
        f"{clean}/zarr.json",
    ]
    raw_doc: dict[str, Any] | None = None
    used_src = ""

    for cand in candidates:
        try:
            if is_http:
                req = urllib.request.Request(cand, headers={"User-Agent": "vesuvius-render-estimator/1.1"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw_doc = json.loads(resp.read().decode("utf-8"))
                used_src = cand
                break
            p = Path(cand).expanduser()
            if p.is_file():
                raw_doc = json.loads(p.read_text(encoding="utf-8"))
                used_src = str(p)
                break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue

    if raw_doc is None:
        raise FileNotFoundError(f"Could not locate Zarr metadata under {volume_path!r} (group_idx={group_idx})")

    # Zarr v2 `.zarray`
    if "chunks" in raw_doc and "shape" in raw_doc and raw_doc.get("zarr_format", 2) == 2:
        shape = tuple(int(v) for v in raw_doc["shape"][:3])
        chunks = tuple(int(v) for v in raw_doc["chunks"][:3])
        dtype_str = str(raw_doc["dtype"])
        comp = raw_doc.get("compressor")
        comp_id = comp.get("id") if isinstance(comp, dict) else (str(comp) if comp else None)
        sep = str(raw_doc.get("dimension_separator") or ".")
        return ZarrArrayMeta(
            shape=shape,
            chunks=chunks,
            outer_shard_shape=None,
            shard_index=None,
            dtype=dtype_str,
            itemsize=parse_dtype_itemsize(dtype_str),
            dimension_separator=sep,
            compressor=comp_id,
            zarr_format=2,
            source=used_src,
        )

    # Zarr v3 `zarr.json` (plain or `sharding_indexed`)
    if raw_doc.get("zarr_format") == 3 and raw_doc.get("node_type") == "array":
        shape = tuple(int(v) for v in raw_doc["shape"][:3])
        outer_chunk = ((raw_doc.get("chunk_grid") or {}).get("configuration") or {}).get("chunk_shape")
        if not outer_chunk:
            raise ValueError(f"Missing v3 chunk_shape in {used_src}")
        outer_tuple = tuple(int(v) for v in outer_chunk[:3])
        sep = str(((raw_doc.get("chunk_key_encoding") or {}).get("configuration") or {}).get("separator") or "/")

        dtype_name = str(raw_doc.get("data_type") or "uint8")
        v3_sizes = {"uint8": 1, "int8": 1, "uint16": 2, "int16": 2, "float16": 2, "uint32": 4, "float32": 4}
        itemsize = v3_sizes.get(dtype_name, 1)

        inner_chunk: tuple[int, int, int] | None = None
        outer_shard_shape: tuple[int, int, int] | None = None
        shard_index: ShardIndexSpec | None = None
        comp_names: list[str] = []

        for codec in raw_doc.get("codecs") or []:
            if not isinstance(codec, dict):
                continue
            cname = str(codec.get("name") or "")
            if cname == "sharding_indexed":
                cfg = codec.get("configuration") or {}
                sub_shape = cfg.get("chunk_shape")
                if sub_shape:
                    outer_shard_shape = outer_tuple
                    inner_chunk = tuple(int(v) for v in sub_shape[:3])
                idx_loc = str(cfg.get("index_location") or "end").lower()
                endian = "little"
                has_crc = False
                for ic in cfg.get("index_codecs") or []:
                    if not isinstance(ic, dict):
                        continue
                    ic_name = str(ic.get("name") or "")
                    if ic_name == "bytes":
                        endian = str((ic.get("configuration") or {}).get("endian") or "little").lower()
                    elif ic_name == "crc32c":
                        has_crc = True
                shard_index = ShardIndexSpec(index_location=idx_loc, endian=endian, has_crc32c=has_crc)
                for sc in cfg.get("codecs") or []:
                    if isinstance(sc, dict):
                        sc_name = str(sc.get("name") or "")
                        if sc_name and sc_name != "bytes":
                            comp_names.append(sc_name)
            elif cname and cname != "bytes":
                comp_names.append(cname)

        comp_id = ",".join(comp_names) if comp_names else None
        effective_chunks = inner_chunk if inner_chunk is not None else outer_tuple
        return ZarrArrayMeta(
            shape=shape,
            chunks=effective_chunks,
            outer_shard_shape=outer_shard_shape,
            shard_index=shard_index,
            dtype=dtype_name,
            itemsize=itemsize,
            dimension_separator=sep,
            compressor=comp_id,
            zarr_format=3,
            source=used_src,
        )

    raise ValueError(f"Unrecognized Zarr metadata format in {used_src}")


def _normalize(vec: Sequence[float]) -> tuple[float, float, float]:
    nx, ny, nz = float(vec[0]), float(vec[1]), float(vec[2])
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    if mag <= 1e-12:
        return (0.0, 0.0, 0.0)
    return (nx / mag, ny / mag, nz / mag)


def collect_touched_chunks(
    points_zyx: Iterable[Sequence[float]],
    normals_zyx: Iterable[Sequence[float]],
    num_slices: int,
    shape: tuple[int, int, int],
    chunk_shape: tuple[int, int, int],
) -> set[tuple[int, int, int]]:
    """Return deduplicated (cz, cy, cx) indices touched along ±num_slices/2."""
    if num_slices < 1:
        raise ValueError("num_slices must be >= 1")
    half = (num_slices - 1) / 2.0
    step_offsets = sorted({-half, 0.0, half, *(float(i) - half for i in range(num_slices))})

    sz, sy, sx = shape
    cz_sz, cy_sz, cx_sz = chunk_shape
    max_cz = max(0, (sz - 1) // cz_sz)
    max_cy = max(0, (sy - 1) // cy_sz)
    max_cx = max(0, (sx - 1) // cx_sz)

    touched: set[tuple[int, int, int]] = set()
    for pt, nrm in zip(points_zyx, normals_zyx):
        pz, py, px = float(pt[0]), float(pt[1]), float(pt[2])
        nz, ny, nx = _normalize(nrm)
        for off in step_offsets:
            zz = pz + nz * off
            yy = py + ny * off
            xx = px + nx * off
            if zz < 0 or yy < 0 or xx < 0 or zz >= sz or yy >= sy or xx >= sx:
                continue
            touched.add((min(max_cz, int(zz) // cz_sz), min(max_cy, int(yy) // cy_sz), min(max_cx, int(xx) // cx_sz)))
    return touched


def group_subchunks_by_shard(
    chunks: set[tuple[int, int, int]],
    chunk_shape: tuple[int, int, int],
    shard_shape: tuple[int, int, int],
) -> dict[tuple[int, int, int], list[tuple[int, int, int]]]:
    """Group inner sub-chunk coordinates by their parent outer shard, keeping local indices."""
    sz, sy, sx = shard_shape
    cz, cy, cx = chunk_shape
    grouped: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for iz, iy, ix in chunks:
        vz, vy, vx = iz * cz, iy * cy, ix * cx
        shard = (vz // sz, vy // sy, vx // sx)
        local = ((vz % sz) // cz, (vy % sy) // cy, (vx % sx) // cx)
        grouped.setdefault(shard, []).append(local)
    return grouped


def parse_shard_index(
    raw: bytes,
    chunks_per_shard: tuple[int, int, int],
    spec: ShardIndexSpec,
) -> tuple[list[tuple[int, int]], bool]:
    """Parse Zarr v3 `sharding_indexed` index bytes into (offset, nbytes) entries + CRC status."""
    nz, ny, nx = chunks_per_shard
    n_entries = nz * ny * nx
    payload_len = n_entries * 16
    expected_len = payload_len + (4 if spec.has_crc32c else 0)
    if len(raw) != expected_len:
        raise ValueError(f"Shard index length mismatch: got {len(raw)} bytes, expected {expected_len}")

    payload = raw[:payload_len]
    crc_ok = False
    if spec.has_crc32c:
        expected_crc = struct.unpack_from("<I", raw, payload_len)[0]
        actual_crc = crc32c(payload)
        if actual_crc != expected_crc:
            raise ValueError(f"Shard index CRC32C mismatch: got {actual_crc:#x}, expected {expected_crc:#x}")
        crc_ok = True

    fmt = "<QQ" if spec.endian != "big" else ">QQ"
    entries = [struct.unpack_from(fmt, payload, i * 16) for i in range(n_entries)]
    return entries, crc_ok


def read_exact_sharded_bytes(
    volume_path: str,
    group_idx: int,
    grouped: dict[tuple[int, int, int], list[tuple[int, int, int]]],
    meta: ZarrArrayMeta,
    max_workers: int = 8,
) -> dict[str, int]:
    """Fetch ONLY shard index tables (e.g. 64 KiB each) and sum exact sub-chunk compressed sizes."""
    assert meta.outer_shard_shape is not None and meta.shard_index is not None
    spec = meta.shard_index
    chunks_per_shard = (
        meta.outer_shard_shape[0] // meta.chunks[0],
        meta.outer_shard_shape[1] // meta.chunks[1],
        meta.outer_shard_shape[2] // meta.chunks[2],
    )
    _, ny, nx = chunks_per_shard
    index_bytes = math.prod(chunks_per_shard) * 16 + (4 if spec.has_crc32c else 0)
    clean = volume_path.rstrip("/")
    is_http = clean.startswith("http://") or clean.startswith("https://")
    sep = meta.dimension_separator

    def _fetch_one(item: tuple[tuple[int, int, int], list[tuple[int, int, int]]]) -> dict[str, int]:
        shard_coord, locals_list = item
        key = sep.join(str(c) for c in shard_coord)
        total_file_bytes = 0
        raw: bytes | None = None

        if is_http:
            shard_url = f"{clean}/{group_idx}/c/{key}"
            rng = f"bytes=-{index_bytes}" if spec.index_location == "end" else f"bytes=0-{index_bytes - 1}"
            req = urllib.request.Request(
                shard_url,
                headers={"User-Agent": "vesuvius-render-estimator/1.1", "Range": rng},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status not in (200, 206):
                    raise OSError(f"Unexpected HTTP {resp.status} for {shard_url}")
                buf = resp.read()
                cr = resp.headers.get("Content-Range") or ""
                m = CONTENT_RANGE_TOTAL_RE.search(cr)
                if m:
                    total_file_bytes = int(m.group(1))
                elif resp.status == 200:
                    total_file_bytes = len(buf)
                # Guard against servers ignoring Range and returning full object
                if len(buf) > index_bytes:
                    raw = buf[-index_bytes:] if spec.index_location == "end" else buf[:index_bytes]
                else:
                    raw = buf
        else:
            candidates = [
                Path(clean).expanduser() / str(group_idx) / "c" / key,
                Path(clean).expanduser() / "c" / key,
            ]
            shard_file = next((c for c in candidates if c.is_file()), None)
            if shard_file is None:
                return {"ok": 0, "missing_shard": 1, "payload": 0, "index": 0, "full": 0, "present": 0, "empty": len(locals_list), "crc": 0}
            total_file_bytes = shard_file.stat().st_size
            with shard_file.open("rb") as fh:
                if spec.index_location == "end":
                    fh.seek(max(0, total_file_bytes - index_bytes))
                raw = fh.read(index_bytes)

        entries, crc_ok = parse_shard_index(raw, chunks_per_shard, spec)
        payload = 0
        present = 0
        empty = 0
        for lz, ly, lx in locals_list:
            flat_idx = ((lz * ny) + ly) * nx + lx
            off, nbytes = entries[flat_idx]
            if off == EMPTY_SHARD_SENTINEL and nbytes == EMPTY_SHARD_SENTINEL:
                empty += 1
            else:
                payload += nbytes
                present += 1
        return {
            "ok": 1,
            "missing_shard": 0,
            "payload": payload,
            "index": index_bytes,
            "full": total_file_bytes,
            "present": present,
            "empty": empty,
            "crc": 1 if crc_ok else 0,
        }

    totals = {
        "ok": 0,
        "failed": 0,
        "payload": 0,
        "index": 0,
        "full": 0,
        "present": 0,
        "empty": 0,
        "crc": 0,
    }
    workers = max(1, min(max_workers, len(grouped)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_one, it) for it in grouped.items()]
        for fut in concurrent.futures.as_completed(futs):
            try:
                r = fut.result()
                if r.get("missing_shard"):
                    totals["empty"] += r["empty"]
                    totals["ok"] += 1
                else:
                    totals["ok"] += r["ok"]
                    totals["payload"] += r["payload"]
                    totals["index"] += r["index"]
                    totals["full"] += r["full"]
                    totals["present"] += r["present"]
                    totals["empty"] += r["empty"]
                    totals["crc"] += r["crc"]
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                totals["failed"] += 1
    return totals


def load_surface_arrays(seg_path: str, dense_grid: bool = False):
    """Load real `.tifxyz` or portable `.json` surface arrays as (z, y, x, nz, ny, nx)."""
    p = Path(seg_path).expanduser()
    if p.is_file() and p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        pts = [tuple(float(v) for v in pt) for pt in doc["points_zyx"]]
        nrms = [tuple(float(v) for v in nv) for nv in doc["normals_zyx"]]
        if len(pts) != len(nrms):
            raise ValueError("points_zyx and normals_zyx length mismatch")
        return ("lists", pts, nrms)

    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Reading binary .tifxyz segments requires `numpy` + `tifffile` (or `vc_reader`)."
        ) from exc

    x = y = z = None
    try:
        from vc_reader import tifxyz  # type: ignore

        surf = tifxyz.read_tifxyz(str(p))
        x = np.asarray(surf.x, dtype=np.float64)
        y = np.asarray(surf.y, dtype=np.float64)
        z = np.asarray(surf.z, dtype=np.float64)
    except ImportError:
        try:
            import tifffile  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Reading binary .tifxyz segments requires `tifffile` (plus `imagecodecs` for LZW) or `vc_reader`."
            ) from exc
        if not (p / "x.tif").is_file() or not (p / "y.tif").is_file() or not (p / "z.tif").is_file():
            raise FileNotFoundError(f"Expected x.tif, y.tif, z.tif inside {p}")
        x = np.asarray(tifffile.imread(p / "x.tif"), dtype=np.float64)
        y = np.asarray(tifffile.imread(p / "y.tif"), dtype=np.float64)
        z = np.asarray(tifffile.imread(p / "z.tif"), dtype=np.float64)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0) & (y >= 0) & (z >= 0)
    xv = np.where(valid, x, np.nan)
    yv = np.where(valid, y, np.nan)
    zv = np.where(valid, z, np.nan)

    def _diff_axis(arr: Any, axis: int) -> Any:
        fwd = np.full_like(arr, np.nan)
        bwd = np.full_like(arr, np.nan)
        if axis == 1:
            fwd[:, :-1] = arr[:, 1:] - arr[:, :-1]
            bwd[:, 1:] = arr[:, 1:] - arr[:, :-1]
        else:
            fwd[:-1, :] = arr[1:, :] - arr[:-1, :]
            bwd[1:, :] = arr[1:, :] - arr[:-1, :]
        both = np.isfinite(fwd) & np.isfinite(bwd)
        out = np.where(both, 0.5 * (fwd + bwd), np.where(np.isfinite(fwd), fwd, bwd))
        return np.where(np.isfinite(out), out, 0.0)

    dx_u, dy_u, dz_u = _diff_axis(xv, 1), _diff_axis(yv, 1), _diff_axis(zv, 1)
    dx_v, dy_v, dz_v = _diff_axis(xv, 0), _diff_axis(yv, 0), _diff_axis(zv, 0)
    nx = dy_u * dz_v - dz_u * dy_v
    ny = dz_u * dx_v - dx_u * dz_v
    nz = dx_u * dy_v - dy_u * dx_v
    mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    good_n = valid & (mag > 1e-9)
    nz_u = np.where(good_n, nz / np.where(good_n, mag, 1.0), 0.0)
    ny_u = np.where(good_n, ny / np.where(good_n, mag, 1.0), 0.0)
    nx_u = np.where(good_n, nx / np.where(good_n, mag, 1.0), 0.0)

    pz_v, py_v, px_v = z[valid], y[valid], x[valid]
    nz_v, ny_v, nx_v = nz_u[valid], ny_u[valid], nx_u[valid]

    if dense_grid and z.shape[0] >= 2 and z.shape[1] >= 2:
        ez, ey, ex, enz, eny, enx = _densify_quad_centers(z, y, x, valid, nz_u, ny_u, nx_u)
        if ez.size > 0:
            pz_v = np.concatenate([pz_v, ez])
            py_v = np.concatenate([py_v, ey])
            px_v = np.concatenate([px_v, ex])
            nz_v = np.concatenate([nz_v, enz])
            ny_v = np.concatenate([ny_v, eny])
            nx_v = np.concatenate([nx_v, enx])

    return ("numpy", pz_v, py_v, px_v, nz_v, ny_v, nx_v)


def collect_touched_chunks_numpy(
    pz: Any,
    py: Any,
    px: Any,
    nz: Any,
    ny: Any,
    nx: Any,
    num_slices: int,
    shape: tuple[int, int, int],
    chunk_shape: tuple[int, int, int],
) -> set[tuple[int, int, int]]:
    """Fast vectorized chunk collection along ±num_slices/2 normals."""
    import numpy as np  # type: ignore

    if num_slices < 1:
        raise ValueError("num_slices must be >= 1")
    half = (num_slices - 1) / 2.0
    offsets = sorted({-half, 0.0, half, *(float(i) - half for i in range(num_slices))})
    sz, sy, sx = shape
    cz_sz, cy_sz, cx_sz = chunk_shape
    max_cz = max(0, (sz - 1) // cz_sz)
    max_cy = max(0, (sy - 1) // cy_sz)
    max_cx = max(0, (sx - 1) // cx_sz)

    packed = np.empty(0, dtype=np.int64)
    stride_y = max_cx + 1
    stride_z = (max_cy + 1) * stride_y

    for off in offsets:
        zz = pz + nz * off
        yy = py + ny * off
        xx = px + nx * off
        inside = (zz >= 0) & (yy >= 0) & (xx >= 0) & (zz < sz) & (yy < sy) & (xx < sx)
        if not np.any(inside):
            continue
        cz = np.minimum(max_cz, zz[inside].astype(np.int64) // cz_sz)
        cy = np.minimum(max_cy, yy[inside].astype(np.int64) // cy_sz)
        cx = np.minimum(max_cx, xx[inside].astype(np.int64) // cx_sz)
        keys = cz * stride_z + cy * stride_y + cx
        packed = np.unique(np.concatenate([packed, np.unique(keys)]))

    touched: set[tuple[int, int, int]] = set()
    for k in packed.tolist():
        cz = k // stride_z
        rem = k % stride_z
        cy = rem // stride_y
        cx = rem % stride_y
        touched.add((int(cz), int(cy), int(cx)))
    return touched


def _densify_quad_centers(
    z_grid: Any,
    y_grid: Any,
    x_grid: Any,
    valid: Any,
    nz_grid: Any,
    ny_grid: Any,
    nx_grid: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Add midpoint & edge-midpoint samples for every valid 2x2 grid quad.

    Prevents downsampled `tifxyz` grids (e.g. `scale=0.05`, ~20 voxels apart) from
    straddling chunk boundaries without marking the interior chunk.
    """
    import numpy as np  # type: ignore

    q_valid = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if not np.any(q_valid):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty, empty

    def _avg_quad(a: Any):
        c00, c01, c10, c11 = a[:-1, :-1][q_valid], a[:-1, 1:][q_valid], a[1:, :-1][q_valid], a[1:, 1:][q_valid]
        return np.concatenate([
            0.25 * (c00 + c01 + c10 + c11),  # center
            0.5 * (c00 + c01),               # top edge
            0.5 * (c10 + c11),               # bottom edge
            0.5 * (c00 + c10),               # left edge
            0.5 * (c01 + c11),               # right edge
        ])

    ez, ey, ex = _avg_quad(z_grid), _avg_quad(y_grid), _avg_quad(x_grid)
    enz, eny, enx = _avg_quad(nz_grid), _avg_quad(ny_grid), _avg_quad(nx_grid)
    mag = np.sqrt(enz * enz + eny * eny + enx * enx)
    good = mag > 1e-9
    enz = np.where(good, enz / np.where(good, mag, 1.0), 0.0)
    eny = np.where(good, eny / np.where(good, mag, 1.0), 0.0)
    enx = np.where(good, enx / np.where(good, mag, 1.0), 0.0)
    return ez, ey, ex, enz, eny, enx


def count_cached_chunks(
    touched: set[tuple[int, int, int]],
    cache_dir: str | None,
    group_idx: int,
    dimension_separator: str,
) -> tuple[int, str | None]:
    """Count chunks already present locally (read-only dot/slash layout check)."""
    if not cache_dir:
        return 0, None
    root = Path(cache_dir).expanduser()
    if not root.is_dir():
        return 0, str(root)

    cached = 0
    for cz, cy, cx in touched:
        keys = [
            root / f"{group_idx}" / f"{cz}.{cy}.{cx}",
            root / f"{group_idx}" / f"{cz}" / f"{cy}" / f"{cx}",
            root / f"{cz}{dimension_separator}{cy}{dimension_separator}{cx}",
            root / f"{cz}.{cy}.{cx}",
            root / f"{cz}" / f"{cy}" / f"{cx}",
        ]
        if any(k.is_file() for k in keys):
            cached += 1
    return cached, str(root)


def sample_http_chunk_sizes(
    volume_url: str,
    group_idx: int,
    touched: set[tuple[int, int, int]],
    dimension_separator: str,
    max_samples: int = 8,
    zarr_format: int = 2,
) -> int | None:
    """Optionally issue HTTP HEAD requests (zero voxel body download) on up to N chunks."""
    if max_samples <= 0 or not (volume_url.startswith("http://") or volume_url.startswith("https://")):
        return None
    base = volume_url.rstrip("/")
    sizes: list[int] = []
    sorted_chunks = sorted(touched)
    if not sorted_chunks:
        return None
    step = max(1, len(sorted_chunks) // max_samples)
    for cz, cy, cx in sorted_chunks[::step][:max_samples]:
        key = dimension_separator.join((str(cz), str(cy), str(cx)))
        chunk_url = f"{base}/{group_idx}/c/{key}" if zarr_format == 3 else f"{base}/{group_idx}/{key}"
        try:
            req = urllib.request.Request(
                chunk_url,
                method="HEAD",
                headers={"User-Agent": "vesuvius-render-estimator/1.1"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit():
                    sizes.append(int(cl))
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return int(round(sum(sizes) / len(sizes))) if sizes else None


def estimate_render_download(
    volume: str,
    segmentation: str,
    num_slices: int = 28,
    group_idx: int = 0,
    cache_dir: str | None = None,
    sample_head: int = 0,
    read_shard_index: bool = False,
    workers: int = 8,
    dense_grid: bool = False,
) -> RenderEstimate:
    meta = load_zarr_meta(volume, group_idx=group_idx)
    loaded = load_surface_arrays(segmentation, dense_grid=dense_grid)
    if loaded[0] == "numpy":
        _, pz, py, px, nz, ny, nx = loaded
        touched = collect_touched_chunks_numpy(
            pz, py, px, nz, ny, nx, num_slices=num_slices, shape=meta.shape, chunk_shape=meta.chunks
        )
    else:
        touched = collect_touched_chunks(
            loaded[1], loaded[2], num_slices=num_slices, shape=meta.shape, chunk_shape=meta.chunks
        )

    outer_shards_touched: int | None = None
    outer_shards_raw_bytes: int | None = None
    exact_wire_bytes: int | None = None
    exact_payload_bytes: int | None = None
    exact_index_bytes: int | None = None
    exact_full_shards_bytes: int | None = None
    present_subchunks: int | None = None
    empty_subchunks: int | None = None
    shards_indexed_ok: int | None = None
    shards_indexed_failed: int | None = None
    crc32c_verified: int | None = None

    if meta.outer_shard_shape is not None:
        grouped = group_subchunks_by_shard(touched, meta.chunks, meta.outer_shard_shape)
        outer_shards_touched = len(grouped)
        outer_shards_raw_bytes = outer_shards_touched * math.prod(meta.outer_shard_shape) * meta.itemsize
        cached, checked_dir = count_cached_chunks(set(grouped.keys()), cache_dir, group_idx, meta.dimension_separator)
        if read_shard_index and meta.shard_index is not None:
            stats = read_exact_sharded_bytes(volume, group_idx, grouped, meta, max_workers=workers)
            shards_indexed_ok = stats["ok"]
            shards_indexed_failed = stats["failed"]
            crc32c_verified = stats["crc"]
            present_subchunks = stats["present"]
            empty_subchunks = stats["empty"]
            if stats["failed"] == 0:
                exact_payload_bytes = stats["payload"]
                exact_index_bytes = stats["index"]
                exact_wire_bytes = exact_payload_bytes + exact_index_bytes
                exact_full_shards_bytes = stats["full"]
    else:
        cached, checked_dir = count_cached_chunks(touched, cache_dir, group_idx, meta.dimension_separator)

    total = len(touched)
    missing = total if meta.outer_shard_shape is not None else max(0, total - cached)

    bytes_per_chunk_raw = math.prod(meta.chunks) * meta.itemsize
    total_raw = total * bytes_per_chunk_raw
    missing_raw = missing * bytes_per_chunk_raw

    sampled_avg = None
    if meta.outer_shard_shape is None:
        sampled_avg = sample_http_chunk_sizes(
            volume, group_idx, touched, meta.dimension_separator, sample_head, zarr_format=meta.zarr_format
        )

    if exact_wire_bytes is not None:
        est_low = exact_wire_bytes
        est_high = exact_wire_bytes
        eta_bytes = exact_wire_bytes
        eta_basis = "exact shard-index wire bytes"
    elif meta.compressor is None:
        exact_wire_bytes = missing_raw
        est_low = missing_raw
        est_high = missing_raw
        eta_bytes = missing_raw
        eta_basis = "exact uncompressed"
    elif sampled_avg is not None:
        est_low = int(missing * sampled_avg * 0.85)
        est_high = int(missing * sampled_avg * 1.15)
        eta_bytes = int(missing * sampled_avg)
        eta_basis = "HEAD sample avg"
    else:
        est_low = int(missing_raw * 0.35)
        est_high = int(missing_raw * 0.80)
        eta_bytes = missing_raw
        eta_basis = "raw uncompressed upper bound"

    eta = {
        str(mbps): round((eta_bytes * 8.0) / (mbps * 1_000_000.0) / 60.0, 2)
        for mbps in SPEED_MBPS_PRESETS
    }

    return RenderEstimate(
        volume=volume,
        segmentation=segmentation,
        group_idx=group_idx,
        num_slices=num_slices,
        zarr_format=meta.zarr_format,
        compressor=meta.compressor,
        volume_shape=meta.shape,
        chunk_shape=meta.chunks,
        outer_shard_shape=meta.outer_shard_shape,
        outer_shards_touched=outer_shards_touched,
        outer_shards_raw_bytes=outer_shards_raw_bytes,
        dtype=meta.dtype,
        total_chunks=total,
        cached_chunks=cached,
        missing_chunks=missing,
        bytes_per_chunk_raw=bytes_per_chunk_raw,
        total_raw_bytes=total_raw,
        missing_raw_bytes=missing_raw,
        exact_wire_bytes=exact_wire_bytes,
        exact_payload_bytes=exact_payload_bytes,
        exact_index_bytes=exact_index_bytes,
        exact_full_shards_bytes=exact_full_shards_bytes,
        present_subchunks=present_subchunks,
        empty_subchunks=empty_subchunks,
        shards_indexed_ok=shards_indexed_ok,
        shards_indexed_failed=shards_indexed_failed,
        crc32c_verified=crc32c_verified,
        est_compressed_low_bytes=est_low,
        est_compressed_high_bytes=est_high,
        sampled_compressed_avg_bytes=sampled_avg,
        eta_minutes_by_mbps=eta,
        eta_basis=eta_basis,
        cache_dir_checked=checked_dir,
    )


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.2f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.2f} KiB"
    return f"{num_bytes} B"


def _print_report(est: RenderEstimate) -> None:
    print("=== vc_render_tifxyz Download Estimate (Read-Only, 0 voxel bytes downloaded) ===")
    comp_lbl = est.compressor or "none (uncompressed)"
    print(
        f"Volume:       {est.volume}\n"
        f"Metadata:     Zarr v{est.zarr_format} | level {est.group_idx} | shape={est.volume_shape} "
        f"| chunks={est.chunk_shape} | dtype={est.dtype} | codec={comp_lbl}"
    )
    print(f"Segmentation: {est.segmentation} (num_slices={est.num_slices})")
    if est.outer_shard_shape is not None and est.outer_shards_touched is not None:
        print(
            f"Sharding:     {est.total_chunks} inner {est.chunk_shape} sub-chunks across "
            f"{est.outer_shards_touched} outer {est.outer_shard_shape} shards "
            f"({_fmt_bytes(est.outer_shards_raw_bytes or 0)} raw if full shards fetched)"
        )
        print(f"Sub-chunk raw: {_fmt_bytes(est.total_raw_bytes)} decoded (cached outer shards: {est.cached_chunks})")
    else:
        print(f"Chunks:       {est.total_chunks} total | {est.cached_chunks} cached | {est.missing_chunks} to download")
        print(f"Raw size:     {_fmt_bytes(est.missing_raw_bytes)} missing ({_fmt_bytes(est.total_raw_bytes)} total)")

    if est.exact_payload_bytes is not None and est.exact_wire_bytes is not None:
        ratio = (est.total_raw_bytes / max(est.exact_payload_bytes, 1))
        print(
            f"Exact wire:   {_fmt_bytes(est.exact_wire_bytes)} total "
            f"({_fmt_bytes(est.exact_payload_bytes)} sub-chunk payloads + {_fmt_bytes(est.exact_index_bytes or 0)} shard indexes)"
        )
        print(
            f"Index check:  {est.shards_indexed_ok}/{est.outer_shards_touched} shards OK "
            f"({est.crc32c_verified} CRC32C verified) | {est.present_subchunks} present / {est.empty_subchunks} empty sub-chunks | {ratio:.2f}x codec ratio"
        )
        if est.exact_full_shards_bytes:
            saved = est.exact_full_shards_bytes - est.exact_wire_bytes
            pct = (saved / est.exact_full_shards_bytes) * 100.0
            print(
                f"Full shards:  {_fmt_bytes(est.exact_full_shards_bytes)} compressed total "
                f"(range reads save {_fmt_bytes(saved)}, {pct:.1f}%!)"
            )
    elif est.compressor is None:
        head_note = f" (HEAD verified ~{_fmt_bytes(est.sampled_compressed_avg_bytes)}/chunk)" if est.sampled_compressed_avg_bytes else ""
        print(f"Wire size:    {_fmt_bytes(est.missing_raw_bytes)} exact uncompressed{head_note}")
    elif est.sampled_compressed_avg_bytes is not None:
        print(
            f"HEAD sample:  ~{_fmt_bytes(est.sampled_compressed_avg_bytes)}/chunk avg "
            f"-> est. {_fmt_bytes(est.est_compressed_low_bytes)} – {_fmt_bytes(est.est_compressed_high_bytes)}"
        )
    else:
        print(
            f"Est. wire:    {_fmt_bytes(est.est_compressed_low_bytes)} – {_fmt_bytes(est.est_compressed_high_bytes)} "
            "(heuristic; pass --read-shard-index on sharded v3 for exact byte sizes!)"
        )

    eta_line = " | ".join(f"{mbps} Mbps: {mins:.1f}m" for mbps, mins in est.eta_minutes_by_mbps.items())
    print(f"ETA ({est.eta_basis}): {eta_line}")
    if est.cache_dir_checked:
        print(f"Cache check:  {est.cache_dir_checked}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate level-0 Zarr chunks & exact wire bytes before vc_render_tifxyz (zero voxel downloads)."
    )
    parser.add_argument("--volume", required=True, help="Local path or public https:// OME-Zarr volume URL")
    parser.add_argument("--segmentation", required=True, help="Path to .tifxyz dir or portable .json surface")
    parser.add_argument("--num-slices", type=int, default=28, help="Slices to sample along normals (default: 28)")
    parser.add_argument("--group-idx", type=int, default=0, help="OME-Zarr pyramid level index (default: 0)")
    parser.add_argument("--cache-dir", default=None, help="Optional local cache dir (e.g. ~/.VC3D/remote_cache)")
    parser.add_argument("--sample-head", type=int, default=0, help="Optional HTTP HEAD samples on unsharded HTTP Zarr")
    parser.add_argument(
        "--read-shard-index",
        action="store_true",
        help="Fetch ONLY tiny Zarr v3 shard index tables (CRC32C verified) for exact compressed byte counts",
    )
    parser.add_argument(
        "--dense-grid",
        action="store_true",
        help="Add quad-center & edge-midpoint samples so downsampled tifxyz grids don't skip interior chunks",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent shard-index Range requests (default: 8)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args(argv)

    est = estimate_render_download(
        volume=args.volume,
        segmentation=args.segmentation,
        num_slices=args.num_slices,
        group_idx=args.group_idx,
        cache_dir=args.cache_dir,
        sample_head=args.sample_head,
        read_shard_index=args.read_shard_index,
        workers=args.workers,
        dense_grid=args.dense_grid,
    )
    if args.json:
        print(json.dumps(asdict(est), indent=2))
    else:
        _print_report(est)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
