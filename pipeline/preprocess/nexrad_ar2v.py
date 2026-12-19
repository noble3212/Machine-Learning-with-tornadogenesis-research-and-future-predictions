"""Minimal NEXRAD Level-II (AR2V) reader — pure python + numpy, no pyart.

pyart (arm-pyart) cannot be installed on Python 3.14 (its sdist build fails),
so this module implements the subset of the AR2V format needed for the
Phase-1 CPU radar-preprocessing baseline. It was reverse-engineered against
the arm-pyart 2.3.0 reference (pyart/io/nexrad_level2.py) and empirically
verified on the KOHX 2011-04-27 archive (328 files, 2.2 GB).

All NEXRAD structures are BIG-ENDIAN (pyart: fmt = ">" + ...).

Verified layout
---------------
*.gz is gzip; after gunzip the AR2V stream is:

* VOLUME_HEADER, 24 B:  ">9s3sII4s"  tape, extension, date, time, icao.
* COMPRESSION_RECORD, 12 B at offset 24.  Bytes 28:30:
    - b"BZ"  -> bz2 chain: first stream starts at offset 28 (magic b"BZh");
      each subsequent stream is preceded by a 4-B control word.  The first
      decompressed block INCLUDES the 12-B compression record, so the
      message buffer is the decompressed output minus its first 12 bytes.
    - b"\\x00\\x00" or b"\\t\\x80" -> uncompressed; messages start at offset 36.
* Messages: MSG_HEADER 16 B ">HBBIHIHH" = size, channels, type, seq_id,
  date, ms, segments, seg_num.  Record walk (pyart _get_record_from_buf):
    type 31 (digital radials):  mlen = size*2 - 4;  new_pos = pos+16+mlen
    type 1  (legacy radials):   parsed, then new_pos = pos + 2432
    types 5/29 and everything else: new_pos = pos + 2432 (RECORD_SIZE)
  (Segmented type-15 etc. messages each occupy a full 2432-B record.)

MSG31 header at pos+16 (offsets relative to it):
    collect_ms I@4, collect_date H@8, azimuth_number H@10, azimuth_angle f@12,
    elevation_number b@22, cut_sector b@23, elevation_angle f@24,
    block_count H@30, block_pointer_1..10 i@32..
  Block pointers are offsets from the MSG31-header start.  NOTE: 2011
  (pre-dual-pol) files carry only 9 pointer slots (68-B header); the 10th
  slot overlaps the first data block.  A slot is treated as a real block
  only if 0 < ptr < mlen-28 AND the 3 bytes at ptr+1..ptr+4 are alphabetic
  (block name).  This handles both 68-B and 72-B headers safely.

Data blocks (pointed-to), GENERIC_DATA_BLOCK = 28 B:
    ">B3sIhhhhhBBff": block_type, data_name(3s: REF/VEL/SW/ZDR/PHI/RHO/CFP),
    reserved I, ngates H, first_gate h, gate_spacing h, thresh h, snr_thres h,
    flags B, word_size B, scale f, offset f — then ngates samples
    (word_size 8 -> ">u1", 16 -> ">u2").
    Physical value = (raw - offset) / scale.  raw < thresh -> missing (NaN),
    matching pyart's masking.  KOHX 2011 REF: scale=2.0, offset=66.0,
    word_size=8, ngates=1832, first_gate=2125 m, spacing=250 m.

VOLUME_DATA_BLOCK (44 B): block_type, name, lrtup H, ver maj/min B,
    lat f@8, lon f@12, height h@16, feedhorn_height H@18, refl_calib f@20,
    power_h f@24, power_v f@28, diff_refl_calib f@32, init_phase f@36,
    vcp H@40, spare 2s.
ELEVATION_DATA_BLOCK (12 B): ..., atmos h@6, refl_calib f@8.
RADIAL_DATA_BLOCK (20 B): ..., unambig_range h@6, noise_h f@8, noise_v f@12,
    nyquist_vel h@16, spare 2s.

MSG1 (legacy radial moment) header at pos+16, pointers relative to it:
    REF at sur_pointer: scale 2.0, offset 66.0.
    VEL at vel_pointer: scale 2.0 (1.0 if doppler_resolution==4), offset 129.0.
    SW  at width_pointer: as VEL.
    azimuth_angle / elevation_angle are in 0.1-degree units.

Time: NEXRAD filenames are UTC (KOHX20110427_000121_V03.gz); msg31
collect_ms is milliseconds into the UTC day.  The reader combines the
filename date with collect_ms (verified consistent on the KOHX archive).
"""

from __future__ import annotations

import bz2
import gzip
import os
import re
import struct
from datetime import datetime, timedelta

import numpy as np

RECORD_SIZE = 2432
MSG_HEADER_FMT = ">HBBIHIHH"
MSG_HEADER_SIZE = 16

VOL_LAT_LON_FMT = ">ff"          # at VOL ptr+8
VOL_HEIGHT_FMT = ">h"            # at VOL ptr+16
VOL_VCP_FMT = ">H"               # at VOL ptr+40
RAD_UNAMBIG_FMT = ">h"           # at RAD ptr+6
RAD_NYQ_FMT = ">h"               # at RAD ptr+16

MOMENT_NAMES = {"REF", "VEL", "SW", "ZDR", "PHI", "RHO", "CFP"}
CONST_NAMES = {"VOL", "ELV", "RAD"}

MSG1_FMT = ">IHhHHHhhHHHHHHHfHHHHH8s2s2s2s2hhhH32s"

_FNAME_RE = re.compile(r"^([A-Z]{4})(\d{8})_(\d{6})_")


def filename_parts(path: str):
    """Return (icao, date_str YYYYMMDD, time_str HHMMSS, utc datetime)."""
    m = _FNAME_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(f"cannot parse NEXRAD filename: {path}")
    icao, date_s, time_s = m.groups()
    utc = datetime.strptime(date_s + time_s, "%Y%m%d%H%M%S")
    return icao, date_s, time_s, utc


def _messages(buf: bytes) -> bytes:
    """Strip volume header + compression record; return the message buffer."""
    if buf[28:30] == b"BZ":
        # bz2 stream chain: each stream is followed by a 4-B control word.
        # (Old code reassigned `dec` before reading unused_data -> empty ->
        # only the first stream was ever decompressed.  2024 V06 raw files
        # exercise this path with ~55 streams.)
        rest = buf[28:]
        out = bytearray()
        while rest:
            dec = bz2.BZ2Decompressor()
            out += dec.decompress(rest)
            rest = dec.unused_data[4:] if dec.unused_data else b""
        return bytes(out[12:])  # first block includes the compression record
    marker = buf[28:30]
    if marker not in (b"\x00\x00", b"\t\x80"):
        raise ValueError(f"unknown compression marker {marker!r}")
    return buf[36:]


def _parse_moment_block(buf: bytes, ptr: int, end: int) -> dict | None:
    """Parse a GENERIC_DATA_BLOCK at absolute offset ptr; return physical values.

    `end` is the absolute offset one past the end of the message buffer; the
    gate array is clipped to the bytes actually available.
    """
    name = buf[ptr + 1 : ptr + 4].decode("ascii", "replace").strip()
    ngates, first, spacing, thresh, snr = struct.unpack_from(">HHhhh", buf, ptr + 8)
    word_size = buf[ptr + 19]
    scale, offset = struct.unpack_from(">ff", buf, ptr + 20)
    if word_size not in (8, 16):
        return {"name": name, "data": None, "note": f"word_size={word_size}"}
    wbytes = word_size // 8
    hdr = 28
    avail = max(0, end - (ptr + hdr))
    ng = min(ngates, avail // wbytes)
    if ng <= 0:
        return {"name": name, "data": None, "note": "no gates in buffer"}
    dt = ">u1" if word_size == 8 else ">u2"
    raw = np.frombuffer(buf[ptr + hdr : ptr + hdr + ng * wbytes], dtype=dt).copy()
    val = (raw.astype(np.float32) - np.float32(offset)) / np.float32(scale)
    val[raw < thresh] = np.nan  # below-threshold -> missing (pyart convention)
    return {
        "name": name,
        "ngates": ng,
        "first_gate": int(first),
        "gate_spacing": int(spacing),
        "thresh": int(thresh),
        "scale": float(scale),
        "offset": float(offset),
        "word_size": word_size,
        "raw": raw,
        "data": val,
    }


def _parse_const_block(buf: bytes, ptr: int, name: str) -> dict:
    if name == "VOL":
        lat, lon = struct.unpack_from(VOL_LAT_LON_FMT, buf, ptr + 8)
        height = struct.unpack_from(VOL_HEIGHT_FMT, buf, ptr + 16)[0]
        vcp = struct.unpack_from(VOL_VCP_FMT, buf, ptr + 40)[0]
        return {"lat": float(lat), "lon": float(lon), "height": int(height), "vcp": int(vcp)}
    if name == "ELV":
        atmos = struct.unpack_from(">h", buf, ptr + 6)[0]
        return {"atmos": int(atmos)}
    if name == "RAD":
        unambig = struct.unpack_from(RAD_UNAMBIG_FMT, buf, ptr + 6)[0]
        nyq = struct.unpack_from(RAD_NYQ_FMT, buf, ptr + 16)[0]
        return {"unambig_range": int(unambig), "nyquist_vel": int(nyq)}
    return {}


def _parse_msg31(buf: bytes, pos: int, mlen: int, vol: dict) -> None:
    base = pos + MSG_HEADER_SIZE
    collect_ms, collect_date, az_number = struct.unpack_from(">IHH", buf, base + 4)
    (azimuth,) = struct.unpack_from(">f", buf, base + 12)
    elevation_number = struct.unpack_from(">b", buf, base + 22)[0]
    (elevation,) = struct.unpack_from(">f", buf, base + 24)
    block_count, = struct.unpack_from(">H", buf, base + 30)

    blocks: dict[str, dict] = {}
    for i in range(min(10, block_count + 2)):  # tolerate 68-B and 72-B headers
        ptr, = struct.unpack_from(">i", buf, base + 32 + 4 * i)
        if not (0 < ptr < mlen - 28):
            continue
        name = buf[base + ptr + 1 : base + ptr + 4]
        if len(name) != 3 or not name.strip().isalpha():
            continue
        name = name.strip().decode("ascii")
        if name in CONST_NAMES:
            blocks[name] = _parse_const_block(buf, base + ptr, name)
        elif name in MOMENT_NAMES:
            b = _parse_moment_block(buf, base + ptr, base + mlen)
            if b is not None:
                blocks[name] = b

    if "VOL" in blocks and vol["lat"] is None:
        v = blocks.pop("VOL")
        vol.update(lat=v["lat"], lon=v["lon"], height=v["height"], vcp=v["vcp"])
    if "RAD" in blocks and vol.get("nyquist_vel") is None:
        r = blocks.pop("RAD")
        vol.update(unambig_range=r["unambig_range"], nyquist_vel=r["nyquist_vel"])

    utc = vol["_utc_base"] + timedelta(milliseconds=collect_ms)
    vol["radials"].append(
        {
            "azimuth": float(azimuth),
            "azimuth_number": int(az_number),
            "elevation_number": int(elevation_number),
            "elevation_angle": float(elevation),
            "collect_ms": int(collect_ms),
            "utc": utc,
            "moments": blocks,  # {"REF": {...}, "VEL": {...}, ...}
        }
    )


def _parse_msg1(buf: bytes, pos: int, vol: dict) -> None:
    base = pos + MSG_HEADER_SIZE
    f = struct.unpack_from(MSG1_FMT, buf, base)
    (
        collect_ms, collect_date, unambig_range, az_angle, az_number, radial_status,
        el_angle, el_number, sur_first, dop_first, sur_step, dop_step,
        sur_nbins, dop_nbins, cut_sector, calib_const, sur_ptr, vel_ptr,
        width_ptr, dop_res, vcp, s1, s2, s3, s4, nyq, atmos, threshold, spot_blank,
        s5,
    ) = f
    if vol.get("vcp") is None and vcp:
        vol["vcp"] = int(vcp)
        vol["unambig_range"] = int(unambig_range)
        vol["nyquist_vel"] = int(nyq)

    utc = vol["_utc_base"] + timedelta(milliseconds=collect_ms)
    moments: dict[str, dict] = {}
    if sur_ptr:
        raw = np.frombuffer(buf[base + sur_ptr : base + sur_ptr + sur_nbins], dtype=">u1").copy()
        val = (raw.astype(np.float32) - 66.0) / 2.0
        val[raw < threshold] = np.nan
        moments["REF"] = {
            "name": "REF", "ngates": sur_nbins, "first_gate": sur_first,
            "gate_spacing": sur_step, "thresh": threshold, "scale": 2.0,
            "offset": 66.0, "word_size": 8, "raw": raw, "data": val,
        }
    vscale = 1.0 if dop_res == 4 else 2.0
    for nm, ptr, nb in (("VEL", vel_ptr, dop_nbins), ("SW", width_ptr, dop_nbins)):
        if ptr:
            raw = np.frombuffer(buf[base + ptr : base + ptr + nb], dtype=">u1").copy()
            val = (raw.astype(np.float32) - 129.0) / vscale
            val[raw < threshold] = np.nan
            moments[nm] = {
                "name": nm, "ngates": nb,
                "first_gate": dop_first if dop_first <= 32767 else dop_first - 65536,
                "gate_spacing": dop_step, "thresh": threshold, "scale": vscale,
                "offset": 129.0, "word_size": 8, "raw": raw, "data": val,
            }
    vol["radials"].append(
        {
            "azimuth": az_angle / 10.0,
            "azimuth_number": az_number,
            "elevation_number": el_number,
            "elevation_angle": el_angle / 10.0,
            "collect_ms": collect_ms,
            "utc": utc,
            "moments": moments,
        }
    )


def parse_volume(path: str) -> dict:
    """Parse one NEXRAD Level-II file into a volume dict.

    Returns dict with keys: icao, file, path, utc (volume time), lat, lon,
    height, vcp, unambig_range, nyquist_vel, radials (list of radial dicts,
    chronological by construction).  Radial['moments']['REF']['data'] is a
    float32 dBZ array with NaN for below-threshold/missing gates.
    """
    with open(path, "rb") as fh:
        magic = fh.read(2)
        fh.seek(0)
        # 2024 V06 archive objects are extensionless and UNCOMPRESSED;
        # older V03 files are gzip regardless. Detect by magic bytes.
        buf = gzip.GzipFile(fileobj=fh).read() if magic == b"\x1f\x8b" else fh.read()
    tape, ext, vdate, vtime, icao = struct.unpack_from(">9s3sII4s", buf, 0)
    icao_s = icao.decode("ascii", "replace").strip("\x00 ")
    _, _, _, utc_base = filename_parts(path)
    vol = {
        "icao": icao_s,
        "file": os.path.basename(path),
        "path": path,
        "tape": tape.decode("ascii", "replace").strip("\x00 "),
        "utc": utc_base,
        "_utc_base": utc_base,
        "lat": None,
        "lon": None,
        "height": None,
        "vcp": None,
        "unambig_range": None,
        "nyquist_vel": None,
        "radials": [],
        "n_records": 0,
        "msg_types": {},
    }
    msgs = _messages(buf)
    n = len(msgs)
    pos = 0
    while pos + MSG_HEADER_SIZE <= n:
        size, channels, typ, seq_id, mdate, ms, segs, segn = struct.unpack_from(
            MSG_HEADER_FMT, msgs, pos
        )
        vol["n_records"] += 1
        vol["msg_types"][typ] = vol["msg_types"].get(typ, 0) + 1
        if typ == 31:
            mlen = size * 2 - 4
            if mlen <= 0:
                pos += RECORD_SIZE
                continue
            if pos + MSG_HEADER_SIZE + mlen > n:
                # Truncated final record: some archived files end a few bytes
                # short (observed: KOHX 2011 files end 12 B short).  Recover
                # the radial with the available bytes when it is plausible.
                avail = n - pos - MSG_HEADER_SIZE
                if avail < 512:
                    break
                vol["truncated_tail"] = vol.get("truncated_tail", 0) + 1
                _parse_msg31(msgs, pos, avail, vol)
                pos = n
                continue
            _parse_msg31(msgs, pos, mlen, vol)
            pos += MSG_HEADER_SIZE + mlen
        elif typ == 1:
            _parse_msg1(msgs, pos, vol)
            pos += RECORD_SIZE
        else:
            pos += RECORD_SIZE
    vol.pop("_utc_base")
    return vol


def lowest_sweep(vol: dict, moment: str = "REF"):
    """Return (elevation_number, [radials]) for the lowest sweep with `moment`.

    Raises ValueError if no radial carries the moment.
    """
    by_el: dict[int, list] = {}
    for r in vol["radials"]:
        if moment in r["moments"] and r["moments"][moment].get("data") is not None:
            by_el.setdefault(r["elevation_number"], []).append(r)
    if not by_el:
        raise ValueError(f"volume has no '{moment}' data")
    el = min(by_el)
    return el, by_el[el]


# --------------------------------------------------------------------------
# Self-test: run against the archived KOHX probe volume.
# --------------------------------------------------------------------------
if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    probe = os.path.join(
        here, "..", "store", "radar", "KOHX", "KOHX20110427_000121_V03.gz"
    )
    probe = os.path.normpath(probe)
    print("parsing", probe)
    vol = parse_volume(probe)
    print("icao:", vol["icao"], "| utc:", vol["utc"], "| records:", vol["n_records"])
    print("msg types:", vol["msg_types"])
    print("lat/lon/height/vcp:", vol["lat"], vol["lon"], vol["height"], vol["vcp"])
    print("nyquist/unambig:", vol["nyquist_vel"], vol["unambig_range"])
    print("n radials:", len(vol["radials"]))

    els = sorted({r["elevation_number"] for r in vol["radials"]})
    assert vol["icao"] == "KOHX"
    assert len(vol["radials"]) == 5400, len(vol["radials"])
    assert els == list(range(1, 12)), els
    assert -95 < vol["lon"] < -80 and 28 < vol["lat"] < 40, (vol["lat"], vol["lon"])

    el, radials = lowest_sweep(vol)
    assert el == 1 and len(radials) == 720, (el, len(radials))
    ref = radials[0]["moments"]["REF"]
    print("REF meta:", {k: ref[k] for k in
          ("ngates", "first_gate", "gate_spacing", "thresh", "scale", "offset", "word_size")})
    assert ref["scale"] == 2.0 and ref["offset"] == 66.0
    assert ref["ngates"] == 1832 and ref["first_gate"] == 2125 and ref["gate_spacing"] == 250
    assert ref["word_size"] == 8 and len(ref["data"]) == 1832

    # dBZ sanity over the whole lowest sweep
    vals = np.concatenate([r["moments"]["REF"]["data"] for r in radials])
    finite = vals[np.isfinite(vals)]
    print(f"sweep dBZ: n={len(vals)} finite={len(finite)} "
          f"min={finite.min():.1f} median={np.median(finite):.1f} max={finite.max():.1f} "
          f"frac>=35dBZ={(finite >= 35).mean():.4f}")
    assert finite.max() < 80 and finite.min() > -35
    # azimuths must span a full circle, monotonic within the sweep
    azs = np.array([r["azimuth"] for r in radials])
    assert azs.min() >= -0.01 and azs.max() <= 360.01
    assert np.all(np.diff(azs) > 0) or np.sum(np.diff(azs) < 0) <= 2

    print("\nALL SELF-TEST CHECKS PASSED")