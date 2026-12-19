"""Velocity-aware storm-core tracking: Hungarian assignment + IoU + split/merge.

Replaces the greedy nearest-centroid association in full_event_gpu.py (kept as
the comparison baseline). Improvements targeted at the Phase-1D fragmentation
finding (3963 tracks over 8301 detections, mean track ~2 scans):

  1. Constant-velocity prediction: each track extrapolates its position using
     an EMA-smoothed velocity, so links follow storm motion instead of
     chaining to whatever cell happens to be nearest.
  2. IoU-augmented cost: assignment cost = normalized centroid distance to
     the *predicted* position + (1 - IoU) of the core footprints, so overlapping
     cells in dense multicell/linear regimes are matched to the right parent.
  3. Global optimum: scipy.optimize.linear_sum_assignment instead of greedy
     per-detection matching (no first-come-first-served hijacking).
  4. Explicit split handling: an unmatched detection within SPLIT_KM of an
     active track's predicted position spawns a CHILD track (inherit velocity)
     instead of starting an unrelated new track — models multicell splitting.
  5. Explicit merge handling: matched detections from different tracks that
     overlap (IoU >= MERGE_IOU) are unioned into one surviving track.
  6. Coasting: a track survives up to COAST scans without a detection before
     terminating (radar-volume gaps / brief occlusions).

Public API:
    track_hungarian(preds_per_vol, utc_per_vol) -> dict of statistics
Detections per volume are (kx_km, ky_km, area_cells, boolean mask).

Self-test: python tracking.py  (synthetic split/merge/occlusion scenarios)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

GATE_KM = 15.0        # max distance from track PREDICTED position to link
SPLIT_KM = 12.0       # unmatched detection this close to a track -> child (split)
MERGE_IOU = 0.5       # matched cores overlapping this much -> merge tracks
COAST = 2             # scans a track may miss before terminating
MIN_CORE_CELLS = 4    # blob size kept as a detection (km^2, 1-km cells)
HALF_CELLS = 230.0    # grid half-width in km (461 * 1 km)
W_IOU = 0.5           # weight of the IoU term vs the distance term
VEL_EMA = 0.5         # velocity smoothing factor (new = f*measured + (1-f)*old)
BIG = 1.0e6


def detections(pred):
    """Core blobs of a predicted mask: (kx, ky, area, mask). Grid: row 0 = north."""
    lab, n = ndimage.label(pred, structure=np.ones((3, 3), dtype=bool))
    out = []
    if n == 0:
        return out
    sizes = np.bincount(lab.ravel())
    for i in range(1, n + 1):
        if sizes[i] < MIN_CORE_CELLS:
            continue
        m = lab == i
        ys, xs = np.nonzero(m)
        kx = float(xs.mean() - HALF_CELLS)
        ky = float(HALF_CELLS - ys.mean())
        out.append((kx, ky, int(sizes[i]), m))
    return out


def _iou(a, b):
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return float(inter / (np.logical_or(a, b).sum()))


def _bb(m):
    """Bounding box (r0, r1, c0, c1) of a mask, for cheap IoU prefiltering."""
    ys, xs = np.nonzero(m)
    return (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))


def _bb_hit(a, b):
    return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])


def _point_in(kx, ky, mask):
    """Is a km-grid position inside a core mask? (row 0 = north, col 0 = west)"""
    col = int(round(kx + HALF_CELLS))
    row = int(round(HALF_CELLS - ky))
    if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]:
        return bool(mask[row, col])
    return False


class _Track:
    __slots__ = ("kx", "ky", "vx", "vy", "birth", "last", "length",
                 "coast", "alive", "merged_into", "n_splits", "last_mask",
                 "last_bb", "pts", "ts")

    def __init__(self, kx, ky, vx, vy, t, mask=None):
        self.kx, self.ky = kx, ky
        self.vx, self.vy = vx, vy      # km per minute
        self.birth = self.last = t
        self.length = 1
        self.coast = 0
        self.alive = True
        self.merged_into = None
        self.n_splits = 0
        self.last_mask = mask          # footprint of the most recent detection
        self.last_bb = _bb(mask) if mask is not None else None
        self.pts = [(kx, ky)]          # centroid history (km grid)
        self.ts = [t]                  # scan index per centroid (coast gaps!)

    def predict(self, dt_min):
        return self.kx + self.vx * dt_min, self.ky + self.vy * dt_min


def track_hungarian(preds_per_vol, utc_per_vol, return_geometry=False):
    """Track storm cores across consecutive volumes. Returns statistics dict.

    With return_geometry=True the result also carries per-track centroid
    histories under result["geometry"] (list of {birth, last, pts, ts};
    ts[i] is the scan index of pts[i] — not contiguous across coasting).
    """
    dets = [detections(p) for p in preds_per_vol]
    det_bb = [[_bb(d[3]) for d in vol] for vol in dets]   # IoU prefilter boxes
    tracks: list[_Track] = []
    finished: list[_Track] = []
    n_splits = n_merges = 0
    links = []          # (track_length_at_end, displacement_km, dt_min)
    det_total = sum(len(d) for d in dets)
    det_tracked = 0

    for t in range(1, len(preds_per_vol)):
        dt_min = (utc_per_vol[t] - utc_per_vol[t - 1]).total_seconds() / 60.0
        dt_min = max(dt_min, 1e-6)
        cur = dets[t]

        # ---- 1. predict positions, build cost matrix, Hungarian assignment ----
        pred_pos = [tr.predict(dt_min) for tr in tracks]
        n_t, n_d = len(tracks), len(cur)
        if n_t and n_d:
            cost = np.full((n_t, n_d), BIG)
            for i, (px, py) in enumerate(pred_pos):
                last_m, last_bb = tracks[i].last_mask, tracks[i].last_bb
                for j, (kx, ky, _sz, m) in enumerate(cur):
                    d = float(np.hypot(kx - px, ky - py))
                    if d > GATE_KM:
                        continue
                    # IoU against the track's previous footprint when available
                    # (bbox-prefiltered); otherwise pure distance gating.
                    iou = 0.0
                    if last_m is not None and _bb_hit(last_bb, det_bb[t][j]):
                        iou = _iou(last_m, m)
                    cost[i, j] = d / GATE_KM + W_IOU * (1.0 - iou)
            rows, cols = linear_sum_assignment(cost)
            matched = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < BIG]
        else:
            matched = []
        matched_t = {i for i, _ in matched}
        matched_d = {j for _, j in matched}

        # ---- 2. update matched tracks; velocity-consistent linking ----
        new_tracks = []
        for i, tr in enumerate(tracks):
            if i in matched_t:
                j = next(j for k, j in matched if k == i)
                kx, ky, _sz, _m = cur[j]
                vel_x = (kx - tr.kx) / dt_min
                vel_y = (ky - tr.ky) / dt_min
                tr.vx = VEL_EMA * vel_x + (1 - VEL_EMA) * tr.vx
                tr.vy = VEL_EMA * vel_y + (1 - VEL_EMA) * tr.vy
                links.append((tr.length + 1, float(np.hypot(kx - tr.kx, ky - tr.ky)), dt_min))
                det_tracked += 1
                tr.kx, tr.ky = kx, ky
                tr.last_mask = _m
                tr.last_bb = det_bb[t][j]
                tr.last = t
                tr.length += 1
                tr.coast = 0
                tr.pts.append((kx, ky))
                tr.ts.append(t)
                new_tracks.append(tr)
            else:
                tr.coast += 1
                if tr.coast > COAST:
                    tr.alive = False
                    finished.append(tr)
                else:
                    new_tracks.append(tr)

        # ---- 3. merge handling (union-find over two edge types) ----
        #  Edge A (many-to-one): an unmatched track whose PREDICTED position is
        #    absorbed into a matched detection (falls inside its mask, or its
        #    previous footprint overlaps >= MERGE_IOU). Two cores fusing into
        #    one connected blob yields ONE detection for TWO tracks; IoU alone
        #    misses this because both footprints predate the fuse.
        #  Edge B (one-to-many inverse): two matched detections overlapping each
        #    other (>= MERGE_IOU) belong to different tracks -> same cell.
        owner_of = {j: i for i, j in matched}
        uf = list(range(len(tracks)))

        def find(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        for i, tr in enumerate(tracks):
            if i in matched_t or not tr.alive:
                continue
            px, py = tr.predict(dt_min)
            for j in sorted(matched_d):
                kx, ky, _sz, m = cur[j]
                if float(np.hypot(kx - px, ky - py)) >= GATE_KM:
                    continue
                absorbed = _point_in(px, py, m) or (
                    tr.last_mask is not None
                    and _iou(tr.last_mask, m) >= MERGE_IOU)
                if absorbed:
                    ra, rb = find(i), find(owner_of[j])
                    if ra != rb:
                        uf[ra] = rb
                    break
        for a in range(len(matched)):
            for b in range(a + 1, len(matched)):
                ia, ja = matched[a]
                ib, jb = matched[b]
                if not _bb_hit(det_bb[t][ja], det_bb[t][jb]):
                    continue
                if _iou(cur[ja][3], cur[jb][3]) >= MERGE_IOU:
                    ra, rb = find(ia), find(ib)
                    if ra != rb:
                        uf[ra] = rb
        groups: dict[int, list[int]] = {}
        for i in range(len(tracks)):
            groups.setdefault(find(i), []).append(i)
        merged_away = set()   # ids of tracks folded into an older survivor
        for _root, members in groups.items():
            if len(members) < 2:
                continue
            n_merges += 1
            # keep the oldest track; fold the others into it
            keep = max(members, key=lambda i: tracks[i].birth)
            keep_tr = tracks[keep]
            for i in members:
                if i == keep:
                    continue
                tr = tracks[i]
                tr.alive = False
                tr.merged_into = keep_tr
                finished.append(tr)
                merged_away.add(id(tr))
        # rebuild the active set: alive, not merged away, not expired
        new_tracks = [tr for tr in tracks
                      if tr.alive and id(tr) not in merged_away
                      and (tr.last == t or tr.coast <= COAST)]

        # ---- 4. split handling: unmatched detections near a track -> children ----
        for j, (kx, ky, _sz, _m) in enumerate(cur):
            if j in matched_d:
                continue
            best, bestd = None, SPLIT_KM
            for tr in new_tracks:
                if not tr.alive or tr.length < 2:
                    continue
                px, py = tr.predict(dt_min)
                d = float(np.hypot(kx - px, ky - py))
                if d < bestd:
                    best, bestd = tr, d
            if best is not None:
                child = _Track(kx, ky, best.vx, best.vy, t, mask=_m)
                best.n_splits += 1
                n_splits += 1
                det_tracked += 1
                new_tracks.append(child)
            else:
                nt = _Track(kx, ky, 0.0, 0.0, t, mask=_m)
                new_tracks.append(nt)
        tracks = new_tracks

    all_tracks = finished + [tr for tr in tracks if tr.alive]
    lengths = sorted([tr.length for tr in all_tracks], reverse=True)
    n_fin = len(finished)
    result = {
        "tracker": "hungarian_iou_splitmerge",
        "params": {"gate_km": GATE_KM, "split_km": SPLIT_KM, "merge_iou": MERGE_IOU,
                   "coast": COAST, "w_iou": W_IOU, "vel_ema": VEL_EMA},
        "n_detections": det_total,
        "n_tracks": len(all_tracks),
        "track_stops": n_fin,
        "track_merges": n_merges,
        "track_splits_spawned": n_splits,
        "track_length_hist": {str(k): lengths.count(k) for k in sorted(set(lengths), reverse=True)},
        "longest_track_scans": lengths[0] if lengths else 0,
        "mean_track_length": round(float(np.mean(lengths)), 2) if lengths else None,
        "tracks_ge_5_scans": sum(1 for L in lengths if L >= 5),
        "tracks_ge_10_scans": sum(1 for L in lengths if L >= 10),
        "tracks_ge_20_scans": sum(1 for L in lengths if L >= 20),
        "detections_in_tracks_ge5": sum(L for L in lengths if L >= 5),
        "frac_detections_in_tracks_ge5": round(sum(L for L in lengths if L >= 5) / det_total, 3),
        "frac_detections_tracked": round(det_tracked / det_total, 3) if det_total else None,
        "mean_link_displacement_km": round(float(np.mean([l[1] for l in links])), 3) if links else None,
        "median_link_displacement_km": round(float(np.median([l[1] for l in links])), 3) if links else None,
        "max_link_displacement_km": round(float(np.max([l[1] for l in links])), 3) if links else None,
        "links_gt_20km": sum(1 for l in links if l[1] > 20.0),
    }
    # motion speed of long-track links (km/h)
    long_links = [l[1] / l[2] * 60.0 for l in links if l[0] >= 10]
    if long_links:
        result["long_track_motion_kmh"] = {
            "median": round(float(np.median(long_links)), 1),
            "p10": round(float(np.percentile(long_links, 10)), 1),
            "p90": round(float(np.percentile(long_links, 90)), 1),
        }
    if return_geometry:
        result["geometry"] = [{"birth": tr.birth, "last": tr.last,
                               "pts": tr.pts, "ts": tr.ts} for tr in all_tracks]
    return result


# ---------------------------------------------------------------- self-test
def _selftest():
    """Synthetic scenarios: steady cell, split, merge, occlusion."""
    def blank():
        return np.zeros((461, 461), dtype=np.uint8)

    def put(mask, cx, cy, r=3):
        yy, xx = np.ogrid[:461, :461]
        mask[((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r] = 1
        return mask

    def mk(x_km, y_km):
        return (int(x_km + HALF_CELLS), int(HALF_CELLS - y_km))

    from datetime import datetime, timedelta
    t0 = datetime(2024, 5, 21, 0, 0, 0)
    utcs = [t0 + timedelta(minutes=4 * i) for i in range(12)]

    # scenario A: one cell moving NE at ~10 km/h -> must stay ONE track
    preds = []
    x, y = -100.0, -50.0
    for i in range(12):
        m = blank()
        put(m, *mk(x, y))
        preds.append(m)
        x += 10.0 * 4 / 60.0
        y += 10.0 * 4 / 60.0
    r = track_hungarian(preds, utcs)
    assert r["n_tracks"] == 1, f"A: steady cell gave {r['n_tracks']} tracks"
    assert r["longest_track_scans"] == 11, "A: length"  # 12 volumes -> t=1..11

    # scenario B: split at t=6 -> one parent + one child, NOT a new unrelated track
    preds = []
    x, y = -100.0, -50.0
    for i in range(12):
        m = blank()
        put(m, *mk(x, y))
        if i >= 6:
            put(m, *mk(x + 8.0, y + 4.0))    # daughter cell ~9 km ahead (inside SPLIT_KM)
        preds.append(m)
        x += 0.7
        y += 0.5
    r = track_hungarian(preds, utcs)
    assert r["track_splits_spawned"] >= 1, f"B: no split spawned ({r})"
    assert r["n_tracks"] <= 2, f"B: split produced {r['n_tracks']} tracks"

    # scenario C: two cells converge and overlap -> merge, not 2 independent tracks
    preds = []
    for i in range(12):
        m = blank()
        sep = 40.0 - i * 4.0          # closing
        put(m, *mk(-60.0 - sep / 2, 0.0))
        put(m, *mk(-60.0 + sep / 2, 0.0))
        preds.append(m)
    r = track_hungarian(preds, utcs)
    assert r["track_merges"] >= 1 or r["n_tracks"] == 1, f"C: no merge ({r})"

    # scenario D: 2-scan occlusion -> track survives via coasting
    preds = []
    x = -100.0
    for i in range(12):
        m = blank()
        if i not in (5, 6):
            put(m, *mk(x, -30.0))
        preds.append(m)
        x += 0.7
    r = track_hungarian(preds, utcs)
    assert r["n_tracks"] == 1, f"D: occlusion broke track ({r['n_tracks']})"
    print("tracking self-test: PASS (steady/split/merge/occlusion)")


if __name__ == "__main__":
    _selftest()