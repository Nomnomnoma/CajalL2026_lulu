"""Mark one polygon per animal by hand; re-mark only when the camera has moved.

    python annotate.py                          # mark the polygons by hand on every video (fast, default)
    python annotate.py --scan                   # automatic mode below: asks only where the camera moved
    python annotate.py --animals A1 A2 A3 A4    # names, clicked in this order (default: animal1, animal2...)
    python annotate.py --floor                  # (re)mark the floor width, also for videos already annotated
    python annotate.py --floor-only             # only measure the floor width of the first video, save nothing
    python annotate.py --redo                   # ignore saved ROIs and annotate everything again
    python annotate.py --rec millipede detailed_1 --view bottom   # another recording / the bottom camera (rois_bottom.json)
    python annotate.py --rec cockroach cajal_4             # any recording of sessions.csv: <recording>_<animal>

Default (manual): each video's first frame is shown once and you mark one polygon per animal.
Press A to keep the previous video's polygons (grey) when the camera has not moved.
Videos already in rois.json are skipped unless --redo.

Floor width (sets the scale, the reference is the width marked in the baseline of the species): click the left and the right edge of one box
FLOOR (not the top rim). Asked on the first new video, then reused for the next ones; S = no scaling.
Run with --floor when the camera distance or zoom changed between videos (ENTER = keep the previous width).

With --scan:
1. Each video is scanned for camera moves (camera.py, ~5 min per 12 h video, cached).
   A move splits the video into segments.
2. For every segment whose view differs from the previous segment (first one, or after a camera
   move / between recordings with a moved camera), a window shows the segment's first frame:
     left-click  add a corner          right-click  undo last corner
     ENTER       finish this animal    S            skip this animal (not visible)
     ENTER with no corners clicked: keep this animal's previous (grey) polygon
     A           keep all previous (grey) polygons for this video/segment
     ESC         quit (videos finished so far stay saved)
   The previous polygons are drawn in grey as a guide.
3. Segments with the same view as the previous one reuse its polygons automatically.

Saved to analysis/rois.json (bottom view: rois_bottom.json):
  {video: [{"start_s": .., "end_s": .., "rois": {name: [[x, y], ...]}}, ...]}   (960x540 px)
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

import camera
import config as C
from video_io import duration, iter_frames, videos

def scan_cached(video):
    """Camera-move times (s) and video length (s), cached as csv."""
    scan_dir = C.OUT_DIR / "camera_scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    f = scan_dir / f"{video.stem}.csv"
    if f.exists():
        d = pd.read_csv(f)
    else:
        print(f"scanning {video.name} for camera moves (~5 min)...", flush=True)
        rows, moves = camera.scan(video)
        d = pd.DataFrame(rows, columns=["t_s", "shift_px", "edge_corr"])
        d["move"] = d["t_s"].isin(moves)
        d.to_csv(f, index=False)
    return d.loc[d["move"], "t_s"].tolist(), float(d["t_s"].max() + camera.SCAN_EVERY_S)


def frame_at(video, t_s):
    return next(f for _, f in iter_frames(video, fps=1, start_seconds=t_s or None, max_seconds=1))


def click_polygons(img, names, guide=None, title=""):
    rois, pts = {}, []
    win = "annotate: L-click corner | R-click undo | ENTER done | S skip | ESC quit"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, img.shape[1] * 3 // 2, img.shape[0] * 3 // 2)
    cv2.setMouseCallback(win, on_mouse)
    for n in names:
        pts.clear()
        while True:
            v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for g in (guide or {}).values():
                cv2.polylines(v, [np.asarray(g, np.int32)], True, (150, 150, 150), 1)
            for p in rois.values():
                cv2.polylines(v, [np.asarray(p, np.int32)], True, (0, 255, 0), 1)
            if pts:
                cv2.polylines(v, [np.asarray(pts, np.int32)], len(pts) > 2, (0, 0, 255), 1)
            cv2.putText(v, f"{title}   animal: {n}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imshow(win, v)
            k = cv2.waitKey(20) & 0xFF
            if k == 27:
                cv2.destroyAllWindows()
                raise SystemExit("aborted, nothing saved")
            if k in (ord("s"), ord("S")):
                break
            if k in (ord("a"), ord("A")) and guide:
                cv2.destroyAllWindows()
                return dict(guide)
            if k in (10, 13) and len(pts) >= 3:
                rois[n] = [list(map(int, p)) for p in pts]
                break
            if k in (10, 13) and not pts and guide and n in guide:
                rois[n] = guide[n]              # ENTER with no corners: keep this animal's grey polygon
                break
    cv2.destroyAllWindows()
    return rois


def click_floor(img, prev=None, title=""):
    """Width (px, 960-px frame) between two clicks on the floor's left and right edges. None if skipped."""
    pts, win = [], "floor width: click LEFT and RIGHT edge of one box floor | R-click undo | ENTER done | S skip | ESC quit"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append([x, y])
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, img.shape[1] * 3 // 2, img.shape[0] * 3 // 2)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for p in pts:
                cv2.circle(v, tuple(p), 3, (0, 0, 255), -1)
            width = float(np.hypot(*np.subtract(pts[1], pts[0]))) if len(pts) == 2 else 0.0
            if width:
                cv2.line(v, tuple(pts[0]), tuple(pts[1]), (0, 0, 255), 1)
            txt = f"{title}  floor width: " + (f"{width:.0f} px" if width else "click 2 points")
            cv2.putText(v, txt + (f"  (ENTER = keep {prev:.0f})" if prev else ""), (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imshow(win, v)
            k = cv2.waitKey(20) & 0xFF
            if k == 27:
                raise SystemExit("aborted; videos finished so far stay saved")
            if k in (ord("s"), ord("S")):
                return None
            if k in (10, 13) and width >= 10:
                return round(width, 1)
            if k in (10, 13) and not pts and prev:
                return prev
    finally:
        cv2.destroyAllWindows()


def overlay(img, rois, path):
    v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for n, p in rois.items():
        p = np.asarray(p, np.int32)
        cv2.polylines(v, [p], True, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(v, n, tuple(int(c) for c in p.min(0) + [3, 14]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.imwrite(str(path), v)


def main(argv=None):
    """argv: list of options, e.g. main(["--floor"]); None = the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--animals", nargs="+")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--scan", action="store_true", help="detect camera moves automatically (slow)")
    ap.add_argument("--floor", action="store_true", help="(re)mark the floor width on every video")
    ap.add_argument("--floor-only", action="store_true", help="print the floor width of the first video and stop")
    ap.add_argument("--rec", nargs=2, metavar=("SPECIES", "RECORDING"), help="e.g. millipede detailed_1 (default: config.py)")
    ap.add_argument("--view", choices=["top", "bottom"], help="default: config.py VIEW")
    a = ap.parse_args(argv)
    C.use(*(a.rec or (None, None)), a.view)
    print(f"{C.SPECIES} {C.RECORDING_KEY}, {C.VIEW} view: {len(videos())} videos in {C.DATA_DIR}; ROIs -> {C.ROI_FILE.name}")
    if a.floor_only:
        v = videos()[0]
        width = click_floor(frame_at(v, 0), title=v.stem[:30])
        print(f"{v.name}: floor width = {width} px (not saved; baseline reference: {C.ref_floor_px()} px)")
        return
    if a.scan and a.floor:
        ap.error("--floor works in manual mode only (without --scan)")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = {} if a.redo or not C.ROI_FILE.exists() else json.loads(C.ROI_FILE.read_text())
    if not a.scan:
        manual(saved, a.animals, a.floor)
        return
    prev_rois, prev_edges = None, None
    for v in videos():
        moves, dur = scan_cached(v)
        bounds = [0.0] + [float(t) for t in moves] + [dur]
        segs = []
        for k, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
            img = frame_at(v, s)
            e_now = camera.edges(cv2.resize(img, (camera.SCAN_W, camera.SCAN_H)))
            done = next((g for g in saved.get(v.name, []) if abs(g["start_s"] - s) < 1), None)
            same = prev_edges is not None and camera.same_view(prev_edges, e_now)[0]
            if done:
                rois = done["rois"]
            elif same:
                rois = prev_rois
                print(f"{v.name} [{s / 3600:.2f}-{e / 3600:.2f} h]: same view as before -> polygons reused")
            else:
                names = a.animals or (list(prev_rois) if prev_rois else [f"animal{i + 1}" for i in range(4)])
                why = "first segment" if prev_edges is None else "camera moved"
                print(f"{v.name} [{s / 3600:.2f}-{e / 3600:.2f} h]: {why} -> please annotate {names}")
                rois = click_polygons(img, names, guide=prev_rois, title=f"{v.stem[:30]} @ {s / 3600:.2f} h")
            segs.append({"start_s": s, "end_s": e, "rois": rois})
            overlay(img, rois, C.OUT_DIR / f"rois_{v.stem}_seg{k}.png")
            prev_rois, prev_edges = rois, e_now
        saved[v.name] = segs
        C.ROI_FILE.write_text(json.dumps(saved, indent=1))   # save after each video
    print(f"saved -> {C.ROI_FILE}; overlays rois_*.png in {C.OUT_DIR}")


def manual(saved, animals, ask_floor=False):
    """One segment per video (whole video), polygons marked by hand on its first frame."""
    vids = videos()
    prev_rois, floor, asked = None, None, False
    for j, v in enumerate(vids, 1):
        if saved.get(v.name):
            prev_rois = saved[v.name][-1]["rois"] or prev_rois
            floor = saved[v.name][-1].get("floor_width") or floor
            if ask_floor:
                print(f"[{j}/{len(vids)}] {v.name}: mark the floor width")
                floor = click_floor(frame_at(v, 0), floor, f"[{j}/{len(vids)}]")
                for g in saved[v.name]:
                    g["floor_width"] = floor
                C.ROI_FILE.write_text(json.dumps(saved, indent=1))
            print(f"[{j}/{len(vids)}] {v.name}: already annotated, skipped")
            continue
        img = frame_at(v, 0)
        names = animals or (list(prev_rois) if prev_rois else [f"animal{i + 1}" for i in range(4)])
        print(f"[{j}/{len(vids)}] {v.name}: please annotate {names} (A = keep previous polygons)")
        if ask_floor or (floor is None and not asked):
            floor, asked = click_floor(img, floor, f"[{j}/{len(vids)}]"), True
        rois = click_polygons(img, names, guide=prev_rois, title=f"[{j}/{len(vids)}] {v.stem[:30]}")
        saved[v.name] = [{"start_s": 0.0, "end_s": duration(v), "rois": rois, "floor_width": floor}]
        overlay(img, rois, C.OUT_DIR / f"rois_{v.stem}_seg0.png")
        C.ROI_FILE.write_text(json.dumps(saved, indent=1))   # save after each video
        prev_rois = rois
    print(f"saved -> {C.ROI_FILE}; overlays rois_*.png in {C.OUT_DIR}")


if __name__ == "__main__":
    main()                  # or main(["--floor"]): only mark the floor width of videos that already have polygons
