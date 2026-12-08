"""Helpers of 01_pipeline.ipynb: check the inputs of one recording and run annotate / measure / export on it.

    import pipeline as P
    P.setup(ROOT, "cockroach", "cajal_4")    # which recording; also passes ROOT to the scripts run below
    P.check()                                # what is there and what is missing, step by step
    P.run("annotate.py")                     # = python src/extraction/annotate.py --rec cockroach cajal_4 --view bottom
    P.run("measure.py", "--test", "600")     # extra options after the script name
    print(P.command("measure.py"))           # the same as a PowerShell command, to run in a terminal instead
    P.exported()                             # the files export.py wrote for this recording
    P.set_session("cockroach", "cajal_4", min_px=80)   # write values into sessions.csv (calibration / posture)

Nothing here measures anything itself: the scripts do the work, as from the command line.
"""
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
SEL = {}            # the recording chosen with setup(): species, recording, view


def setup(root, species, recording, view=None):
    """Choose the recording. view None = its main camera (top; bottom where there is only that one)."""
    os.environ["ACTIVITY_ROOT"] = str(root)          # read by config.py, here and in the scripts run below
    import config as C
    if C.ROOT != Path(root):
        importlib.reload(C)
    C.folder(species, recording)                     # clear error if it is not in sessions.csv
    view = view or C.main_view(species, recording)
    C.use(species, recording, view)
    SEL.update(species=species, recording=recording, view=view)
    print(f"{species} {recording}, {view} camera: {C.DATA_DIR}")


def _ok(flag, text):
    print(("  OK   " if flag is True else "  --   " if flag is None else "  !!   ") + text)


def _csv(name):
    import config as C
    p = REPO / name
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, sep=C.csv_sep(p), encoding="utf-8-sig", dtype=str, keep_default_na=False)


def check():
    """Every input and output of the chosen recording: OK = there, !! = missing (needed), -- = optional / not yet."""
    import config as C
    import export
    import video_io
    sp, rec, view = SEL["species"], SEL["recording"], SEL["view"]
    row = C.SESSIONS[sp, rec]

    print("0. Inputs")
    _ok(True, f"sessions.csv: folder '{row['folder']}', top videos '{row['top_glob']}', bottom videos "
              f"'{row['bottom_glob']}', cutoff {row['diff_threshold'] or C.DIFF_THRESHOLD} (grey levels)"
              + (f"; notes: {row['notes']}" if row["notes"] else ""))
    mp, hp = C.rule_px(sp, rec)
    own = (row.get("min_px") or "").strip() or (row.get("head_px") or "").strip()
    _ok(None, f"movement rule: moving >= {mp} px for {C.MIN_MOVE_S:g} s, head >= {hp} px "
              + ("(own values, sessions.csv)" if own else "(defaults of config.py; 03_calibration.ipynb for a new setup)"))
    if not C.DATA_DIR.exists():
        _ok(False, f"folder not found: {C.DATA_DIR} (ROOT or the folder column of sessions.csv)")
        return
    vids = sorted(C.DATA_DIR.glob(C.VIDEO_GLOB))
    _ok(bool(vids) or False, f"{len(vids)} videos matching {C.VIDEO_GLOB}")
    if not vids:
        return
    no_txt = [v.name for v in vids if not video_io.timers_path(v).exists()]
    _ok(not no_txt or False, f"Timers.txt for {len(vids) - len(no_txt)} of {len(vids)} videos"
        + (f" (missing: times estimated from the file name for {', '.join(no_txt)})" if no_txt else ""))
    shifted = [v.name for v in vids if video_io.clock_shift(v)]
    _ok(None, f"clock_corrections.csv: {len(shifted)} videos shifted" + (f" ({', '.join(shifted)})" if shifted else ""))
    first = min(re.search(r"\d{4}-\d{2}-\d{2}", v.name).group() for v in vids if re.search(r"\d{4}-\d{2}-\d{2}", v.name))
    sched = min(d for d, _, _ in C.LIGHT_SCHEDULE)
    _ok(first >= sched or False, f"LIGHT_SCHEDULE (config.py) starts {sched}; first video {first}")
    animals = _csv("animals.csv")
    animals = animals[(animals["species"] == sp) & (animals["recording"] == rec)] if len(animals) else animals
    _ok(bool(len(animals)) or False, f"animals.csv: {len(animals)} rows"
        + (": " + ", ".join(f"{r.roi} = {r.animal}" + (f" ({r.box})" if r.box else "") for r in animals.itertuples())
           if len(animals) else " (needed before export)"))
    excl = _csv("exclusions.csv")
    n_ex = int(((excl["species"] == sp) & (excl["recording"] == rec)).sum()) if len(excl) else 0
    _ok(None, f"exclusions.csv: {n_ex} periods blanked")
    if sp == "millipede":
        import posture
        proj = posture.PROJECT.get((sp, rec))
        there = proj is not None and (C.DATA_DIR / proj).exists()
        _ok(True if there else (False if proj else None), f"curl classifier project (sessions.csv curl_project): "
            + (f"{proj}" + ("" if there else " - not found") if proj
               else "none: no posture in the export (02_posture.ipynb makes one)"))

    print("1. Annotate")
    rois = {}
    if C.ROI_FILE.exists():
        import json
        rois = json.loads(C.ROI_FILE.read_text())
    done = [v for v in vids if v.name in rois]
    _ok(len(done) == len(vids) or (None if not done else False), f"{C.ROI_FILE.name}: {len(done)} of {len(vids)} videos annotated")
    if done:
        segs = [s for v in done for s in rois[v.name]]
        polys = {}
        for s in segs:
            for n, p in s["rois"].items():
                polys.setdefault(n, p)
        listed = dict(zip(animals["roi"], zip(animals["box"], animals["animal"]))) if len(animals) else {}
        for n, p in polys.items():
            box, (want, name) = export.box_of(p), listed.get(n, ("", None))
            good = name is not None and (not want or want == box)
            where = f" drawn in the {box} box" if len(polys) > 1 or want else ""     # a close-up has one animal, no box
            _ok(good or False, f"{n}{where} -> " + (name if name else "not in animals.csv")
                + (f" (animals.csv says {want})" if name and want and want != box else ""))
        widths = sorted({round(s["floor_width"]) for s in segs if s.get("floor_width")})
        ref = C.ref_floor_px(sp)
        _ok(None, f"floor width {widths or 'not marked'} px; reference (median of the {sp} baseline) "
                  f"{round(ref) if ref else 'not marked yet'} px")

    print("2. Measure")
    measured = [v for v in vids if (C.PC_DIR / (v.stem + ".parquet")).exists()]
    _ok(len(measured) == len(vids) or (None if not measured else False),
        f"{C.PC_DIR.name}/: {len(measured)} of {len(vids)} videos measured")

    print("3. Export")
    files = exported()
    _ok(True if len(files) else None, f"{C.EXPORT_DIR}: {len(files)} files" +
        (" (" + ", ".join(files["animal"]) + ")" if len(files) else ""))


def _args(script):
    sp, rec, view = SEL["species"], SEL["recording"], SEL["view"]
    if script == "export.py":
        return [sp, rec] + (["--bottom"] if view == "bottom" else [])
    return ["--rec", sp, rec, "--view", view]


def run(script, *options):
    """Run src/<script> on the chosen recording and print its output as it comes. options: e.g. "--force"."""
    if not SEL:
        raise RuntimeError("run setup() first")
    cmd = [sys.executable, "-u", str(SRC / script), *_args(script), *map(str, options)]
    print(">", f"src/{script}", " ".join(cmd[3:]), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    if p.returncode:
        raise RuntimeError(f"{script} stopped with an error (exit code {p.returncode}); see the lines above")


def command(script, *options):
    """The PowerShell command that does the same as run(), from the repository folder (for long runs in a terminal)."""
    import config as C
    args = " ".join(f'"{a}"' if " " in a else a for a in [*_args(script), *map(str, options)])
    return f'$env:ACTIVITY_ROOT = "{C.ROOT}"; .\\.venv\\Scripts\\python.exe src\\{script} {args}'


def exported():
    """The files export.py wrote for the chosen recording (one per animal), from recordings.csv."""
    import config as C
    import export
    try:
        t = export.exported()
    except ValueError:              # no recordings.csv yet
        return pd.DataFrame(columns=["species", "recording", "animal", "path"])
    if SEL["view"] == "bottom" and C.main_view(SEL["species"], SEL["recording"]) == "top":   # detailed bottom: kept apart
        p = C.EXPORT_DIR / "bottom" / "recordings.csv"
        t = pd.read_csv(p).assign(path=lambda d: [C.EXPORT_DIR / "bottom" / f for f in d["file"]]) if p.exists() else t[:0]
    return t[(t["species"] == SEL["species"]) & (t["recording"] == SEL["recording"])].reset_index(drop=True)


def set_session(species, recording, **values):
    """Write values into the row of one recording in sessions.csv (e.g. min_px=80, curl_project="curl_project");
    None or "" empties a cell. The file keeps its separator; a missing column is added before notes.
    Close sessions.csv in Excel first (Windows locks open files)."""
    import csv
    import config as C
    p = C.SESSIONS_CSV
    sep = C.csv_sep(p)
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=sep))
    cols = list(rows[0].keys())
    for c in values:
        if c not in cols:
            cols.insert(cols.index("notes") if "notes" in cols else len(cols), c)
    key = lambda r: (r["species"], f"{r['recording']}_{r['animal']}" if r["animal"].strip() else r["recording"])
    hit = [r for r in rows if key(r) == (species, recording)]
    if len(hit) != 1:
        raise ValueError(f"{species} {recording}: {len(hit)} rows in {p.name}")
    old = {c: hit[0].get(c, "") for c in values}
    hit[0].update({c: "" if v is None else str(v) for c, v in values.items()})
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter=sep, lineterminator="\r\n", restval="")
        w.writeheader()
        w.writerows(rows)
    importlib.reload(C)                                  # the settings read the csv when imported
    if SEL:
        C.use(SEL["species"], SEL["recording"], SEL["view"])
    print(f"{p.name}, {species} {recording}: " + ", ".join(f"{c} {old[c]!r} -> {v!r}" for c, v in values.items()))
