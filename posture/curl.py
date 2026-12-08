"""Helpers of 02_posture.ipynb: run the curl classifier (posture/curl_classifier_claude.py) on one recording.

    import curl as Q
    Q.setup(ROOT, "millipede", "sd4h")       # project folder: <video folder>/curl_project (the DATA folder)
    Q.run("setup", "--prefix", "millipede")  # = curl_classifier_claude.py --project <project> setup --video <first video> ...
    Q.run("sample", "--total", "100", videos=Q.videos()[:-1])    # leave the last video out (for review)
    print(Q.command("predict"))              # the same as a PowerShell command, for long runs in a terminal
    Q.summary()                              # labels, accuracy, review agreement, videos scored
    Q.models()                               # the same for every project listed in sessions.csv (curl_project)

The classifier needs its own environment (Python 3.11 + torch, posture/requirements.txt): PYTHON below, or
python= in setup(). This notebook itself runs in the normal .venv.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCRIPT = HERE / "curl_classifier_claude.py"
PYTHON = REPO / ".venv_posture" / "Scripts" / "python.exe"
VIDEO_COMMANDS = {"setup": "first", "sample": "all", "predict": "all"}     # commands that take --video
SEL = {}
sys.path.insert(0, str(REPO / "src" / "extraction"))


def setup(root, species, recording, project="curl_project", python=None):
    """Choose the recording and its project folder (relative = inside the recording's video folder)."""
    os.environ["ACTIVITY_ROOT"] = str(root)
    import importlib
    import config as C
    if C.ROOT != Path(root):
        importlib.reload(C)
    C.use(species, recording, C.main_view(species, recording))
    proj = Path(project)
    proj = proj if proj.is_absolute() else C.DATA_DIR / proj
    py = Path(python) if python else PYTHON
    SEL.update(species=species, recording=recording, project=proj.resolve(), python=py, data=C.DATA_DIR)
    print(f"{species} {recording}: {len(videos())} videos in {C.DATA_DIR}\nproject: {proj}")
    if not py.exists():
        print(f"!! no classifier environment at {py}: create it (posture/requirements.txt) or give python=")
    listed = C.SESSIONS[species, recording].get("curl_project", "")
    if listed and (C.DATA_DIR / listed).resolve() != proj.resolve():
        print(f"note: sessions.csv lists another project for this recording: {listed}")


def videos():
    """The videos of the chosen recording (its main camera), as in sessions.csv."""
    import config as C
    return sorted(C.DATA_DIR.glob(C.VIDEO_GLOB))


def _cmd(command, options, vids):
    cmd = [str(SEL["python"]), "-u", str(SCRIPT), "--project", str(SEL["project"]), command, *map(str, options)]
    if command in VIDEO_COMMANDS and "--video" not in options:
        vids = vids if vids is not None else videos()
        vids = vids[:1] if VIDEO_COMMANDS[command] == "first" else vids
        cmd += ["--video", *map(str, vids)]
    return cmd


def run(command, *options, videos=None):
    """Run one classifier command on the chosen project and print its output as it comes. videos: for setup / sample /
    predict, a list instead of all the recording's videos (e.g. to leave some out for review)."""
    if not SEL:
        raise RuntimeError("run setup() first")
    cmd = _cmd(command, options, videos)
    print(">", command, *map(str, options), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    if p.returncode:
        raise RuntimeError(f"{command} stopped with an error (exit code {p.returncode}); see the lines above")


def command(command, *options, videos=None):
    """The PowerShell command doing the same as run(), to paste in a terminal (long runs: predict)."""
    q = lambda a: f'"{a}"' if " " in str(a) else str(a)
    return "& " + " ".join(q(a) for a in _cmd(command, options, videos))


def relative():
    """The project folder as sessions.csv stores it: relative to the recording's video folder."""
    return Path(os.path.relpath(SEL["project"], SEL["data"])).as_posix()


def summary(project=None):
    """Labels per class, cross-validated accuracy, agreement on reviewed frames, videos scored: one row."""
    p = Path(project) if project else SEL["project"]
    row = {"project": p.name}
    lab = p / "labels.csv"
    if lab.exists():
        d = pd.read_csv(lab)
        row["labelled"] = int(d["label"].notna().sum())
        row.update({f"n {k}": int(v) for k, v in d["label"].value_counts().items()})
    rep = p / "model" / "training_report.txt"
    if rep.exists():
        t = rep.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"accuracy:\s*([\d.]+)", t)
        row["trained"] = t.splitlines()[0].replace("Training report", "").strip()
        row["cv accuracy"] = float(m.group(1)) if m else None
    rv = sorted((p / "qc").glob("review_*.csv"))
    if rv:
        r = pd.concat(pd.read_csv(f) for f in rv)
        r = r[r["manual"].notna() & (r["manual"] != "skip")]
        row["reviewed"], row["review agreement"] = len(r), round(float((r["predicted"] == r["manual"]).mean()), 3)
    else:
        row["reviewed"], row["review agreement"] = 0, None
    vc = p / "videos.csv"
    if vc.exists():
        v = pd.read_csv(vc)
        row["videos scored"] = f"{int((v['status'] == 'complete').sum())} of {len(v)}"
    return pd.Series(row)


def models():
    """summary() of every project listed in sessions.csv (column curl_project)."""
    import config as C
    rows = []
    for (sp, rec), r in C.SESSIONS.items():
        if (r.get("curl_project") or "").strip():
            p = C.folder(sp, rec) / r["curl_project"]
            rows.append(summary(p).rename({"project": "project folder"}).to_frame().T.assign(recording=rec))
    t = pd.concat(rows, ignore_index=True).set_index("recording")
    lead = ["labelled", "cv accuracy", "reviewed", "review agreement", "videos scored", "trained"]
    return t[[c for c in lead if c in t] + [c for c in t if c not in lead and c != "project folder"]]
