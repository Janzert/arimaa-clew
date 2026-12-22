"""Release steps for Clew's engine archives (.github/workflows/release.yml).

    python release/release.py check-nets DIR
    python release/release.py package PLATFORM ENGINE NETS_DIR OUT_DIR [DLL_DIR]
    python release/release.py manifests DIST TAG REPO
    python release/release.py smoke DIR

`check-nets` refuses any net in DIR whose sha256 isn't in docs/NETS.md's
Files table, and any net that release/nets.json lists but DIR lacks, so a
private net can't be shipped by mistake. `package` makes the archive for
a platform: the engine, the nets release/nets.json lists (checked again)
and the licenses (release/third-party/ has those of what's linked in),
under `clew/`; for Windows also the Visual C++ runtime DLLs the engine
imports, from DLL_DIR, since a clean Windows doesn't have them. `manifests` writes the engine manifest
(AEI's ENGINE_MANIFEST.md), engine.json, into DIST, from the repo's
engine.json plus the release's version and the digests of the archives in
DIST; its `net` option offers the nets in release/nets.json, the first by
default. `smoke` unpacks the archive for this platform from DIR and plays
a timed setup and a move with each of those nets, as a controller would
start it: in the archive's directory (ENGINE_MANIFEST.md) and in the
program's, which Howdah up to 0.12.0 uses.

Only the standard library, so it runs on any runner's Python.
"""

import hashlib
import json
import pathlib
import platform as host_platform
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PLATFORMS = {"linux-x86_64": "tar.gz", "windows-x86_64": "zip", "macos-aarch64": "tar.gz"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def public_digests():
    """file name -> sha256 from NETS.md's Files table."""
    text = (ROOT / "docs" / "NETS.md").read_text()
    files = text.split("## Files", 1)[1]
    rows = re.findall(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|", files, re.M)
    if not rows:
        raise SystemExit("docs/NETS.md: no rows in the Files table")
    return dict(rows)


def release_nets():
    return json.loads((ROOT / "release" / "nets.json").read_text())


def check_nets(directory):
    """Every net file in `directory` must be public, and every listed net there."""
    public = public_digests()
    directory = pathlib.Path(directory)
    bad = []
    for f in sorted(directory.iterdir()):
        if f.suffix not in (".onnx", ".pt"):
            continue
        want = public.get(f.name)
        got = sha256(f)
        if want is None:
            bad.append(f"{f.name}: not in docs/NETS.md")
        elif got != want:
            bad.append(f"{f.name}: sha256 {got}, docs/NETS.md has {want}")
        else:
            print(f"{f.name}: ok")
    for n in release_nets():
        if not (directory / n["net"]).is_file():
            bad.append(f"{n['net']}: listed in release/nets.json but missing")
    if bad:
        raise SystemExit("refusing the nets:\n  " + "\n  ".join(bad))


def exe_name(platform):
    return "clew.exe" if platform.startswith("windows") else "clew"


def runtime_dlls(engine):
    """The Visual C++ runtime DLLs a Windows executable imports."""
    names = re.findall(rb"(?:msvcp|vcruntime|concrt)140\w*\.dll", pathlib.Path(engine).read_bytes(), re.I)
    return sorted({n.decode().lower() for n in names})


def package(platform, engine, nets_dir, out_dir, dll_dir=None):
    if platform not in PLATFORMS:
        raise SystemExit(f"unknown platform {platform}")
    nets_dir = pathlib.Path(nets_dir)
    staging = pathlib.Path(tempfile.mkdtemp())
    top = staging / "clew"
    (top / "nets").mkdir(parents=True)
    shutil.copy2(engine, top / exe_name(platform))
    if platform.startswith("windows"):
        if dll_dir is None:
            raise SystemExit("a Windows package needs DLL_DIR, the Visual C++ runtime's directory")
        for dll in runtime_dlls(engine):
            shutil.copy2(pathlib.Path(dll_dir) / dll, top / dll)
            print(f"with {dll}")
    public = public_digests()
    for n in release_nets():
        src = nets_dir / n["net"]
        if public.get(n["net"]) != sha256(src):
            raise SystemExit(f"refusing {n['net']}: its sha256 isn't in docs/NETS.md")
        shutil.copy2(src, top / "nets" / n["net"])
    shutil.copy2(ROOT / "LICENSE", top / "LICENSE")
    shutil.copytree(ROOT / "release" / "third-party", top / "third-party")
    shutil.copy2(ROOT / "docs" / "NETS.md", top / "NETS.md")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = PLATFORMS[platform]
    out = out_dir / f"clew-{platform}.{kind}"
    files = sorted(p for p in top.rglob("*") if p.is_file())
    if kind == "zip":
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.relative_to(staging).as_posix())
    else:
        with tarfile.open(out, "w:gz") as t:
            for p in files:
                info = t.gettarinfo(p, p.relative_to(staging).as_posix())
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o755 if p.name == "clew" else 0o644
                with open(p, "rb") as f:
                    t.addfile(info, f)
    shutil.rmtree(staging)
    print(out)
    return out


MANIFEST = "engine.json"


def manifests(dist, tag, repo):
    dist = pathlib.Path(dist)
    m = json.loads((ROOT / "engine.json").read_text())
    m["version"] = tag.removeprefix("v")
    m["update_url"] = f"https://github.com/{repo}/releases/latest/download/{MANIFEST}"
    nets = release_nets()
    # The engine finds it beside itself, whatever directory it's started in.
    m["args"] = ["--net", f"nets/{nets[0]['net']}"]
    m["downloads"] = {}
    for platform, kind in PLATFORMS.items():
        f = dist / f"clew-{platform}.{kind}"
        if not f.is_file():
            raise SystemExit(f"{f}: missing")
        m["downloads"][platform] = {
            "url": f"https://github.com/{repo}/releases/download/{tag}/{f.name}",
            "sha256": sha256(f),
            "archive": kind,
            "program": f"clew/{exe_name(platform)}",
        }
    # A list of the nets in the archives, for the option any path will do for.
    [net] = [o for o in m["options"] if o["name"] == "net"]
    net["type"] = "combo"
    net["default"] = nets[0]["name"]
    net["choices"] = [n["name"] for n in nets]
    net["description"] = " ".join(["The net to play with.", *(n["description"] for n in nets)])
    # The options last, as in engine.json.
    m["options"] = m.pop("options")
    out = dist / MANIFEST
    out.write_text(json.dumps(m, indent=2) + "\n")
    print(out)


def this_platform():
    os_name = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}[host_platform.system()]
    arch = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}[
        host_platform.machine()
    ]
    return f"{os_name}-{arch}"


class Engine:
    def __init__(self, argv, cwd):
        self.p = subprocess.Popen(
            argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def until(self, prefix, timeout):
        """The first line starting with `prefix`, and the lines before it."""
        end = time.monotonic() + timeout
        seen = []
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, end - time.monotonic()))
            except queue.Empty:
                raise SystemExit(f"no {prefix!r} within {timeout} s; got {seen}") from None
            if line is None:
                raise SystemExit(f"the engine exited before {prefix!r}; got {seen}")
            seen.append(line)
            if line.startswith(prefix):
                return line, seen


def smoke(directory):
    directory = pathlib.Path(directory)
    platform = this_platform()
    kind = PLATFORMS[platform]
    archive = directory / f"clew-{platform}.{kind}"
    unpacked = pathlib.Path(tempfile.mkdtemp())
    if kind == "zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked)
    else:
        with tarfile.open(archive) as t:
            t.extractall(unpacked, filter="data")
    m = json.loads((directory / MANIFEST).read_text())
    d = m["downloads"][platform]
    assert d["sha256"] == sha256(archive), "the archive's digest differs"
    program = unpacked / d["program"]
    if kind != "zip":
        program.chmod(0o755)
    [option] = [o for o in m["options"] if o["name"] == "net"]
    argv = [str(program), *m["args"]]
    for net in option["choices"]:
        # The default from the program's directory, the others from the
        # archive's: it must start in both.
        default = net == option["default"]
        e = Engine(argv, program.parent if default else unpacked)
        e.send("aei")
        _, hello = e.until("aeiok", 60)
        e.send(f"setoption name net value {net}")
        e.send("isready")
        _, said = e.until("readyok", 60)
        # The net's own label, once: in the opening phase for the default,
        # again before `readyok` for one chosen.
        ids = [line for line in (hello if default else said) if line.startswith("id version ")]
        named = f"id version {m['version']} [{net}] "
        assert len(ids) == 1 and ids[0].startswith(named), f"{net}: {ids}"
        assert not (default and any(line.startswith("id ") for line in said)), f"{net}: {said}"
        play(e, net, ids[0])
    shutil.rmtree(unpacked, ignore_errors=True)


def play(e, net, version):
    e.send("newgame")
    # 2 s a move with no reserve: the setup must stop in time even
    # though setup_visits is far more than a CPU searches in 2 s.
    for k, v in [("tcmove", 2), ("tcreserve", 0), ("greserve", 0), ("sreserve", 0)]:
        e.send(f"setoption name {k} value {v}")
    t0 = time.monotonic()
    e.send("go")
    setup, _ = e.until("bestmove", 30)
    setup_secs = time.monotonic() - t0
    assert setup_secs < 2.0, f"{net}: the setup took {setup_secs:.1f} s at 2 s a move"
    e.send(f"makemove {setup.split(' ', 1)[1]}")
    e.send("makemove ra8 rb8 rc8 rd8 re8 rf8 rg8 rh8 ha7 db7 cc7 ed7 me7 cf7 dg7 hh7")
    t0 = time.monotonic()
    e.send("go")
    move, lines = e.until("bestmove", 30)
    move_secs = time.monotonic() - t0
    assert move_secs < 2.0, f"{net}: the move took {move_secs:.1f} s at 2 s a move"
    e.send("quit")
    e.p.wait(30)
    logs = [line for line in lines if line.startswith("log")]
    print(f"{version}: setup in {setup_secs:.2f} s, {move} in {move_secs:.2f} s; {'; '.join(logs)}")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, args = argv[0], argv[1:]
    if cmd == "check-nets" and len(args) == 1:
        check_nets(*args)
    elif cmd == "package" and len(args) in (4, 5):
        package(*args)
    elif cmd == "manifests" and len(args) == 3:
        manifests(*args)
    elif cmd == "smoke" and len(args) == 1:
        smoke(*args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
