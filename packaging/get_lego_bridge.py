"""Fetch what the released apps have and this repo doesn't, for those with access to it:

    python packaging/get_lego_bridge.py [FOLDER]     (with the files in it already, instead of a download)

- the built lego-bridge program, which asks LEGO's Builder app, into packaging/build/lego-bridge/;
- LEGO's own data, where git ignores it: samples/ (meshes and textures) and the lists of the sets and
  parts the Builder app has (tex2ldraw/data/builder_*).

tex2ldraw.spec puts both in the app. lego_bridge.json names the build: a draft release in this repo, made by
the lego-bridge workflow, and each file's SHA-256. gh downloads it, and a draft is only shown to those who
can write to the repo (GH_TOKEN). Never publish that draft. To take a newer build, change the tag and the sums (shasum -a 256).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "build", "lego-bridge")
ROOT = os.path.dirname(HERE)
DATA = ("samples/", "tex2ldraw/data/builder_")  # all that the data may hold
PLATFORM = {"darwin": "macos-arm64", "win32": "windows-x86_64"}.get(sys.platform, "linux-x86_64")


def _no_mac_leftovers(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
    """macOS's tar adds a "._name" beside some files. Signed into the app, they are gone from the .dmg, and
    the app's signature no longer holds."""
    return None if os.path.basename(member.name).startswith("._") else tarfile.data_filter(member, path)


def _only_data(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo:
    if not member.name.startswith(DATA):
        raise ValueError(f"{member.name} does not belong in the data")
    return tarfile.data_filter(member, path)


def _get(name: str, sha256: str, pinned: dict, folder: str | None) -> str:
    path = os.path.join(folder or os.path.join(HERE, "build"), name)
    if not folder:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run(["gh", "release", "download", pinned["tag"], "--repo", pinned["repo"], "--pattern", name,
                        "--output", path, "--clobber"], check=True)
    with open(path, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != sha256:
        sys.exit(f"{path} is not the file lego_bridge.json names: its SHA-256 is {got}")
    return path


def main(folder: str | None = None) -> None:
    with open(os.path.join(HERE, "lego_bridge.json"), encoding="utf-8") as f:
        pinned = json.load(f)
    path = _get(f"lego-bridge-{PLATFORM}.tar.gz", pinned["sha256"][PLATFORM], pinned, folder)
    data = _get("tex2ldraw-lego-data.tar.gz", pinned["sha256"]["data"], pinned, folder)
    with tarfile.open(data) as t:
        t.extractall(ROOT, filter=_only_data)
    shutil.rmtree(DEST, ignore_errors=True)
    with tarfile.open(path) as t:
        t.extractall(os.path.dirname(DEST), filter=_no_mac_leftovers)
    for d, dirs, files in os.walk(DEST):  # PyInstaller leaves empty folders out, and archspec needs one of them
        if not dirs and not files:
            with open(os.path.join(d, "keep"), "w"):
                pass
    program = os.path.join(DEST, "lego-bridge.exe" if sys.platform == "win32" else "lego-bridge")
    subprocess.run([program, "check"], check=True, stdin=subprocess.DEVNULL)
    print(program)


if __name__ == "__main__":
    main(*sys.argv[1:2])
