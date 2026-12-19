"""Build FriBiDi for Pillow RAQM in the active Windows venv (requires MinGW GCC and Ninja)."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import urllib.request

VERSION = "1.0.18"
SHA256 = "1de5e8073d035388b71d0b2d452b1da1f8caeea8a7702997b401fe1b6250727f"


def main():
    if sys.platform != "win32" or sys.prefix == sys.base_prefix:
        raise SystemExit("Run this using Python inside a Windows virtual environment.")
    for tool in ("gcc", "ninja"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing {tool}: install a 64-bit MinGW-w64 toolchain and Ninja on PATH first.")
    subprocess.run([sys.executable, "-m", "pip", "install", "meson"], check=True)
    folder = Path(sys.prefix) / "raqm-build"
    folder.mkdir(exist_ok=True)
    archive = folder / f"fribidi-{VERSION}.tar.xz"
    if not archive.exists():
        urllib.request.urlretrieve(
            f"https://github.com/fribidi/fribidi/releases/download/v{VERSION}/{archive.name}", archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("FriBiDi archive checksum mismatch; refusing to build.")
    source = folder / f"fribidi-{VERSION}"
    if not source.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
    build = folder / "build"
    meson = [sys.executable, "-m", "mesonbuild.mesonmain"]
    env = dict(os.environ, CC="gcc")
    if not (build / "meson-private" / "coredata.dat").exists():
        subprocess.run(meson + ["setup", str(build), str(source), "-Ddocs=false", "-Dbin=false",
                               "-Dtests=false", "--buildtype=release"], check=True, env=env)
    subprocess.run(meson + ["compile", "-C", str(build)], check=True, env=env)
    target = Path(sys.prefix) / "Scripts" / "libfribidi-0.dll"
    built = build / "lib" / target.name
    # Avoid overwriting a DLL already loaded by this interpreter on a repeat run.
    if not target.exists() or built.read_bytes() != target.read_bytes():
        shutil.copy2(built, target)
    startup = Path(sysconfig.get_paths()["purelib"]) / "nastaliq_fribidi.pth"
    startup.write_text(
        "import ctypes, os, sys; ctypes._nastaliq_fribidi = "
        "ctypes.CDLL(os.path.join(sys.prefix, 'Scripts', 'libfribidi-0.dll'))\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, "-c", "from PIL import features; "
                    "assert features.check_feature('raqm'), 'RAQM still unavailable'; print('RAQM ready')"], check=True)


if __name__ == "__main__":
    main()
