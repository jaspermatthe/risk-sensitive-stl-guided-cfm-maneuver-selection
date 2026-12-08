"""Install the CPU dependencies into the active Python environment."""

from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RVO_URL = "https://github.com/sybrenstuvel/Python-RVO2.git"
RVO_REVISION = "c2c46ba8d59556aa10faf03479293236efea154d"


def pip_install(*packages):
    subprocess.run([sys.executable, "-m", "pip", "install", *packages], check=True)


def install_windows_rvo():
    # The pinned upstream build expects a Unix static-library path. Compile the
    # same Cython binding and its four C++ sources together with MSVC.
    with TemporaryDirectory() as scratch:
        source = Path(scratch) / "rvo"
        subprocess.run(["git", "clone", "--quiet", RVO_URL, str(source)], check=True)
        subprocess.run(
            ["git", "checkout", "--quiet", RVO_REVISION], cwd=source, check=True
        )
        (source / "setup.py").write_text(
            """from setuptools import Extension, setup
from Cython.Build import cythonize

sources = ["src/rvo2.pyx", "src/Agent.cpp", "src/KdTree.cpp",
           "src/Obstacle.cpp", "src/RVOSimulator.cpp"]
binding = Extension("rvo2", sources, include_dirs=["src"], language="c++",
                    define_macros=[("NOMINMAX", "1")])
setup(name="pyrvo2", ext_modules=cythonize([binding]))
""",
            encoding="utf-8",
        )
        pip_install("--no-build-isolation", str(source))


def main():
    pip_install("wheel", "setuptools", "Cython==0.29.37", "cmake==3.31.10")
    if sys.platform in ("linux", "win32") and platform.machine().lower() in (
        "x86_64",
        "amd64",
    ):
        pip_install(
            "torch==2.10.0", "--index-url", "https://download.pytorch.org/whl/cpu"
        )
    pip_install("-r", str(ROOT / "requirements.txt"))
    if sys.platform == "win32":
        install_windows_rvo()
    else:
        pip_install("--no-build-isolation", f"pyrvo2 @ git+{RVO_URL}@{RVO_REVISION}")


if __name__ == "__main__":
    main()
