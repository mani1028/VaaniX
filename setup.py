"""Bundle the website and default configuration into built distributions."""
from pathlib import Path
import os
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "index.html": "telugu_speech/_assets/index.html",
    "configs/vaani.yaml": "telugu_speech/_assets/configs/vaani.yaml",
    "configs/detection.yaml": "telugu_speech/_assets/configs/detection.yaml",
}


class BuildPy(build_py):
    def run(self):
        if not self.editable_mode:
            # A build directory left by an earlier version must not add a
            # second, outdated voice pack to the wheel.
            legacy = Path(self.build_lib) / "telugu_speech" / "_voices" / "hima-tts-nano-te"
            if legacy.is_symlink():
                legacy.unlink()
            elif legacy.is_dir():
                shutil.rmtree(legacy)
        super().run()
        if not self.editable_mode:
            for source, target in ASSETS.items():
                dest = Path(self.build_lib) / target
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / source, dest)

    def get_outputs(self, include_bytecode=True):
        outputs = list(super().get_outputs(include_bytecode))
        if not self.editable_mode:
            outputs.extend(os.path.join(self.build_lib, target) for target in ASSETS.values())
        return outputs


setup(cmdclass={"build_py": BuildPy})
