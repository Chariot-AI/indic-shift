import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="indic-shift-native",
    version="0.1.0",
    description="Optional native hot paths for the pinned IndicShift 1.x format",
    license="Apache-2.0",
    long_description=(Path(__file__).parent / "README.md").read_text(),
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    install_requires=["tiktoken==0.14.0"],
    ext_modules=[
        Pybind11Extension(
            "_indic_shift_native",
            ["native.cpp"],
            cxx_std=17,
            extra_compile_args=["/O2"] if sys.platform == "win32" else ["-O3"],
        )
    ],
    cmdclass={"build_ext": build_ext},
)
