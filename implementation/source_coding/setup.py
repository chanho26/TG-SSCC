"""Builds the Cython Huffman codec (python setup.py build_ext --inplace)."""
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    name="myjpeg_huff",
    sources=["myjpeg_huff.pyx"],
    include_dirs=[np.get_include()],
)

setup(
    name="myjpeg_huff",
    ext_modules=cythonize(
        [ext],
        compiler_directives={"language_level": "3"},
    ),
)
