# source ref: https://medium.com/@ahmedfgad/pybind11-tutorial-binding-c-code-to-python-337da23685dc
from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        'final_arch',
        ['final_arch.cpp'],
        include_dirs=[pybind11.get_include()],
        language='c++',
        extra_compile_args=['-std=c++17'], 
    ),
]

setup(
    name='final_arch_module',
    version='1.0',
    description='python package with a c++ extension',
    ext_modules=ext_modules,
)