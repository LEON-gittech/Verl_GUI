"""
Minimal setup.py for desktop_env package.
This version only registers the package in the environment without installing dependencies.
Use this when dependencies are already installed in the target environment.

For full installation with dependencies, see setup.py.back
"""

from setuptools import setup, find_packages


setup(
    name="desktop_env",
    version="1.0.1",
    author="Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Toh Jing Hua, etc.",
    author_email="tianbaoxiexxx@gmail.com",
    description="The package provides a desktop environment for setting and evaluating desktop automation tasks.",
    long_description=open('README.md', encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/xlang-ai/desktop_env",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.10',
    # No install_requires - assumes dependencies are already installed
    install_requires=[],
)
