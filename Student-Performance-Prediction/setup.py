"""
setup.py
--------
Installs the `src` package so all modules under src/ are importable
as `from src.components.X import Y` anywhere in the project.

Usage:
    pip install -e .
"""

from setuptools import find_packages, setup
from typing import List


HYPHEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    """
    Reads requirements.txt and returns a list of requirement strings.
    Removes the editable install marker '-e .' which is not a real package.
    """
    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        # Strip newline characters from each line
        requirements = [req.replace("\n", "") for req in requirements]
        # Remove the editable install marker used to auto-trigger setup.py
        if HYPHEN_E_DOT in requirements:
            requirements.remove(HYPHEN_E_DOT)
    return requirements


setup(
    name="student-performance-prediction",
    version="1.0.0",
    author="ML Engineer",
    author_email="ml@example.com",
    description="End-to-end ML project to predict student math scores",
    long_description="End-to-end ML project to predict student math scores",
    long_description_content_type="text/markdown",
    packages=find_packages(),          # Auto-discovers all packages (dirs with __init__.py)
    install_requires=get_requirements("requirements.txt"),
    python_requires=">=3.11",
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
)
