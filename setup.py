"""Setup for cacd-flood: Context-Aware Concept Distillation for Trustworthy Flood Prediction."""
from setuptools import setup, find_packages
from pathlib import Path

ROOT = Path(__file__).parent
long_description = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""

setup(
    name="cacd-flood",
    version="1.0.0",
    description="Context-Aware Concept Distillation for Trustworthy Flood Prediction (IJCAI 2026, AI4Good).",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Eli Levinkopf, Efrat Morin, Claudia Goldman",
    author_email="eli.levinkopf@mail.huji.ac.il",
    url="https://github.com/elilevinkopf/cacd-flood",
    license="MIT",
    packages=find_packages(include=["cacd", "cacd.*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "scipy>=1.7",
        "scikit-learn>=1.0",
        "torch>=1.12",
        "shap>=0.42",
        "matplotlib>=3.5",
        "seaborn>=0.12",
        "pyyaml>=6.0",
        "tqdm>=4.62",
        "neuralhydrology>=1.10",
    ],
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Hydrology",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
