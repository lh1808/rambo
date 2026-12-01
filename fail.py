# ============================================================
# rubin – Causal ML Framework
# ============================================================
# Pixi-Konfiguration: siehe pixi.toml (separate Datei, wie HF2)
# Pip-Fallback:       pip install -e ".[shap,dev]"
# ============================================================

[project]
name = "rubin"
version = "1.0.0"
description = "Causal ML Framework – Analyse- und Production-Pipelines"
requires-python = ">= 3.10"
license = { text = "Proprietary" }
authors = [{ name = "rubin Team" }]
readme = "README.md"

# ── Standard-Dependencies (für pip install -e . Kompatibilität) ──
dependencies = [
    "numpy>=2.0",
    "pandas>=2.0,<3",
    "pydantic>=2.0",
    "scikit-learn>=1.3",
    "mlflow>=2.10",
    "optuna>=3.5",
    "matplotlib>=3.7",
    "scipy>=1.11",
    "lightgbm>=4.0",
    # >=1.2.7: erste gegen numpy 2 gebaute Wheels — ältere 1.2.x segfaulten
    # mit numpy>=2 (ABI) beim ersten fit(), ohne Python-Traceback.
    "catboost>=1.2.7",
    "econml>=0.15",
    "pyarrow>=12",
    "openpyxl>=3.0",
    "pyyaml>=6.0",
    "pyreadstat>=1.2,<1.3.7",  # SAS-Export (XPT); Parität zu pixi.toml. Obergrenze: 1.3.7 liegt (Stand 2026-10) ohne cp310-Wheel auf PyPI — pip fällt aufs sdist zurück, dessen setup.py Cython importiert → Workspace-/Env-Builds ohne Cython scheitern. Anheben erst, wenn PyPI Wheels für die Ziel-Python-Version zeigt.
]

[project.optional-dependencies]
shap = ["shap>=0.43"]
saspy = ["saspy>=5.0"]   # Production-Scoring direkt gegen SAS-Libraries (run_scoring_saspy.py)
app = ["flask>=3.0", "pandas>=2.0,<3", "pyarrow>=12", "openpyxl>=3.0", "pyyaml>=6.0"]
dev = ["pytest>=7.4", "pytest-cov>=4.1", "ruff>=0.3", "pre-commit>=3.5"]

[build-system]
requires = ["setuptools", "setuptools-scm", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["rubin", "rubin.*", "app"]
namespaces = false

[tool.setuptools.package-data]
# Mitgelieferte Daten (PLZ<->KGS8-Zuordnungstabelle) muessen auch bei einer
# pip-Installation im Paket landen - die Geo-Anreicherung laedt sie zur
# Laufzeit lokal, OHNE Netzzugriff (build-Skript ist nur der optionale,
# seltene Refresh-Weg und wird im Betrieb nie gebraucht).
rubin = ["data/geo/*.parquet", "data/geo/*.md"]

# ============================================================
# TOOL CONFIGURATION
# ============================================================

[tool.ruff]
target-version = "py310"
line-length = 120

[tool.ruff.lint]
select = ["E", "F", "W", "I", "UP", "B"]
ignore = ["E501"]  # Line length wird per line-length gesteuert

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
