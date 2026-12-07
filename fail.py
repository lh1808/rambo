[workspace]
channels = [
  "https://nexus.lan.huk-coburg.de/repository/conda-qc-huk",
  "https://nexus.lan.huk-coburg.de/repository/conda-forge",
  "s3://hf3-pricing-conda/hf3-release",
  "s3://hf3-pricing-conda/hf3-release-candidate",
]
name = "clv_analysis"
platforms = ["linux-64"]
version = "0.1.0"
# prefix.dev (conda->pypi mapping) is not reachable from here
conda-pypi-map = false
preview = ["pixi-build"]

[package.build.backend]
name = "pixi-build-python"
version = "*"

[package.host-dependencies]
python = "3.13.*"
setuptools = ">=64"

[pypi-options]
index-url = "https://nexus.lan.huk-coburg.de/repository/pypi/simple"

[dependencies]
pip = "*"
python = "3.13.*"
clv-analysis = { path = "." }
pyarrow = ">=14.0"
# clv_analysis package
polars = ">=1.0"
sqlalchemy = ">=2.0"
greenlet = "*"              # needed by polars.read_database with SQLAlchemy >= 2.1
ibm_db_sa = ">=0.4"
ibm_db = ">=3.0"
pydantic-settings = ">=2.0"
typer = ">=0.12"
loguru = ">=0.7"
ruff = ">=0.15"
# interactive exploration
ipykernel = ">=6"
altair = ">=5"
vl-convert-python = ">=2.0.0rc2,<3"
jupytext = ">=1.19.5,<2"
nbconvert = ">=7.17.1,<8"
pre-commit = ">=4.0"
mypy = ">=1.11"
pricing-core = ">=0.4.1"
tqdm = ">=4.70.1,<5"
"ruamel.yaml" = ">=0.19.1,<0.20"
pydiverse-pipedag = "0.12.*"
duckdb-engine = "*"
# markdown -> pdf (scripts/md_to_pdf.py)
pandoc = ">=3.0"
weasyprint = ">=60"
dominodatalab = ">=2.2.0,<3"

[tasks]
clv-analysis = "clv-analysis"
explore-db = "python scripts/explore_db.py"
# Domino jobs on a clean clone of HEAD: `pixi run domino-job launch|list|log` (scripts/domino-job.py)
domino-job = "python scripts/domino-job.py"
pre-commit-install = { cmd = "pre-commit install", env = { PRE_COMMIT_HOME = ".pre-commit-cache" } }
pre-commit-run = { cmd = "pre-commit run --all-files", env = { PRE_COMMIT_HOME = ".pre-commit-cache" } }
# slides/ is its own pixi workspace; pass a deck, e.g. src/decks/example/
slides-present = "pixi run --manifest-path slides/pixi.toml present"
slides-package = "pixi run --manifest-path slides/pixi.toml package"
slides-pdf = "pixi run --manifest-path slides/pixi.toml pdf"
# markdown -> pdf: `pixi run md-to-pdf IN.md [OUT.pdf] [--title "..."]`
md-to-pdf = "python scripts/md_to_pdf.py"

[feature.test.dependencies]
pytest = "*"

[feature.test.tasks]
test = "pytest"


[feature.lint.dependencies]
ruff = ">=0.15"
prettier = ">=3.0"
nbstripout = ">=0.7"
taplo = ">=0.9"
pre-commit-hooks = ">=5.0"

[feature.torcular.dependencies]
"torcular.model" = ">=2026.10.29.11.41"

[feature.torcular.tasks]
# prints the URL, then runs torcular behind the VS Code proxy (scripts/run-torcular.sh)
torcular = "bash scripts/run-torcular.sh"

[environments]
test = ["test"]
lint = ["lint"]
torcular = { features = ["torcular"], no-default-feature = true }

# separate env for the Kundenwert baseline: its risk model pickles need sklearn 1.5,
# which conflicts with pricing-core (sklearn >= 1.9) in the default env
da-kundenwert = { features = ["da-kundenwert"], no-default-feature = true }

# pins as in da-kundenwert 1.2.2 (pixi.toml + requirements.txt)
[feature.da-kundenwert]
channels = [
  "https://nexus3.lan.huk-coburg.de/repository/conda-qc-huk",
  "https://nexus3.lan.huk-coburg.de/repository/conda-forge",
  "s3://hf3-pricing-conda/hf3-release",
]

[feature.da-kundenwert.pypi-options]
index-url = "https://nexus.lan.huk-coburg.de/repository/pypi/simple"

[feature.da-kundenwert.dependencies]
python = ">=3.13,<3.14"
pip = "*"
polars = ">=1.0"
pyarrow = ">=14.0"
pydantic-settings = ">=2.0"
scikit-learn = ">=1.5,<1.6"
mlflow = ">3.5,<3.6"
pandas = ">2.3,<2.4"
numpy = ">=2.3,<2.4"
"quantcore.learn-onnx" = ">=2.50.0"
"quantcore.model" = ">=0.38"
"quantcore.reproduce" = "*"
"quantcore.thek" = "!=2.32.0"
onnx = "*"
ndonnx = "*"
pdonnx = ">=0.16"
hydra-core = ">=1.3.2,<2"
loguru = "*"
pytz = "*"
openpyxl = "*"
pytest = ">=6"                                # hf3_feature_store imports it at runtime
saspy = "*"                                   # hf3_feature_store imports it at runtime
hf3-pricing-artifact-store-client = "==2.4.0"
# runtime deps from da-kundenwert/pixi.toml (dev/docs tools left out)
"ruamel.yaml" = ">=0.17.40,<0.19"
boto3 = "==1.35"
cvxpy = "*"
dill = "*"
duckdb = "==1.2.1"
fsspec = ">=2024.9.0,<2025"
git_root = "*"
ibm_db = ">=3.1.1,<4"
ibm_db_sa = ">=0.3.8,<0.5"
importlib_resources = "*"
matplotlib-base = "*"
pydantic = "*"
s3fs = "*"
spox = "*"
sqlalchemy = "*"
tqdm = "*"
typer = ">=0.12"

[feature.da-kundenwert.tasks]
# clv_analysis is not installed in this env; run it from the repo
baseline-predict = { cmd = "python -m clv_analysis.cli baseline-predict", env = { PYTHONPATH = "$PIXI_PROJECT_ROOT" } }
# manual checks of the baseline on real data and models (tests/test_baseline.py)
test-baseline = { cmd = "pytest -m manual tests/test_baseline.py", env = { PYTHONPATH = "$PIXI_PROJECT_ROOT" } }

[feature.da-kundenwert.pypi-dependencies]
# git auth via ~/.gitconfig credential helper ($TFS_PAT); refs as in da-kundenwert/requirements.txt
da-kundenwert = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/da-kundenwert", tag = "1.2.2" }
hf3-risk-models = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/hf3-risk-models", rev = "ff62373ca30f1c813ef4ca9b49f2ae1b542a2e09" }
hf3-pricing = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/hf3-pricing", rev = "f8e283e9131315c4691979bd47a157908e4d1bc1" }
hf3-pricing-base = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/hf3-pricing-base", tag = "V6" }
hf3-pricing-legacy = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/hf3-pricing-legacy", tag = "2026.04.15" }
hf3-feature-store = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/hf3-feature-store", rev = "b6331d3646e3d5d1d057b88ca7d07b51b6aae584" }
hf3-feature-store-prod = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/hf3-feature-store-prod", tag = "2026.08.18" }
huk-da-utils = { git = "https://tfs.lan.huk-coburg.de/web/DefaultCollection/GIT_Projects/_git/huk-da-utils", rev = "b6915ec28140723f04efd540705fc2169edf2d36" }


# for pricing-core import
[workspace.s3-options.hf3-pricing-conda]
endpoint-url = "https://hposervicegpfs.lan.huk-coburg.de:6443"
force-path-style = true
region = "auto"
