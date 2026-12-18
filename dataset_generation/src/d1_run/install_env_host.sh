#!/bin/bash
# install_env_host.sh -- build the environment of the DFT run (stage 1) on this server.
# A copy of the install script of the stage-1 TS search code (not part of this repository) with the paths set to this server's
# values.
# The source script is left unchanged.
#
#   bash install_env_host.sh            # install
#   bash install_env_host.sh --verify   # verify only
#
# Run on a compute node (no resident processes on the login node).
# ORCA must be obtained and installed separately. This script does not install it; it only checks that it exists.
set -euo pipefail

RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${D1P_CONFIG:-$RUN_DIR/config_run.yaml}"
cfg() { python3 -c "import yaml;print(yaml.safe_load(open('$CONFIG'))$1)"; }

CONDA_SH="$(cfg "['conda_sh']")"
ENV_NAME="$(cfg "['conda_env']")"
VENV="$(cfg "['venv']")"
ORCA="$(cfg "['orca_bin']")"
XTB="$(cfg "['xtb_bin']")"

AUTODE_TAG="v1.4.5"
AUTODE_COMMIT="e7e71b33d8659fe921c16f877f9c1adddc4f9cff"   # tag v1.4.5 (differs from the non-tag ref of the same name)
AUTODE_SRC="${AUTODE_SRC:-$RUN_DIR/_src/autodE}"

say() { echo "== $*"; }

verify() {
    say "검증"
    # shellcheck disable=SC1090
    [ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "$ENV_NAME"
    [ "$VENV" != "None" ] && [ -n "$VENV" ] && source "$VENV/bin/activate" || true
    python3 - <<'PY'
import importlib, sys
need = {"rdkit": "2022.09", "networkx": "3", "numpy": None, "pandas": None, "yaml": None, "scipy": None}
for m in need:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:10s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:10s} 없음 ({e})"); sys.exit(1)
import autode as ade
print(f"  autodE     {ade.__version__}")
assert ade.__version__ == "1.4.5", f"autodE 버전이 1.4.5 가 아니다: {ade.__version__}"
for ext in ("cconf_gen", "ade_dihedrals", "ade_rb_opt"):   # autodE 1.4.5 는 맨 위 이름으로 부른다 (conf_gen.py: from cconf_gen import v)
    importlib.import_module(ext)
    print(f"  확장 {ext} import OK")
print(f"  ORCA available: {ade.methods.ORCA().is_available}")
print(f"  XTB  available: {ade.methods.XTB().is_available}")
assert ade.methods.ORCA().is_available and ade.methods.XTB().is_available
PY
    say "ORCA 버전 줄"; "$ORCA" --version 2>/dev/null | head -2 || "$ORCA" 2>&1 | grep -m1 -i version || true
    say "xtb 버전 줄"; "$XTB" --version 2>&1 | head -3 || true    # if head closes first, xtb gets SIGPIPE -- not counted as a failure under set -o pipefail
    say "검증 끝"
}

[ "${1:-}" = "--verify" ] && { verify; exit 0; }

say "전제 확인"
[ -x "$ORCA" ] || { echo "ORCA 실행 파일이 없다: $ORCA  (사용자가 올려야 한다)"; exit 1; }
[ -x "$XTB" ] || { echo "xtb 실행 파일이 없다: $XTB"; exit 1; }
command -v gcc >/dev/null || { echo "gcc 없음 — autodE 확장 빌드 불가"; exit 1; }

say "conda 환경 $ENV_NAME"
# shellcheck disable=SC1090
source "$CONDA_SH"
conda env list | grep -q "^$ENV_NAME " || \
    conda create -y -n "$ENV_NAME" python=3.10 "rdkit>=2022.09" "networkx>=3" numpy pandas pyyaml scipy cython -c conda-forge
conda activate "$ENV_NAME"

say "autodE $AUTODE_TAG (tag, commit $AUTODE_COMMIT)"
mkdir -p "$(dirname "$AUTODE_SRC")"
if [ ! -d "$AUTODE_SRC/.git" ]; then
    git clone https://github.com/duartegroup/autodE.git "$AUTODE_SRC"
fi
cd "$AUTODE_SRC"
git fetch --tags
git checkout "refs/tags/$AUTODE_TAG"         # another ref is also named v1.4.5, so select the tag via refs/tags
got="$(git rev-parse HEAD)"
[ "$got" = "$AUTODE_COMMIT" ] || { echo "commit 불일치: $got (요구 $AUTODE_COMMIT)"; exit 1; }
pip install -e .
cd "$RUN_DIR"

verify
say "완료. config_run.yaml 의 host 블록이 위 경로와 맞는지 확인할 것."
