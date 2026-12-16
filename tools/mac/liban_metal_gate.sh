#!/bin/bash
# LiBan phase 4 Mac gate: ANUGA fp64 on the CPU vs LiBan fp32 on the Apple GPU,
# through OpenCL and through native Metal. Builds LiBan from a branch into a
# conda-forge env (Apple clang can't build ANUGA's OpenMP code), then runs
# tools/liban_metal_gate.py. Usage (any args are passed to the gate script):
#   curl -fsSL https://raw.githubusercontent.com/nickdbendickson/LiBan/<branch>/tools/mac/liban_metal_gate.sh | bash
#   LIBAN_BRANCH=main bash liban_metal_gate.sh 200000 400 120
# LIBAN_GATE=dam runs tools/liban_dam_gate.py instead (real dam deck: give the
# deck folder or its .zip as the first argument), e.g.
#   curl -fsSL <url> | LIBAN_GATE=dam bash -s -- ~/Downloads/liban_absaraka_deck.zip
# Writes only under ~/liban_phase4 and the conda env liban_gpu.
set -eo pipefail
BRANCH="${LIBAN_BRANCH:-claude/project-thread-swdkj2}"

BASE="$HOME/liban_phase4"
ENVNAME="liban_gpu"
mkdir -p "$BASE"
cd "$BASE"

CONDA_SH=""
for c in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/miniforge3/etc/profile.d/conda.sh" \
         "$HOME/anaconda3/etc/profile.d/conda.sh" "/opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh"; do
  if [ -f "$c" ]; then CONDA_SH="$c"; break; fi
done
if [ -z "$CONDA_SH" ] && command -v conda >/dev/null 2>&1; then
  CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
fi
if [ -z "$CONDA_SH" ] || [ ! -f "$CONDA_SH" ]; then
  echo "Could not find a conda install. Expected ~/miniconda3 (you use miniconda3). Aborting."
  exit 1
fi
source "$CONDA_SH"
CONDA_BASE="$(dirname "$(dirname "$(dirname "$CONDA_SH")")")"
PREF="$CONDA_BASE/envs/$ENVNAME"

if [ ! -d "$BASE/LiBan/.git" ]; then
  git clone https://github.com/nickdbendickson/LiBan.git "$BASE/LiBan"
fi
cd "$BASE/LiBan"
git fetch -q origin "$BRANCH"
git checkout -q -B liban_gate FETCH_HEAD
echo "LiBan $BRANCH at $(git rev-parse --short HEAD)"

if conda env list | awk '{print $1}' | grep -qx "$ENVNAME"; then
  echo "Reusing existing conda env '$ENVNAME'."
else
  echo "Creating conda-forge build env '$ENVNAME' (clang + llvm-openmp, Python 3.12)..."
  conda create -y -n "$ENVNAME" -c conda-forge python=3.12 \
    c-compiler cxx-compiler llvm-openmp \
    meson-python ninja "cython>=3.0" \
    numpy scipy netcdf4 matplotlib dill meshpy pymetis pyproj xarray
fi

conda activate "$ENVNAME"
for s in "$PREF"/etc/conda/activate.d/*.sh; do
  [ -f "$s" ] && . "$s"
done
if [ -z "$CC" ]; then
  CC="$(ls "$PREF"/bin/*-clang 2>/dev/null | head -1)"
  [ -z "$CC" ] && CC="$PREF/bin/clang"
fi
if [ -z "$CXX" ]; then
  CXX="$(ls "$PREF"/bin/*-clang++ 2>/dev/null | head -1)"
  [ -z "$CXX" ] && CXX="$PREF/bin/clang++"
fi
export CC CXX
[ -z "$SDKROOT" ] && export SDKROOT="$(xcrun --show-sdk-path 2>/dev/null || true)"
echo "Building LiBan with CC=$CC"
python -m pip install -q pyopencl pyobjc-framework-Metal
python -m pip install -q --no-build-isolation .

cd "$BASE"
echo
if [ "${LIBAN_GATE:-metal}" = "dam" ]; then
  DECK="$1"
  [ -n "$DECK" ] || { echo "Give the deck folder or .zip as the first argument."; exit 1; }
  shift
  case "$DECK" in
    *.zip)
      rm -rf "$BASE/deck"
      mkdir -p "$BASE/deck"
      unzip -q -j -o "$DECK" -d "$BASE/deck"
      DECK="$BASE/deck"
      ;;
  esac
  python "$BASE/LiBan/tools/liban_dam_gate.py" "$DECK" --progress "$@"
else
  python "$BASE/LiBan/tools/liban_metal_gate.py" "$@"
fi
