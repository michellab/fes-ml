#!/usr/bin/env bash
# Build openmm-torch from GitHub into the active conda environment.
#
# fes-ml runs ML potentials fastest with openmm-torch's PythonTorchForce (torch.compile and CUDA
# graphs). It is on GitHub but in no release yet: conda-forge and PyPI have openmm-torch 1.5, which
# does not have it and is built for PyTorch 2.12 at most.
#
# Usage, in the environment (with OpenMM and PyTorch installed, for example from
# dev-tools/conda-envs/test_env.yaml):
#
#     bash dev-tools/build_openmm_torch.sh [BUILD_DIR]
#
# It needs git, cmake, make, swig, a C++20 compiler and, for CUDA, nvcc of the CUDA version of
# PyTorch. Set CXX and CUDACXX to choose the compilers, and CUDA_ARCHITECTURES (default "86;89")
# for the GPUs to build for. BUILD_DIR defaults to ./openmm-torch-build.

set -euo pipefail

COMMIT=${OPENMM_TORCH_COMMIT:-b653290}  # "Create PythonTorchForce (#179)"
BUILD_DIR=${1:-openmm-torch-build}
: "${CONDA_PREFIX:?activate the conda environment first}"
PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" -c "import openmm, torch" || { echo "The environment needs OpenMM and PyTorch." >&2; exit 1; }

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
if [ ! -d src ]; then
    git clone https://github.com/openmm/openmm-torch.git src
fi
git -C src checkout --quiet "$COMMIT"

# PyTorch 2.14 and later need C++20
sed -i 's/^SET (CMAKE_CXX_STANDARD 17)/SET (CMAKE_CXX_STANDARD 20)/' src/CMakeLists.txt
sed -i "s/extra_compile_args = \['-std=c++17'\]/extra_compile_args = ['-std=c++20']/" src/python/setup.py

options=(
    -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX"
    -DOPENMM_DIR="$CONDA_PREFIX"
    -DTorch_DIR="$("$PYTHON" -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "share", "cmake", "Torch"))')"
    -DPYTHON_EXECUTABLE="$PYTHON"
    -DNN_BUILD_PYTHON_WRAPPERS=ON
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-86;89}"
    # The libraries of the environment (cuFFT, ...) for the test programs
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib"
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$CONDA_PREFIX/lib"
)
[ -n "${CXX:-}" ] && options+=(-DCMAKE_CXX_COMPILER="$CXX")
[ -n "${CUDACXX:-}" ] && options+=(-DCMAKE_CUDA_COMPILER="$CUDACXX")
[ -n "${SWIG:-}" ] && options+=(-DSWIG_EXECUTABLE="$SWIG")

rm -rf build
mkdir build
cd build
cmake ../src "${options[@]}"
make -j"$(nproc)"
make install
make PythonInstall

cd /
"$PYTHON" -c "import openmmtorch, torch; assert hasattr(openmmtorch, 'PythonTorchForce'); print('openmm-torch with PythonTorchForce, PyTorch', torch.__version__)"
