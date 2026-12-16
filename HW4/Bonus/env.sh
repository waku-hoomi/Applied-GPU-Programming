# Sourced by run_all.sh and profile.sh. Sets PATH, compile flags (HEAT_FLAGS) and
# LD_LIBRARY_PATH for cuSPARSE/cuBLAS.
#
# On the KTH JupyterLab image the CUDA toolkit in /usr/local/cuda has no cuSPARSE or
# cuBLAS headers. They only exist as pip wheels (nvidia-cusparse-cu12, nvidia-cublas-cu12)
# under site-packages/nvidia/, which ship libcusparse.so.12 but no unversioned
# libcusparse.so, so -lcusparse cannot find them directly.

if [ -d /usr/local/cuda/bin ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi

if [ -f /usr/local/cuda/include/cusparse.h ] && [ -f /usr/local/cuda/include/cublas_v2.h ]; then
  HEAT_FLAGS="-lcublas -lcusparse"
else
  NV="$(python3 -c 'import site; print(site.getsitepackages()[0])')/nvidia"
  if [ ! -f "$NV/cusparse/include/cusparse.h" ]; then
    echo "cuSPARSE headers not found in /usr/local/cuda or $NV" >&2
    exit 1
  fi
  # Unversioned symlinks so the linker can resolve -lcusparse / -lcublas.
  mkdir -p .libs
  ln -sf "$NV/cusparse/lib/libcusparse.so.12" .libs/libcusparse.so
  ln -sf "$NV/cublas/lib/libcublas.so.12" .libs/libcublas.so
  HEAT_FLAGS="-I$NV/cusparse/include -I$NV/cublas/include -L.libs -lcublas -lcusparse"
  # Runtime: cuSPARSE needs nvJitLink, cuBLAS needs cuBLASLt (both in the same wheels).
  export LD_LIBRARY_PATH="$NV/cusparse/lib:$NV/cublas/lib:$NV/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "Using pip CUDA libraries from $NV"
fi
