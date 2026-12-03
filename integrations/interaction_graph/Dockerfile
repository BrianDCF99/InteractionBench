# interactiongraph-local:setup
#
# Reproducible build for the salsa interaction-graph simulation worker.
# Target: Linux amd64, Python 3.7, PyBullet 3.0.8, RLlib 1.8.0, PyTorch 1.10.0 CPU.
#
# Before building, clone fairmotion at the pinned commit into this directory:
#
#   git clone https://github.com/DragonMyth/fairmotion.git fairmotion
#   git -C fairmotion checkout c1032fc18d046e866bf2a6827aba862b1054d933
#
# Then build:
#
#   docker build --platform linux/amd64 -t interactiongraph-local:setup .

FROM python:3.7.17-slim-bullseye

# System packages: OpenGL + OSMesa for headless PyBullet rendering.
RUN sed -i '/bullseye-security/d; s|http://|https://|g' /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      libgl1 libglu1-mesa freeglut3 libosmesa6 \
 && rm -rf /var/lib/apt/lists/*

# Pin pip/setuptools/wheel to versions known to work with this toolchain.
RUN python -m pip install 'pip==24.0' 'setuptools==65.5.0' 'wheel==0.38.4'

# gym 0.18.0 must be installed before RLlib so the RLlib build sees the right version.
RUN python -m pip install --no-build-isolation 'gym==0.18.0'

# PyTorch CPU-only wheel (avoids the ~700 MB CUDA download).
RUN python -m pip install 'torch==1.10.0+cpu' \
      --extra-index-url https://download.pytorch.org/whl/cpu

# Core scientific + simulation stack.
RUN python -m pip install \
      'numpy==1.21.6' \
      'scipy==1.7.3' \
      'pybullet==3.0.8' \
      'ray[rllib]==1.8.0' \
      'protobuf==3.20.3' \
      'grpcio==1.48.2' \
      'black==22.6.0' \
      'packaging<24'

# fairmotion: clone into this directory before building (see header comment).
COPY fairmotion /opt/fairmotion
RUN python -m pip install --no-deps /opt/fairmotion \
 && python -m pip install 'PyOpenGL==3.1.7' tqdm

# Smoke-test: all required packages must import cleanly.
RUN python -c 'import pybullet, ray.rllib, torch, fairmotion; print(ray.__version__, torch.__version__)'
