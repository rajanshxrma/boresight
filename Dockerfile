# syntax=docker/dockerfile:1

# --- build stage: everything needed to compile the C++ core, run ctest, and
# build the boresight._core pybind11 extension. Kept separate from the final
# image so the apt build toolchain doesn't bloat what ships.
FROM ubuntu:24.04 AS build
WORKDIR /build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates \
        libeigen3-dev libopencv-dev \
        python3 python3-dev python3-pip python3-venv && \
    rm -rf /var/lib/apt/lists/*

COPY CMakeLists.txt CMakePresets.json ./
COPY cmake ./cmake
COPY include ./include
COPY src ./src
COPY test ./test

# C++ core + unit tests -- this is the same command CI's cpp-tests job runs.
RUN cmake --preset default -B build && \
    cmake --build build -j && \
    ctest --test-dir build --output-on-failure

COPY pyproject.toml README.md ./
COPY python ./python
COPY data/checkerboard ./data/checkerboard
COPY test/fixtures ./test/fixtures

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
RUN pip install --no-cache-dir . && \
    pip install --no-cache-dir -r python/requirements-ci.txt

# Fixture-scale + real-checkerboard tests only -- the full data/kitti/ cache
# (~416MB) is never fetched in this image, same rule as CI (see README Data).
RUN pytest python/tests -m "not local" -v

# --- runtime stage: just the built venv + package, for `docker run
# boresight python -m boresight.intrinsics ...` style usage against a
# volume-mounted real dataset. libopencv-dev is heavier than the minimum
# runtime .so set, but its exact split package names vary across Ubuntu
# releases -- installing the -dev metapackage here trades a bit of image
# size for not guessing wrong.
FROM ubuntu:24.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 libopencv-dev && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /work
COPY --from=build /build/data/checkerboard ./data/checkerboard
CMD ["python3", "-m", "boresight.intrinsics", "--checkerboard-dir", "data/checkerboard"]
