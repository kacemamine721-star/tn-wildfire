# WindNinja (US Forest Service, Missoula Fire Sciences Laboratory) for terrain-steered wind (PLAN 4.4, T10, D-080).
# Command line only, mass-conserving solver (plus diurnal slope flows); no GUI, no OpenFOAM momentum solver, no
# phone home. The NOMADS and LCP code is compiled (4.0.0 does not link without it) but never called: inputs come
# from our files. Ubuntu 24.04 is supported from 4.0.0. User uid 1000, as the chehili image, to share data/.
#   docker compose --profile tools build windninja
#   docker compose run --rm windninja WindNinja_cli <file>.cfg
ARG WINDNINJA_TAG=4.0.0

FROM ubuntu:24.04 AS build
ARG WINDNINJA_TAG
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates pkg-config \
      libboost-program-options-dev libboost-date-time-dev libboost-test-dev libshp-dev libgdal-dev \
      libcurl4-openssl-dev libnetcdf-dev \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch ${WINDNINJA_TAG} https://github.com/firelab/windninja.git /opt/src/windninja
WORKDIR /opt/src/windninja/build
RUN cmake -D CMAKE_BUILD_TYPE=Release -D NINJA_GUI=OFF -D NINJA_CLI=ON -D NINJAFOAM=OFF -D SUPRESS_WARNINGS=ON \
          -D PHONE_HOME_QUERIES=OFF -D ENABLE_GMTED=OFF \
          -D DISABLE_THREDDS_UPDATE=ON -D OPENMP_SUPPORT=ON -D CMAKE_INSTALL_PREFIX=/opt/windninja .. \
 && make -j4 \
 && make install

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
# runtime libraries of the build stage (GDAL 3.8, Boost 1.83 on 24.04)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgdal34t64 libboost-program-options1.83.0 libboost-date-time1.83.0 \
      libshp4 libgomp1 libnetcdf19t64 libcurl4t64 ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 --non-unique ninja
COPY --from=build /opt/windninja /opt/windninja
COPY --from=build /opt/src/windninja/data /opt/windninja/data
ENV PATH=/opt/windninja/bin:$PATH \
    WINDNINJA_DATA=/opt/windninja/data \
    OMP_NUM_THREADS=4
USER ninja
WORKDIR /data
CMD ["WindNinja_cli", "--help"]
