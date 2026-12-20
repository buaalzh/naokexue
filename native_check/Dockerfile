FROM ubuntu:22.04@sha256:0a9887931b0e38af2e3487ed39e29436b0535c4f3f52e57745baaf79d1898956
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake libopenmpi-dev openmpi-bin libboost-all-dev python3 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /check
