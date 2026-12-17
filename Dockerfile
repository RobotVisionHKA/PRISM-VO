# Use an official Ubuntu base image. Default 20.04; 22.04 (GCC 11) is needed
# to dlopen RVF bundles such as lf-depth from PRISM_VO_dataset (raw= input,
# live depth estimation): they need GLIBCXX_3.4.29 and ship no libstdc++ of
# their own.
ARG UBUNTU_VERSION=20.04
FROM ubuntu:${UBUNTU_VERSION}

# Set environment variables to avoid interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# Install essential tools and dependencies
RUN apt-get update && \
    apt-get install -y \
        cmake \
        libeigen3-dev \
        libboost-all-dev \
        libyaml-cpp-dev \
        libopencv-dev \
        libgl1-mesa-dev \
        libglew-dev \
        pkg-config \
        libegl1-mesa-dev \
        libwayland-dev \
        libxkbcommon-dev \
        wayland-protocols \
        git \
        build-essential \
        libtbb2 \
        libtbb-dev \
        libzip-dev

# Install SuiteSparse
RUN apt-get install -y libsuitesparse-dev

# Install Pangolin
RUN git clone https://github.com/stevenlovegrove/Pangolin.git /tmp/Pangolin && \
    cd /tmp/Pangolin && \
    git checkout v0.6 && \
    mkdir build && \
    cd build && \
    cmake .. && \
    cmake --build . && \
    make install && \
    cd / && \
    rm -rf /tmp/Pangolin

# Clean up
RUN apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install GDB and other essential packages
RUN apt-get update && \
    apt-get install -y \
        gdb

# Set the working directory
WORKDIR /app

# Default command to execute
CMD [ "bash" ]
