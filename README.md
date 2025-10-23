# Proof of Concept (POC): llama.cpp with Custom rocBLAS Integration for gfx1100

This README outlines the steps to build a custom `rocBLAS` library optimized for `gfx1100` (RDNA 3) architecture and integrate it with `llama.cpp` using a multi-stage Docker build. This process ensures `llama.cpp` leverages the performance-critical `Tensile` kernels.

## 1. Introduction

The goal of this POC is to demonstrate a robust and reproducible method for building `llama.cpp` with a custom `rocBLAS` library. This is particularly important for specific hardware architectures like `gfx1100` where fine-tuned `rocBLAS` kernels can significantly impact performance.

## 2. Phase 1: Custom `rocBLAS` Build for `gfx1100`

This phase focuses on building `rocBLAS` within a Docker environment, ensuring it's compiled with `gfx1100` as the target architecture and includes necessary optimizations.

### 2.1. Environment Setup

We start by pulling a suitable ROCm development Docker image.

```bash
docker pull rocm/7.0:rocm7.0_ubuntu22.04_py3.10_pytorch_release_2.8.0_rc1
```

### 2.2. Prepare Source Code and Dependencies

The `rocBLAS` source code is cloned, and a build directory is prepared.

```bash
# These steps are performed inside the Dockerfile's rocblas_builder stage
# git clone https://github.com/ROCm/rocBLAS.git
# cd rocBLAS
# git checkout develop
# mkdir build && cd build
```

### 2.3. Critical CMake Configuration

`rocBLAS` is configured with specific CMake flags to target `gfx1100`, disable lazy library loading (a prophylactic fix for `std::bad_cast SegFault`), and explicitly use `hipcc` as the C++ compiler.

```bash
# These flags are part of the CMake command in the Dockerfile
# cmake .. \
#     -DAMDGPU_TARGETS="gfx1100" \
#     -DINSTALL_DIR=/usr/local \
#     -DRELEASE=ON \
#     -DTENSILE_LAZY_LIBRARY_LOADING=OFF \
#     -DCMAKE_CXX_COMPILER=hipcc
```

### 2.4. Build and Install

The `rocBLAS` library is built and installed into `/usr/local` within the Docker stage.

```bash
# These commands are part of the RUN instruction in the Dockerfile
# make -j$(nproc)
# make install
```

### 2.5. Packaging Fix (Symlink Creation)

A symbolic link is created to ensure applications can find the `Tensile` library.

```bash
# This command is part of the RUN instruction in the Dockerfile
# ln -s /usr/local/lib/rocblas/library/TensileLibrary_lazy_gfx1100.dat /usr/local/lib/rocblas/library/TensileLibrary.dat
```

## 3. Phase 2: `llama.cpp` Integration with Custom `rocBLAS` (Docker Multi-Stage Build)

This phase involves building `llama.cpp` within a separate Docker stage, linking it against the custom `rocBLAS` built in Phase 1.

### 3.1. Dockerfile Content

The following `Dockerfile` encapsulates the entire build process:

```dockerfile
# --- STAGE 1: Prepare Custom ROCBLAS and Artifacts ---
FROM rocm/dev-ubuntu-24.04:7.0-complete AS rocblas_builder

# Install dependencies
RUN apt-get update && apt-get install -y build-essential cmake git libmsgpack-dev python3.12-venv

# Clone rocBLAS
WORKDIR /src
RUN git clone https://github.com/ROCm/rocBLAS.git
WORKDIR /src/rocBLAS
RUN git checkout develop

# Create build directory and run cmake
RUN mkdir build && cd build && \
    cmake .. \
    -DAMDGPU_TARGETS="gfx1100" \
    -DINSTALL_DIR=/usr/local \
    -DRELEASE=ON \
    -DTENSILE_LAZY_LIBRARY_LOADING=OFF \
    -DCMAKE_CXX_COMPILER=hipcc && \
    make -j$(nproc) && \
    make install && \
    ln -s /usr/local/lib/rocblas/library/TensileLibrary_lazy_gfx1100.dat /usr/local/lib/rocblas/library/TensileLibrary.dat


# --- STAGE 2: Build llama.cpp with Custom ROCBLAS Linkage ---
FROM rocm/dev-ubuntu-24.04:7.0-complete AS llama_builder

# Install git, cmake, and curl development libraries (required for cloning and building llama.cpp)
RUN apt-get update && apt-get install -y git cmake curl libcurl4-openssl-dev

# Copy custom rocBLAS artifacts from the previous stage
COPY --from=rocblas_builder /usr/local /custom_rocm_lib

# Set the environment based on the ROCm official documentation and our custom paths
WORKDIR /workspace
RUN git clone https://github.com/ROCm/llama.cpp
WORKDIR /workspace/llama.cpp

# Set the ROCm build target based on your POC.
# Use LLAMA_HIPBLAS=1 for the ROCm backend
ARG LLAMACPP_ROCM_ARCH="gfx1100"

ENV LD_LIBRARY_PATH=/custom_rocm_lib/lib:${LD_LIBRARY_PATH}

# CMake Command: Use the official llama.cpp flags but add our custom include/linkage flags
RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_BUILD_SHARED=ON \
    -DGGML_HIP=ON \
    -DAMDGPU_TARGETS=${LLAMACPP_ROCM_ARCH} \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=ON \
    -DCMAKE_CXX_FLAGS="-I/custom_rocm_lib/include" \
    -DCMAKE_EXE_LINKER_FLAGS="-L/custom_rocm_lib/lib -lrocblas"

RUN cmake --build build --config Release -j$(nproc) && \
    mkdir -p /app/lib_stage2 && \
    find /workspace/llama.cpp/build -name "*.so" -exec cp {} /app/lib_stage2 \;

# --- STAGE 3: Final Minimal Runtime Image ---
FROM rocm/dev-ubuntu-24.04:7.0-complete AS runtime

# Copy only the compiled binaries and the runtime libraries
RUN mkdir -p /app/bin && mkdir -p /app/lib
COPY --from=llama_builder /workspace/llama.cpp/build/bin/llama-cli /app/bin/
COPY --from=llama_builder /workspace/llama.cpp/build/bin/llama-bench /app/bin/
# Copy the built shared libraries
COPY --from=llama_builder /app/lib_stage2 /app/lib/
# Copy the custom ROCBLAS libraries and Tenseil data
COPY --from=rocblas_builder /usr/local /opt/custom_rocm/

# Set the environment for the runtime to find the custom libraries
ENV PATH="/app/bin:/opt/custom_rocm/bin:${PATH}"
ENV LD_LIBRARY_PATH="/app/lib:/opt/custom_rocm/lib:${LD_LIBRARY_PATH}"
# Crucial runtime setting for performance (from original POC)
ENV ROCBLAS_USE_HIPBLASLT=0

WORKDIR /data

# Set the entrypoint for execution
ENTRYPOINT ["/app/bin/llama-cli"]
CMD ["--help"]
```

### 3.2. Build the Docker Image

To build the Docker image, save the above content as `Dockerfile` in your working directory (`/home/rocm/`) and run:

```bash
docker build -t llama-rocblas-optimized:latest -f /home/rocm/Dockerfile .
```

## 4. Phase 3: POC Validation and Runtime Verification

Once the Docker image is built, you can run it to execute `llama.cpp` with the custom `rocBLAS` integration.

### 4.1. Execution Verification

Use the following command to run the `llama-cli` within the Docker container. **Remember to replace `'/mnt/mynfs/models/'` with the actual path to your model files on your host machine.**

```bash
export MODEL_PATH='/mnt/mynfs/models/' # IMPORTANT: Set this to your actual model path on the host

docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --shm-size=1g \
  -v $MODEL_PATH:/data \
  llama-rocblas-optimized:latest \
  -m ggml-org_gpt-oss-20b-GGUF_gpt-oss-20b-mxfp4.gguf \
  -p "Running inference on ROCm is" \
  -n 128 \
  --gpu-layers 999
```

## 5. Cleanup

To clean up the Docker resources created during this POC:

```bash
# Stop and remove any running containers
docker stop rocblas_build_poc rocblas_test_poc # if they are still running
docker rm rocblas_build_poc rocblas_test_poc # if they are still present

# Remove the temporary builder image
docker rmi temp_builder_image

# Remove the final optimized image
docker rmi llama-rocblas-optimized:latest

# Remove the temporary staging directory on the host (if created manually)
rm -rf /tmp/rocblas_poc_artifacts
```

Regarding the cleanup of `/home/rocm/rocm_build_project`, I encountered "Permission denied" errors when attempting to remove files and directories. I cannot proceed with that cleanup without elevated permissions. Please manually remove any unwanted files from that directory if necessary.
