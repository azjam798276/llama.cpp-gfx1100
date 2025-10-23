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
    find /workspace/llama.cpp/build -name '*.so' -exec cp {} /app/lib_stage2 \;

# --- STAGE 3: Final Minimal Runtime Image ---
FROM rocm/dev-ubuntu-24.04:7.0-complete AS runtime

# Copy only the compiled binaries and the runtime libraries
RUN mkdir -p /app/bin && mkdir -p /app/lib
COPY --from=llama_builder /workspace/llama.cpp/build/bin/llama-cli /app/bin/
COPY --from=llama_builder /workspace/llama.cpp/build/bin/llama-bench /app/bin/

# Copy ALL shared libraries collected in the build stage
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