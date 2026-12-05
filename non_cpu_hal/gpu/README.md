# GPU kernel compilation

The non-CPU HAL uses JIT compilation by default when built with `WITH_CUDA=ON`
or `WITH_HIP=ON`. NVRTC (CUDA) or hiprtc (HIP) compiles each requested kernel
specialization for the active GPU on first use. Loaded kernels are cached in
memory per GPU context. First use includes compilation overhead; no persistent
disk cache is provided. Device sources are embedded in OpenCV, so installed
builds do not need the source tree.

To compile the HAL kernels ahead of time instead, configure OpenCV with:

```sh
cmake -S /path/to/opencv -B build -DWITH_HIP=ON -DOPENCV_ACCEL_GPU_AOT=ON
# Or use -DWITH_CUDA=ON for CUDA (with the usual opencv_contrib/cudev setup).
```

AOT uses the existing CUDA/HIP architecture settings and requires the device
compiler at build time. It does not require NVRTC/hiprtc. JIT requires the matching
runtime compiler library at build and runtime. CUDA JIT supports OpenCV's minimum
CMake version using the existing FindCUDA toolkit paths on CMake older than 3.17.
HIP JIT does not enable the HIP language or select build-time GPU
architectures; HIP AOT requires CMake 3.21 or newer.

This option affects only the non-CPU HAL kernels. Other CUDA modules retain their
existing build behavior. JIT and AOT compile the same device bodies in the kernel
family headers. The current families are core flip and transpose, including
in-place operations and all supported element sizes.
