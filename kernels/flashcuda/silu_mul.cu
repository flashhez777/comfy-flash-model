#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__global__ void flashcuda_silu_mul_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ gate,
    scalar_t* __restrict__ output,
    int64_t count
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float value = static_cast<float>(input[index]);
    const float gate_value = static_cast<float>(gate[index]);
    const float sigmoid = 1.0f / (1.0f + expf(-value));
    output[index] = static_cast<scalar_t>((value * sigmoid) * gate_value);
}

torch::Tensor flashcuda_silu_mul_cuda(torch::Tensor input, torch::Tensor gate) {
    c10::cuda::CUDAGuard device_guard(input.device());
    auto output = torch::empty_like(input);
    const int64_t count = input.numel();
    if (count == 0) return output;

    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, input.scalar_type(), "flashcuda_silu_mul", [&] {
            flashcuda_silu_mul_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                gate.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                count
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
