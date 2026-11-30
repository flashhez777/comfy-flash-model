#include <torch/extension.h>

torch::Tensor flashcuda_silu_mul_cuda(torch::Tensor input, torch::Tensor gate);

torch::Tensor flashcuda_silu_mul(torch::Tensor input, torch::Tensor gate) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(gate.is_cuda(), "gate must be a CUDA tensor");
    TORCH_CHECK(input.device() == gate.device(), "input and gate must use the same CUDA device");
    TORCH_CHECK(input.scalar_type() == gate.scalar_type(), "input and gate must use the same dtype");
    TORCH_CHECK(input.sizes() == gate.sizes(), "input and gate must have identical shapes");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(gate.is_contiguous(), "gate must be contiguous");
    TORCH_CHECK(
        input.scalar_type() == at::kHalf ||
        input.scalar_type() == at::kBFloat16 ||
        input.scalar_type() == at::kFloat,
        "supported dtypes are FP16, BF16 and FP32"
    );
    return flashcuda_silu_mul_cuda(input, gate);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("silu_mul", &flashcuda_silu_mul, "FlashCUDA fused SiLU(input) * gate");
}
