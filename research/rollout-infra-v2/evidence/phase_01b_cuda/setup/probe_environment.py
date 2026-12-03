import json
import platform
import sys

import peft
import torch
import transformers


device = torch.device('cuda:0')
properties = torch.cuda.get_device_properties(device)
free, total = torch.cuda.mem_get_info(device)
operand = (torch.arange(1024, dtype=torch.float32, device=device).reshape(32, 32) / 1024).bfloat16()
product = operand @ operand.T
q = (operand.reshape(1, 2, 32, 16) / 2).detach().requires_grad_()
attention = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
attention.float().square().mean().backward()
torch.cuda.synchronize(device)
if not torch.isfinite(product).all() or not torch.isfinite(q.grad).all() or not q.grad.abs().sum().item():
    raise RuntimeError('CUDA BF16 kernel check failed')

print(json.dumps({
    'python': sys.version,
    'windows': platform.platform(),
    'torch': str(torch.__version__),
    'torch_cuda_runtime': torch.version.cuda,
    'torch_architectures': torch.cuda.get_arch_list(),
    'torch_cuda_available': torch.cuda.is_available(),
    'transformers': transformers.__version__,
    'peft': peft.__version__,
    'cudnn': torch.backends.cudnn.version(),
    'gpu': properties.name,
    'compute_capability': torch.cuda.get_device_capability(device),
    'native_bf16': torch.cuda.is_bf16_supported(including_emulation=False),
    'free_bytes_after_cuda_context': free,
    'total_bytes': total,
    'gpu_sm_count': properties.multi_processor_count,
    'fp32_matmul_tf32_default': torch.backends.cuda.matmul.allow_tf32,
    'bf16_reduced_precision_reduction_default': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    'flash_attention_compiled': torch.backends.cuda.is_flash_attention_available(),
    'bf16_matmul_dtype': str(product.dtype),
    'bf16_matmul_checksum': product.float().sum().item(),
    'bf16_causal_sdpa_backward_grad_l2': q.grad.float().norm().item(),
}, indent=2))
