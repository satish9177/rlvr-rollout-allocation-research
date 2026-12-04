"""A deliberately small, PEFT-file-compatible Q projection adapter."""

from pathlib import Path
import os
import tempfile

from contract import Policy, VERSION
from infra_v1 import digest, file_sha, read_json, write_json

RANK = 4
STEM = 'base_model.model.model.layers.0.self_attn.q_proj'
CONFIG = dict(r=RANK, lora_alpha=RANK, target_modules=['q_proj'], bias='none',
              peft_type='LORA', task_type='CAUSAL_LM', lora_dropout=0.0)
KEYS = (f'{STEM}.lora_A.weight', f'{STEM}.lora_B.weight')
FILES = ('adapter_config.json', 'adapter_model.safetensors')


def _hashes(path):
    return {name: file_sha(path / name) for name in FILES}


def publish(torch, root, base, version, tensors=None):
    from safetensors.torch import save_file

    path = root / f'v{version:03}'
    if path.exists():
        raise FileExistsError(path)
    if tensors is None:
        if version not in (0, 1):
            raise ValueError('Only the two preregistered synthetic fixtures can be generated')
        generator = torch.Generator(device='cpu').manual_seed(10374)
        a = .08 * torch.randn(RANK, 1024, generator=generator)
        b = .12 * torch.randn(2048, RANK, generator=generator) if version else torch.zeros(2048, RANK)
        tensors = (a, b)
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / 'adapter'
        staged.mkdir()
        write_json(staged / FILES[0], CONFIG)
        state = {key: t.detach().float().cpu().contiguous() for key, t in zip(KEYS, tensors, strict=True)}
        save_file(state, staged / FILES[1], metadata={'format': 'pt'})
        with (staged / FILES[1]).open('rb') as stream:
            os.fsync(stream.fileno())
        hashes = _hashes(staged)
        policy = Policy(version, base, digest(hashes))
        write_json(staged / 'policy.json', dict(protocol=VERSION, policy=policy.receipt(), sha256=hashes))
        staged.rename(path)
        fd = os.open(root, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return path, policy


def inspect(path, base):
    receipt = read_json(path / 'policy.json')
    policy = Policy(**receipt['policy'])
    hashes = _hashes(path)
    if (receipt['protocol'] != VERSION or policy.base != base or policy.version < 0
            or hashes != receipt['sha256'] or policy.adapter != digest(hashes)
            or read_json(path / FILES[0]) != CONFIG):
        raise ValueError('Adapter identity, base, or configuration differs')
    return policy


def attach(torch, model, path, base, trainable=False):
    from safetensors.torch import load_file

    policy = inspect(path, base)
    state = load_file(path / FILES[1], device='cpu')
    a, b = [state[k] for k in KEYS]
    attention = model.model.layers[0].self_attn
    original = attention.q_proj
    if (set(state) != set(KEYS) or a.shape != (RANK, original.in_features)
            or b.shape != (original.out_features, RANK) or
            not all(torch.isfinite(t).all().item() for t in (a, b))):
        raise ValueError('Invalid adapter tensors for the frozen Q projection')

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = original
            self.a = torch.nn.Parameter(a.to(original.weight.device), requires_grad=trainable)
            self.b = torch.nn.Parameter(b.to(original.weight.device), requires_grad=trainable)

        def forward(self, features):
            linear = torch.nn.functional.linear
            return self.base(features) + linear(linear(features, self.a.to(features.dtype)), self.b.to(features.dtype))

    model.requires_grad_(False)
    attention.q_proj = Projection()
    return policy, (attention.q_proj.a, attention.q_proj.b)
