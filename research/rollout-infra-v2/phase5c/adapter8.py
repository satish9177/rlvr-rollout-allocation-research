"""Rank-8 PEFT-key-compatible LoRA on q_proj and v_proj of Qwen3 layers 20-27."""

import os
from pathlib import Path
import tempfile

from contract import Policy
from infra_v1 import digest, file_sha, read_json, write_json

VERSION = 'phase5c-lora-r8-qv-l20-27-v1'
RANK = ALPHA = 8
LAYERS = tuple(range(20, 28))
PROJECTIONS = ('q_proj', 'v_proj')
SHAPES = {'q_proj': (1024, 2048), 'v_proj': (1024, 1024)}
TRAINABLE = 327_680
CONFIG = dict(r=RANK, lora_alpha=ALPHA, target_modules=list(PROJECTIONS), layers_to_transform=list(LAYERS),
              bias='none', peft_type='LORA', task_type='CAUSAL_LM', lora_dropout=0.0)
MODULES = tuple((layer, name) for layer in LAYERS for name in PROJECTIONS)
KEYS = tuple(f'base_model.model.model.layers.{layer}.self_attn.{name}.lora_{factor}.weight'
             for layer, name in MODULES for factor in 'AB')
FILES = ('adapter_config.json', 'adapter_model.safetensors')


def fixture(torch, kind):
    """Standard LoRA start (random A, zero B) or the preregistered finite nonzero synthetic adapter."""
    if kind not in ('zero', 'synthetic'):
        raise ValueError(kind)
    generator = torch.Generator(device='cpu').manual_seed(10374)
    tensors = []
    for _, name in MODULES:
        fan_in, fan_out = SHAPES[name]
        a = .08 * torch.randn(RANK, fan_in, generator=generator)
        b = .02 * torch.randn(fan_out, RANK, generator=generator) if kind == 'synthetic' else torch.zeros(fan_out, RANK)
        tensors += [a, b]
    return tensors


def _hashes(path):
    return {name: file_sha(path / name) for name in FILES}


def publish(torch, root, base, version, tensors):
    from safetensors.torch import save_file

    path = root / f'v{version:03}'
    if path.exists():
        raise FileExistsError(path)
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


def load(torch, path):
    from safetensors.torch import load_file

    state = load_file(path / FILES[1], device='cpu')
    if set(state) != set(KEYS):
        raise ValueError('Adapter keys differ from the frozen placement')
    return [state[key] for key in KEYS]


def attach(torch, model, path, base, trainable=False):
    policy = inspect(path, base)
    tensors = load(torch, path)

    class Projection(torch.nn.Module):
        def __init__(self, original, a, b):
            super().__init__()
            self.base = original
            self.a = torch.nn.Parameter(a.to(original.weight.device), requires_grad=trainable)
            self.b = torch.nn.Parameter(b.to(original.weight.device), requires_grad=trainable)

        def forward(self, features):
            linear = torch.nn.functional.linear
            # alpha / rank is exactly one, so no scaling multiply enters the graph.
            return self.base(features) + linear(linear(features, self.a.to(features.dtype)), self.b.to(features.dtype))

    model.requires_grad_(False)
    parameters = []
    for index, (layer, name) in enumerate(MODULES):
        attention = model.model.layers[layer].self_attn
        original = getattr(attention, name)
        a, b = tensors[2*index], tensors[2*index+1]
        if (original.bias is not None or a.shape != (RANK, original.in_features)
                or b.shape != (original.out_features, RANK)
                or (original.in_features, original.out_features) != SHAPES[name]
                or not all(torch.isfinite(t).all().item() for t in (a, b))):
            raise ValueError('Invalid adapter tensors for the frozen projection')
        wrapped = Projection(original, a, b)
        setattr(attention, name, wrapped)
        parameters += [wrapped.a, wrapped.b]
    if sum(p.numel() for p in parameters) != TRAINABLE:
        raise ValueError('Trainable scalar count differs from 327,680')
    live = {id(p) for p in model.parameters() if p.requires_grad}
    if live != ({id(p) for p in parameters} if trainable else set()):
        raise ValueError('Only the frozen adapter placement may be trainable')
    return policy, parameters


def reload(torch, path, policy, parameters):
    if inspect(path, policy.base) != policy:
        raise RuntimeError('Published version differs from expected policy')
    with torch.no_grad():
        for parameter, tensor in zip(parameters, load(torch, path), strict=True):
            tensor = tensor.to(parameter.device)
            parameter.copy_(tensor)
            if not torch.equal(tensor, parameter):
                raise RuntimeError('Adapter readback differs')
