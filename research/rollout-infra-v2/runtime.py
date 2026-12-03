"""Portable model, data, and artifact setup shared by the trainer and preflight."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from peft import LoraConfig, __version__ as peft_version, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from collector import Prompt
from rollout_policy import prompt_tokens
from sampling_contract import BF16_MEAN_LOGPROB_ATOL, default_logprob_atol


HERE = Path(__file__).resolve().parent
MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
MANIFEST = HERE.parent / 'sara-grpo-training' / 'manifest.json'
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

sys.path.append(str(HERE.parent / 'experiments'))
from verifier import response_number, verify


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError('expected a finite positive number')
    return result


def add_model_args(parser, *, allow_float16=False):
    parser.add_argument('--model', default=MODEL, help='Hugging Face model ID or local Qwen model directory')
    parser.add_argument('--revision', help='Defaults to the frozen Version 1 revision for the default model')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    dtypes = ('auto', 'float32', 'bfloat16', 'float16') if allow_float16 else ('auto', 'float32', 'bfloat16')
    parser.add_argument('--dtype', choices=dtypes, default='auto')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--logprob-atol', type=positive_float, help='Default 0.0001 in FP32 and 0.05 in reduced precision')


def load_model(args):
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('The requested CUDA device is unavailable')
    dtype_name = args.dtype
    if dtype_name == 'auto':
        dtype_name = 'bfloat16' if device == 'cuda' and torch.cuda.is_bf16_supported() else 'float32'
    if dtype_name == 'bfloat16' and device == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This CUDA device needs --dtype float32')
    revision = args.revision or (REVISION if args.model == MODEL else None)
    kwargs = {'revision': revision, 'cache_dir': args.cache_dir, 'local_files_only': args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, dtype_name), attn_implementation='sdpa', **kwargs,
    ).to(device)
    if base.config.model_type != 'qwen3':
        raise ValueError('Phase 1 supports Qwen3 causal language models and their chat template')
    tolerance = args.logprob_atol
    if tolerance is None:
        tolerance = default_logprob_atol(dtype_name)
    return base, tokenizer, {
        'model': args.model, 'model_revision': getattr(base.config, '_commit_hash', None) or revision,
        'device': device, 'dtype': dtype_name, 'logprob_atol': tolerance,
        'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
        'logprob_mean_atol': min(tolerance, BF16_MEAN_LOGPROB_ATOL),
        'torch_version': str(torch.__version__), 'transformers_version': transformers_version,
        'peft_version': peft_version,
    }


def attach_adapter(base, seed):
    torch.manual_seed(seed)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS,
                      bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(base, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def load_manifest(path):
    raw = path.read_bytes()
    split = json.loads(raw)['splits']
    ids = [row['id'] for rows in (split['train'], split['eval']) for row in rows]
    if not split['train'] or not split['eval'] or len(ids) != len(set(ids)):
        raise ValueError('Expected nonempty, disjoint train/eval splits with unique IDs')
    return split, hashlib.sha256(raw).hexdigest()


def prepare_prompts(tokenizer, rows):
    return [Prompt(row['id'], row['level'], row['answer'], prompt_tokens(tokenizer, row['question'])) for row in rows]


def write_json(path, record):
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    scratch.replace(path)
