"""Create separate V2 trainer from pinned V1 source; never overwrite V1 or V2."""
import ast
from pathlib import Path

ROOT = Path('research/rollout-infra-v2')
V1 = Path('research/sara-grpo-training/train_arm.py')


def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'V1 source differs; expected one occurrence of {old[:90]!r}')
    return s.replace(old, new, 1)


def build(source):
    s = source
    s = replace_once(s, 'import qualia\n', 'from sampling_contract import TRAIN_SAMPLING, EVAL_SAMPLING, EVAL_SEED_TAG\n')
    s = replace_once(s, 'batch_size, seed_base):', 'batch_size, seed_base, evaluation=False):')
    s = replace_once(s, "enc = tokenizer(chunk, return_tensors='pt', padding=True).to(device)", "enc = tokenizer(chunk, return_tensors='pt', padding=True, add_special_tokens=False).to(device)")
    s = replace_once(s, '**enc, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,', '**enc, **(EVAL_SAMPLING if evaluation else TRAIN_SAMPLING),')
    for n in (0, 1):
        s = replace_once(s, f"seed_base=f'{{tag}}:samp{n}'", f"seed_base=f'{{EVAL_SEED_TAG}}:samp{n}', evaluation=True")
    s = replace_once(s, "        'eval_prompts': n,", "        'eval_prompts': n,\n        'evaluation_seed_tag': EVAL_SEED_TAG,\n        'per_prompt': [{'id': row['id'], 'level': row['level'], 'greedy_correct': greedy_corr[i], 'sample_correct': [s0_corr[i], s1_corr[i]], 'greedy': greedy_res[i], 'samples': [s0_res[i], s1_res[i]]} for i, row in enumerate(eval_rows)],")
    s = replace_once(s, "default='research/sara-grpo-training/baseline_eval.json'", "default='research/rollout-infra-v2/baseline_eval.json'")
    s = replace_once(s, "default='research/sara-grpo-training/runs'", "default='research/rollout-infra-v2/runs'")
    # Strip V1 Qualia table writes, keeping local JSON artifacts. AST identifies complete statements.
    tree = ast.parse(s)
    edits = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expr, ast.Assign)):
            txt = ast.get_source_segment(s, node) or ''
            if 'asyncio.run(' in txt and 'qualia.table(' in txt:
                edits.append((node.lineno, node.end_lineno, 'receipt = {"claim_id": None}' if isinstance(node, ast.Assign) else 'pass'))
    if len(edits) != 5:
        raise ValueError(f'Expected 5 Qualia table calls, got {len(edits)}')
    lines = s.splitlines(keepends=True)
    for start, end, replacement in sorted(edits, reverse=True):
        indent = lines[start-1][:len(lines[start-1])-len(lines[start-1].lstrip())]
        lines[start-1:end] = [indent + replacement + '\n']
    s = ''.join(lines)
    s = replace_once(s, "    t_ids = json.loads(Path('research/sara-grpo-training/table_ids.json').read_text())\n    steps_table_id = t_ids['steps_table_id']\n    runs_table_id = t_ids['runs_table_id']", "    gate = json.loads(Path('research/rollout-infra-v2/sampling_preflight.json').read_text())\n    if not (gate.get('all_passed') and gate.get('model') == MODEL and gate.get('revision') == REVISION and gate.get('sampling') == TRAIN_SAMPLING):\n        raise RuntimeError('Sampling preflight missing or failed')\n    if not Path(args.baseline_json).exists():\n        raise RuntimeError('Run V2 baseline evaluation first')")
    s = replace_once(s, "    run_dir.mkdir(parents=True, exist_ok=True)", "    run_dir.mkdir(parents=True, exist_ok=False)")
    # Guard against launching expensive formal training before remaining collector fixes.
    s = replace_once(s, "    args = parser.parse_args()", "    parser.add_argument('--allow-development-training', action='store_true', help='Only for bounded development smoke tests; not formal experiments')\n    args = parser.parse_args()\n    if not args.baseline_eval_only and not args.allow_development_training:\n        parser.error('V2 collector repairs are pending. Formal training is blocked.')")
    if 'qualia.table(' in s:
        raise ValueError('Unexpected Qualia table write remains')
    ast.parse(s)
    return s


def main():
    out = ROOT / 'train_arm.py'
    transformed = build(V1.read_text())
    with out.open('x') as f:
        f.write(transformed)
    print(f'Created {out}; V1 unchanged.')

if __name__ == '__main__':
    main()
