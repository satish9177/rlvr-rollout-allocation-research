"""Paired evaluation with common question/draw seeds and inspectable outcomes."""

from statistics import mean

from rollout_policy import stable_seed
from sampling_contract import EVAL_SAMPLING, EVAL_SEED_TAG


DEFAULT_EVAL_SEED = 20261203


def evaluate(prompts, generate_one, parse_answer, verify, *, eval_seed, max_new_tokens):
    prompt_ids = [prompt.id for prompt in prompts]
    if not prompt_ids or len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError('Evaluation requires nonempty prompts with unique IDs')

    def draw(prompt, draw_id, greedy):
        seed = stable_seed(f'{EVAL_SEED_TAG}:{eval_seed}:{prompt.id}:{draw_id}')
        response = generate_one(prompt.token_ids, seed, greedy)
        parsed = parse_answer(response.text)
        return {
            'seed': seed,
            'correct': bool(verify(response.text, prompt.answer)),
            'parsed_answer': str(parsed) if parsed is not None else None,
            'generated_tokens': len(response.token_ids),
            'token_ids': response.token_ids,
            'truncated': response.truncated,
            'text': response.text,
        }

    questions = []
    for prompt in prompts:
        questions.append({
            'id': prompt.id, 'level': prompt.level, 'reference_answer': prompt.answer,
            'greedy': draw(prompt, 'greedy', True),
            'samples': [draw(prompt, i, False) for i in range(2)],
        })
    greedy = [row['greedy'] for row in questions]
    samples = [result for row in questions for result in row['samples']]
    level5 = [row for row in questions if row['level'] == 'Level 5']
    return {
        'eval_seed': eval_seed,
        'decoding': {**EVAL_SAMPLING, 'max_new_tokens': max_new_tokens, 'samples': 2},
        'eval_prompts': len(questions),
        'greedy_acc': mean(row['correct'] for row in greedy),
        'avg2_acc': mean(row['correct'] for row in samples),
        'pass2_acc': mean(any(draw['correct'] for draw in row['samples']) for row in questions),
        'level5_greedy_acc': mean(row['greedy']['correct'] for row in level5) if level5 else None,
        'level5_avg2_acc': mean(draw['correct'] for row in level5 for draw in row['samples']) if level5 else None,
        'greedy_parsed_rate': mean(row['parsed_answer'] is not None for row in greedy),
        'greedy_truncated_rate': mean(row['truncated'] for row in greedy),
        'samp_parsed_rate': mean(row['parsed_answer'] is not None for row in samples),
        'samp_truncated_rate': mean(row['truncated'] for row in samples),
        'samp_mean_tokens': mean(row['generated_tokens'] for row in samples),
        'generated_tokens': sum(row['generated_tokens'] for row in greedy + samples),
        'questions': questions,
    }
