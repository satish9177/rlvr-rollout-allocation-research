from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from collector import Prompt
from evaluation import evaluate
from rollout_policy import Response, generate_batch, score_response
from runtime import response_number, verify
from train_arm import main as train_main
from verify_sampling import main as preflight_main


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(previous_threads)


def tiny_model():
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         max_position_embeddings=128, pad_token_id=0, eos_token_id=0, bos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(519)
        return Qwen3ForCausalLM(config)


class PolicyTests(unittest.TestCase):
    def test_actual_generate_scores_match_train_forward_with_eos_and_left_padding(self):
        model = tiny_model()
        model.generation_config.eos_token_id = [0, 1]
        model.generation_config.top_k = 1
        model.generation_config.repetition_penalty = 1.8
        model.generation_config.forced_eos_token_id = 0
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0, decode=lambda ids, **kwargs: str(ids))
        prompts = [(2, 3), (2, 4, 5, 6)] * 8
        rng_before = torch.random.get_rng_state()
        responses, generated = generate_batch(model, tokenizer, prompts, 9, 1234, policy_version=4,
                                              capture_full_scores=True)
        model.train()
        ended = [response for response in responses if not response.truncated]
        self.assertTrue(any(len(response.token_ids) < 9 for response in ended))
        self.assertTrue(any(response.truncated for response in responses))
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        self.assertTrue(torch.isfinite(generated.scores[0]).all())
        self.assertTrue(any(0 in response.token_ids for response in ended))
        self.assertTrue(any(1 in response.token_ids for response in ended))

        with torch.no_grad():
            for row, (prompt, response) in enumerate(zip(prompts, responses, strict=True)):
                tokens = response.token_ids
                self.assertEqual(response.policy_version, 4)
                self.assertFalse(any(token in (0, 1) for token in tokens[:-1]))
                self.assertEqual(tokens[-1] in (0, 1), not response.truncated)
                raw_scores = torch.stack([step[row] for step in generated.scores[:len(tokens)]])
                observed = F.log_softmax(raw_scores, dim=-1)[range(len(tokens)), list(tokens)]
                scored, _ = score_response(model, prompt, tokens)
                torch.testing.assert_close(observed, torch.tensor(response.old_logprobs), atol=1e-6, rtol=0)
                torch.testing.assert_close(scored, observed, atol=2e-6, rtol=0)
            first = responses[0]
            ids = torch.tensor([prompts[0] + first.token_ids])
            unscaled = model(ids, use_cache=False).logits[0, len(prompts[0]) - 1:-1]
            colder = F.log_softmax(unscaled / 0.7, dim=-1)[range(len(first.token_ids)), list(first.token_ids)]
            self.assertGreater((colder - torch.tensor(first.old_logprobs)).abs().max().item(), 0.01)


class EvaluationTests(unittest.TestCase):
    def test_paired_seeds_are_keyed_by_question_and_draw(self):
        prompts = [Prompt('A', 'Level 5', '#### 7', (1,)), Prompt('B', 'Level 3', '#### 7', (2,))]

        def run(order, root_seed, wrong=False):
            draws = {}

            def generate(prompt, seed, greedy):
                prior = draws.setdefault(prompt, [])
                correct = not wrong and (prompt == (1,) or len(prior) == 1)
                prior.append(seed)
                return Response((2, 3), '#### 7' if correct else 'no answer', not greedy)

            return evaluate(order, generate, response_number, verify, eval_seed=root_seed, max_new_tokens=2), draws

        first, seeds = run(prompts, 9)
        second, reordered = run(prompts[::-1], 9, wrong=True)
        _, new_seed = run(prompts, 10)
        self.assertEqual(seeds, reordered)
        self.assertNotEqual(seeds, new_seed)
        self.assertEqual(len({seed for values in seeds.values() for seed in values}), 6)
        self.assertEqual((first['greedy_acc'], first['avg2_acc'], first['pass2_acc']), (0.5, 0.75, 1.0))
        self.assertEqual((first['level5_avg2_acc'], first['generated_tokens']), (1.0, 12))
        self.assertEqual(second['avg2_acc'], 0)
        self.assertEqual(first['questions'][0]['samples'][0]['parsed_answer'], '7')
        self.assertTrue(first['questions'][1]['samples'][1]['truncated'])
        with self.assertRaisesRegex(ValueError, 'unique IDs'):
            run([prompts[0], prompts[0]], 9)


class LocalEntrypointTests(unittest.TestCase):
    def test_cpu_preflight_adapter_reload_and_local_training_artifacts(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            model_path = root / 'tiny-qwen'
            model = tiny_model()
            model.save_pretrained(model_path)
            words = ['<eos>', '<unk>', '<bos>', 'What', 'is', 'one?', 'two?', '####']
            words += [str(i) for i in range(32 - len(words))]
            raw_tokenizer = Tokenizer(WordLevel(vocab={word: i for i, word in enumerate(words)}, unk_token='<unk>'))
            raw_tokenizer.pre_tokenizer = WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tokenizer, pad_token='<eos>',
                                               eos_token='<eos>', unk_token='<unk>', bos_token='<bos>')
            tokenizer.chat_template = '<bos> {{ messages[0]["content"] }} ####'
            tokenizer.save_pretrained(model_path)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'splits': {
                'train': [{'id': 'train1', 'question': 'What is one?', 'level': 'Level 3', 'answer': '#### 1'},
                          {'id': 'train2', 'question': 'What is one plus one?', 'level': 'Level 3', 'answer': '#### 2'}],
                'eval': [{'id': 'heldout', 'question': 'What is two?', 'level': 'Level 5', 'answer': '#### 2'}],
            }}), encoding='utf-8')
            common = ['--model', str(model_path), '--manifest', str(manifest), '--device', 'cpu', '--local-files-only']
            failed_path = root / 'failed-checks.json'

            def score_with_drift(*args, **kwargs):
                logp, entropy = score_response(*args, **kwargs)
                return logp - 0.2, entropy

            with patch('verify_sampling.score_response', side_effect=score_with_drift):
                with self.assertRaisesRegex(RuntimeError, 'Generation/train log-probability mismatch'):
                    preflight_main([*common, '--out', str(failed_path), '--max-new-tokens', '2'])
            failed = json.loads(failed_path.read_text(encoding='utf-8'))
            self.assertEqual(failed['stage'], 'pre_update_sampling')
            self.assertEqual(len(failed['generation_rows']), 8)
            self.assertAlmostEqual(failed['generation_train_forward_mean_abs_logprob_error'], 0.2, places=5)
            self.assertNotIn('optimizer_steps', failed)

            check_path = root / 'checks.json'
            preflight_main([*common, '--out', str(check_path), '--max-new-tokens', '4'])
            checks = json.loads(check_path.read_text(encoding='utf-8'))
            self.assertTrue(checks['all_passed'])
            self.assertEqual(checks['optimizer_steps'], 1)
            self.assertLess(checks['generation_train_forward_max_abs_logprob_error'], 2e-6)
            self.assertLess(checks['post_update_sampling']['generation_train_forward_max_abs_logprob_error'], 2e-6)
            self.assertEqual(checks['post_update_sampling']['generation_seed'], 5678)
            self.assertGreater(checks['trainable_parameter_delta_l2'], 0)
            self.assertEqual(checks['frozen_parameters_with_grad'], 0)
            self.assertLess(checks['adapter_reload_max_abs_logit_error'], 1e-5)

            failed_train = root / 'failed-train'
            with patch('train_arm.update', side_effect=RuntimeError('injected scoring failure')):
                with self.assertRaisesRegex(RuntimeError, 'injected scoring failure'):
                    train_main([*common, '--out-dir', str(failed_train), '--token-budget', '8', '--max-new-tokens',
                                '2', '--eval-max-new-tokens', '2'])
            receipt = json.loads((failed_train / 'steps.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(receipt['update_status'], 'failed')
            self.assertEqual(receipt['generated_rollouts'], 4)
            self.assertLessEqual(receipt['generated_tokens'], 8)

            seeds = []
            for arm in ('fixed_grpo', 'dapo_ds_grpo', 'sara_n23_grpo'):
                out = root / arm
                train_main([*common, '--out-dir', str(out), '--arm', arm, '--wave-size', '1', '--gen-batch-size',
                            '4', '--token-budget', '26', '--max-new-tokens', '2', '--eval-max-new-tokens', '2'])
                config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
                summary = json.loads((out / 'run_summary.json').read_text(encoding='utf-8'))
                steps = [json.loads(line) for line in (out / 'steps.jsonl').read_text(encoding='utf-8').splitlines()]
                self.assertEqual(config['manifest_sha256'], checks['manifest_sha256'])
                self.assertEqual(summary['charged_training_tokens'], sum(step['generated_tokens'] for step in steps))
                self.assertLessEqual(summary['charged_training_tokens'], 26)
                self.assertLess(summary['unused_training_tokens'], 8)
                self.assertTrue((out / 'ckpt_final' / 'adapter_model.safetensors').is_file())
                for name in ('baseline', 'final'):
                    question, = json.loads((out / f'eval_{name}.json').read_text(encoding='utf-8'))['questions']
                    self.assertEqual(question['id'], 'heldout')
                    seeds.append([draw['seed'] for draw in question['samples']])
            self.assertTrue(all(pair == seeds[0] for pair in seeds))
