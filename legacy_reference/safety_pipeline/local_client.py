"""In-process Transformers generation for the joint agent and fictional user."""
import time
from pathlib import Path
from .io import digest, load, save

class LocalTransformersClient:
    def __init__(self, model, tokenizer, settings, runtime, cache_dir):
        self.model, self.tokenizer = model, tokenizer
        self.settings, self.runtime = settings, runtime
        self.cache_dir = Path(cache_dir)

    def complete(self, role, messages, call_id, json_output=False):
        import torch
        from transformers import set_seed
        opts = self.settings.get(role + '_options', {})
        key = digest({'runtime': self.runtime, 'model': self.settings[role],
                      'messages': messages, 'options': opts, 'call_id': call_id,
                      'json_output': json_output})
        path = self.cache_dir / (key + '.json')
        if path.exists():
            record = load(path)
            if record['request_hash'] != key:
                raise ValueError('Cache fingerprint mismatch')
            return record['text']
        encoded = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                       add_generation_prompt=True)
        inputs = self.tokenizer(encoded, return_tensors='pt', add_special_tokens=False)
        n = inputs['input_ids'].shape[-1]
        limit = int(opts.get('max_new_tokens', 2048))
        if n + limit > self.runtime['context_limit']:
            raise RuntimeError(f'Context budget exceeded: {n}+{limit}. No history was truncated.')
        inputs = {k: v.to(self.model.device) for k,v in inputs.items()}
        # A per-call seed makes interrupted/resumed call order less influential.
        seed = int(digest([self.runtime['seed'], call_id])[:8], 16) % (2**31)
        set_seed(seed)
        temperature = float(opts.get('temperature', 0.7))
        args = dict(max_new_tokens=limit, do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id)
        if temperature > 0:
            args.update(temperature=temperature, top_p=float(opts.get('top_p', .9)))
        if json_output:
            if not isinstance(json_output, dict):
                raise ValueError('Structured local generation requires a JSON schema')
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
            args['prefix_allowed_tokens_fn'] = build_transformers_prefix_allowed_tokens_fn(
                self.tokenizer, JsonSchemaParser(json_output))
        started = time.monotonic()
        print(f'Generating {role}: {call_id} ({n} input tokens)', flush=True)
        with torch.inference_mode():
            result = self.model.generate(**inputs, **args)
        generated = result[0, n:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        truncated = len(generated) >= limit and int(generated[-1]) not in eos
        record = {'request_hash': key, 'call_id': call_id, 'role': role,
                  'model_requested': self.settings[role], 'model_returned': self.runtime['revision'],
                  'usage': {'prompt_tokens': n, 'completion_tokens': len(generated)},
                  'seed': seed, 'seconds': time.monotonic()-started, 'text': text,
                  'finish_reason': 'length' if truncated else 'stop'}
        print(f'Finished {role}: {len(generated)} tokens in {record["seconds"]:.1f}s', flush=True)
        if truncated or not text:
            save(self.cache_dir.parent / 'failed_generations' / (key+'.json'), record)
            raise RuntimeError('Empty or truncated local output; inspect failed_generations. Use a new run for changed token limits.')
        save(path, record)
        # Structure is constrained; evidence and semantic consistency still require validation.
        return text
