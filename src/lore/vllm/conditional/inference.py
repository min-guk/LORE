"""QUAIL-B prompt rendering and vLLM execution with request-scoped join plans."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from copy import copy
from functools import lru_cache

from quail_b import rendering
from quail_b.substrait import Filter, Join

from lore.integrations.conditional_joins import Executor, Query, aliases

# quail/specs/prompts.py and quail-planner's "ai-if" layout at 9c11014.
QWEN3_OPEN = "<|im_start|>system\nYou are an expert at text analysis<|im_end|>\n<|im_start|>user\n"
QWEN3_CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Prompts:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.encode = lru_cache(maxsize=32768)(
            lambda text: tokenizer.encode(text, add_special_tokens=False)
        )
        self.head = self.encode(QWEN3_OPEN + rendering.SHARED_PRE)
        self.true, self.false = rendering.true_false_ids(tokenizer)
        if not self.true or not self.false or self.true & self.false:
            raise ValueError("Ambiguous TRUE/FALSE tokens")
        self.choices = sorted(self.true | self.false)

    def prefix(self, doc):
        return self.head + self.encode(doc or "")

    def request(self, op, doc, partner=None):
        encode = self.encode
        if isinstance(op, Join):
            tail = (
                encode(rendering.render_join_frame(op.prompt, 0))
                + encode(rendering.join_label(1))
                + encode(partner)
                + encode(rendering.ANSWER_CUE + QWEN3_CLOSE)
            )
        elif isinstance(op, Filter):
            raw = rendering.render_filter_prompt(op.prompt, "")
            if not raw.startswith(rendering.SHARED_PRE):
                raise ValueError("Expected document-first prompts")
            tail = encode(raw[len(rendering.SHARED_PRE) :] + QWEN3_CLOSE)
        else:
            raise TypeError(op)
        return {"prompt_token_ids": self.prefix(doc) + tail}

    def params(self, op):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=0, max_tokens=1, allowed_token_ids=self.choices, detokenize=False
        )

    def decode(self, op, out, doc):
        [token] = out.token_ids
        if token not in self.choices:
            raise ValueError("Invalid binary token")
        return token in self.true


def metadata(keys, hints, phase, submitted, seen, resumed):
    """Subtract the submitted request group once, then retire its forecast."""
    for key in keys:
        anchor = key[0]
        hint = hints[anchor]
        due = max(0, hint["future_s"] - submitted[anchor]) if anchor not in seen else 0.0
        resume = phase == "resume" and anchor not in resumed
        if resume:
            resumed.add(anchor)
        seen.add(anchor)
        yield {
            "mode": hint["mode"],
            "cuts": hint["cuts"],
            "end": hint["end"],
            "pending_s": due,
            "resume": resume,
        }


def prefix_budget(llm):
    """Read the initialized APC capacity, without changing scheduler limits."""
    cfg = getattr(getattr(llm, "llm_engine", None), "vllm_config", None)
    cache = getattr(cfg, "cache_config", None)
    if not getattr(cache, "enable_prefix_caching", False):
        return None
    block = cache.block_size
    tokens = getattr(cache, "kv_cache_size_tokens", None)
    if not tokens:
        tokens = (getattr(cache, "num_gpu_blocks", None) or 0) * block
    if not tokens:
        return None
    # Reserve a scheduler step for suffix tokens, an incomplete prefix and
    # a partial last block per sequence, and the engine's null page. This is
    # an admission estimate, not a guarantee that a prefix will stay resident.
    sched = cfg.scheduler_config
    reserve = sched.max_num_batched_tokens + 2 * (block - 1) * sched.max_num_seqs + block
    return max(block, (tokens - reserve) // block * block)


class Inference:
    def __init__(self, llm, prompts, query, p, labels=None):
        self.llm, self.prompts, self.query, self.p, self.labels = llm, prompts, query, p, labels
        self.stats = Counter()
        self.prefix_budget = prefix_budget(llm)
        if self.prefix_budget is not None:
            self.stats["prefix_budget"] = self.prefix_budget
        self.current = None
        self.resumed = set()
        self.events = []
        self.dispatch = hashlib.sha256()

    def __call__(self, op, keys, hints, phase):
        if hints is not self.current:
            self.current = hints
            self.seen = set()
            self.resumed = set()
        self.dispatch.update(json.dumps([op.id, phase, keys]).encode())
        submitted = Counter()
        inputs = []
        for key in keys:
            text = [self.query.docs[a][i] or "" for a, i in zip(aliases(op), key, strict=True)]
            ids = self.prompts.request(op, *text)
            n = hints[key[0]]["end"]
            tail = len(ids["prompt_token_ids"]) - n
            submitted[key[0]] += self.p.suffix(n, tail, tail * tail) / self.p.units
            inputs.append(ids)
        base = self.prompts.params(op)
        params = []
        for hint in metadata(keys, hints, phase, submitted, self.seen, self.resumed):
            param = copy(base)
            param.extra_args = {"kv_transfer_params": {"lore_join": hint}}
            params.append(param)
        start = time.perf_counter()
        outputs = self.llm.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        actual = [self.prompts.decode(op, o.outputs[0], "") for o in outputs]
        if len(actual) != len(keys):
            raise RuntimeError("Incomplete inference")
        tokens = sum(len(x["prompt_token_ids"]) for x in inputs)
        self.stats.update(
            generate_s=elapsed,
            generations=len(keys),
            prompt_tokens=tokens,
            generate_batches=1,
            **{phase + "_s": elapsed},
        )
        self.events.append((op.id, phase, len(keys), tokens, elapsed))
        if self.labels is None:
            return actual
        fixed = self.labels(op, keys, hints, phase)
        self.stats["label_disagreements"] += sum(i != j for i, j in zip(actual, fixed, strict=True))
        return fixed


def execute_join(spec, tables, llm, tokenizer, profile):
    """Run live inference with the calibrated conditional connector and return ID factors and metrics."""
    config = llm.llm_engine.vllm_config.kv_transfer_config
    if (
        config is None
        or config.kv_connector != "ConditionalJoinConnectorV1"
        or (config.kv_connector_extra_config or {}).get("profile") != vars(profile)
    ):
        raise ValueError("Build the engine with join_engine_options and the same cost profile")
    prompts = Prompts(tokenizer)
    query = Query(spec, tables, prompts)
    predict = Inference(llm, prompts, query, profile)
    executor = Executor(query, profile, predict)
    metrics = executor.run()
    return executor.factors, metrics
