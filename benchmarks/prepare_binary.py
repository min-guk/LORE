"""Render QUAIL-B single-filter and single-join prompts for a local model check."""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import pyarrow.parquet as pq
from quail_b import get_query, rendering
from quail_b.substrait import ColumnTest, Filter, Join


# quail/specs/prompts.py and quail-planner's "ai-if" layout at 9c11014.
QWEN3_OPEN = ("<|im_start|>system\nYou are an expert at text analysis<|im_end|>\n"
              "<|im_start|>user\n")
QWEN3_CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_group(query, op, prefix, suffixes, prompt_format):
    if prompt_format == "raw":
        return dict(query=query, prefix=prefix, suffixes=suffixes)
    if prompt_format != "quail-qwen3" or not prefix.startswith(rendering.SHARED_PRE):
        raise ValueError("Expected a Quail Qwen3 document-first prompt")
    parts = []
    for suffix in suffixes:
        if isinstance(op, Join):
            frame = rendering.render_join_frame(op.prompt, 0)
            label = rendering.join_label(1)
            cue = rendering.ANSWER_CUE
            if not suffix.startswith(frame + label) or not suffix.endswith(cue):
                raise ValueError("Cannot find join prompt segments")
            partner = suffix[len(frame) + len(label):-len(cue)]
            parts.append([frame, label, partner, cue + QWEN3_CLOSE])
        else:
            parts.append([suffix + QWEN3_CLOSE])
    return dict(query=query, prompt_format=prompt_format,
                prefix_parts=[QWEN3_OPEN + rendering.SHARED_PRE, prefix[len(rendering.SHARED_PRE):]],
                suffix_parts=parts)


def render(spec, root, limit, shortest=False, prompt_format="raw"):
    info = spec.info
    tables = {rel.alias: pq.read_table(root / f"{rel.table}.parquet").to_pandas()
              for rel in info.relations}
    cols = {rel.alias: rel.text_column for rel in info.relations}
    operations = []
    for op in info.operators:
        if isinstance(op, ColumnTest) and op.comparison == "=":
            df = tables[op.relation]
            tables[op.relation] = df[df[op.column] == op.value]
        else:
            operations.append(op)
    if len(operations) != 1 or info.tail or not isinstance(operations[0], (Filter, Join)):
        raise ValueError("Expected a single binary operator with optional equality predicates")
    op = operations[0]
    if isinstance(op, Filter):
        texts = tables[op.relation][cols[op.relation]]
        if shortest:
            texts = sorted(texts, key=len)
        rows = ((text, rendering.render_filter_prompt(op.prompt, text))
                for text in texts)
    else:
        a, b = op.relations
        lhs, rhs = tables[a].add_prefix("a."), tables[b].add_prefix("b.")
        if op.on:
            lk = ["a." + x for x, _ in op.on]
            rk = ["b." + y for _, y in op.on]
            joined = lhs.dropna(subset=lk).merge(rhs.dropna(subset=rk), left_on=lk, right_on=rk)
            pairs = zip(joined["a." + cols[a]], joined["b." + cols[b]])
        else:
            pairs = ((x, y) for x in tables[a][cols[a]] for y in tables[b][cols[b]])
        rows = ((x, rendering.render_join_prompt(op.prompt, (x, y))) for x, y in pairs)
    groups = OrderedDict()
    for i, (text, prompt) in enumerate(rows):
        if limit and i >= limit:
            break
        prefix = rendering.SHARED_PRE + text
        if not prompt.startswith(prefix):
            raise ValueError("Renderer did not produce a document-first prompt")
        groups.setdefault(prefix, []).append(prompt[len(prefix):])
    return [format_group(spec.id, op, p, s, prompt_format) for p, s in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--queries", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=0, help="First N eligible rows per query, 0 for all")
    parser.add_argument("--shortest-filter", action="store_true", help="Select shortest filter inputs first")
    parser.add_argument("--prompt-format", choices=("raw", "quail-qwen3"), default="raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be non-negative")
    records = [r for qid in args.queries for r in render(
        get_query(qid), args.data, args.limit, args.shortest_filter, args.prompt_format)]
    if not records:
        parser.error("No inputs")
    with args.output.open("x") as stream:
        json.dump(records, stream)


if __name__ == "__main__":
    main()
