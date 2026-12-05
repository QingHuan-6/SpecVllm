"""在固定的 MMLU 题目上用四选一 logits 比较稠密权重与 W4A16/W8A8。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from nanovllm import LLM
from nanovllm.engine.sequence import Sequence


LABELS = "ABCD"


def format_question(row, *, answered):
    choices = "\n".join(f"{label}. {option}" for label, option in zip(LABELS, row["choices"], strict=True))
    answer = f" {LABELS[row['answer']]}\n\n" if answered else ""
    return f"{row['question']}\n{choices}\nAnswer:{answer}"


def build_examples(test, dev, shots, per_subject, seed):
    training = defaultdict(list)
    for row in dev:
        training[row["subject"]].append(row)
    groups = defaultdict(list)
    for row_id, row in enumerate(test):
        groups[row["subject"]].append((row_id, row))
    for subject, entries in sorted(groups.items()):
        if len(training[subject]) < shots:
            raise ValueError(f"{subject} has too few demonstration examples")
        subject_name = subject.replace("_", " ")
        introduction = f"The following are multiple choice questions (with answers) about {subject_name}.\n\n"
        demonstrations = "".join(format_question(row, answered=True) for row in training[subject][:shots])
        if per_subject and len(entries) > per_subject:
            rng = random.Random(f"mmlu:{seed}:{subject}")
            entries = sorted(rng.sample(entries, per_subject))
        for row_id, row in entries:
            yield row_id, subject, introduction + demonstrations + format_question(row, answered=False), row["answer"]


def batches(examples, batch_size, token_budget):
    current = []
    tokens = 0
    for example in examples:
        length = len(example[2])
        if length > token_budget:
            raise ValueError(f"MMLU row {example[0]} needs {length} tokens, above the batch token budget")
        if current and (len(current) == batch_size or tokens + length > token_budget):
            yield current
            current, tokens = [], 0
        current.append(example)
        tokens += length
    if current:
        yield current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--per-subject", type=int, default=8, help="填 0 运行完整测试集")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--model-dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--weight-quantization", choices=("auto", "w8a8"), default="auto")
    parser.add_argument("--awq-dense-model", type=Path)
    parser.add_argument("--awq-dense-layers", nargs="+", type=int, default=[])
    args = parser.parse_args()
    if min(args.shots, args.per_subject) < 0 or min(args.batch_size, args.token_budget) < 1:
        parser.error("Use nonnegative shot and subject counts and positive batch budgets")

    import pyarrow.parquet as parquet

    test = parquet.read_table(args.test, columns=["subject", "question", "choices", "answer"]).to_pylist()
    dev = parquet.read_table(args.dev, columns=["subject", "question", "choices", "answer"]).to_pylist()
    engine = LLM(
        str(args.model.expanduser()), max_model_len=args.token_budget, max_num_batched_tokens=args.token_budget,
        max_num_seqs=args.batch_size, enforce_eager=True, model_dtype=args.model_dtype,
        weight_quantization=args.weight_quantization, gpu_memory_utilization=0.9,
        awq_dense_model=str(args.awq_dense_model.expanduser()) if args.awq_dense_model else None,
        awq_dense_layers=tuple(args.awq_dense_layers),
        max_kv_cache_blocks=(args.token_budget + 255) // 256 + args.batch_size,
    )
    tokenizer = engine.tokenizer
    labels = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in LABELS]
    if any(len(tokens) != 1 for tokens in labels):
        raise ValueError("The scoring path requires one token per answer label")
    label_ids = [tokens[0] for tokens in labels]
    runner = engine.model_runner
    blocks = engine.scheduler.block_manager
    examples = ((i, subject, tokenizer.encode(text, add_special_tokens=False), label)
                for i, subject, text, label in build_examples(test, dev, args.shots, args.per_subject, args.seed))
    for batch in batches(examples, args.batch_size, args.token_budget):
        states = []
        try:
            for _, _, ids, _ in batch:
                state = Sequence(ids)
                if not blocks.reserve(state, len(state)):
                    raise RuntimeError("Insufficient KV blocks for the current MMLU batch")
                state.num_scheduled_tokens = len(state)
                states.append(state)
            logits = runner.run_prefill_logits(states)[:, label_ids].float().tolist()
            for (row_id, subject, ids, expected), scores in zip(batch, logits, strict=True):
                selected = max(range(len(LABELS)), key=scores.__getitem__)
                print(json.dumps({
                    "row_id": row_id, "subject": subject, "input_tokens": len(ids),
                    "expected": LABELS[expected], "prediction": LABELS[selected], "correct": expected == selected,
                    "logits_abcd": scores, "model": str(args.model), "shots": args.shots,
                    "seed": args.seed, "model_dtype": args.model_dtype, "weight_quantization": args.weight_quantization,
                    "awq_dense_layers": args.awq_dense_layers,
                }), flush=True)
        finally:
            for state in states:
                blocks.deallocate(state)


if __name__ == "__main__":
    main()
