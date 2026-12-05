"""在固定长度的合成档案中插入随机六位编号，测量解码时的检索准确率。"""

import argparse
import json
import random
import re
from pathlib import Path

from bench_decode import run_batch
from nanovllm import LLM, SamplingParams


def retrieval_prompt(tokenizer, input_tokens, fraction, case, seed):
    rng = random.Random(f"retrieval:{seed}:{case}:{input_tokens}:{fraction}")
    expected = str(rng.randrange(100000, 1000000))
    placeholder = "SPECVLLM_DOCUMENT_PLACEHOLDER"
    message = (
        "Read the archive below. The only needed entry is the one labeled ORION-LANTERN.\n"
        f"<archive>\n{placeholder}\n</archive>\n"
        "What is the six-digit inspection code for ORION-LANTERN? Return the six digits only."
    )
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prefix, suffix = template.split(placeholder)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    pre, post = encode(prefix), encode(suffix)
    needle = encode(f"\nInventory entry ORION-LANTERN: the official six-digit inspection code is {expected}.\n")
    filler_tokens = input_tokens - len(pre) - len(post) - len(needle)
    if filler_tokens < 0:
        raise ValueError(f"Input length {input_tokens} is too short for the retrieval prompt")
    filler = []
    for record in range(64):
        marker = rng.choice(("cedar", "reef", "granite", "finch", "harbor", "meadow"))
        filler.extend(encode(f"\nField note {record}: the {marker} sample was logged beside the east entrance. "
                             "The observer recorded the weather and filed a copy in the archive.\n"))
    repeated = (filler * ((filler_tokens + len(filler) - 1) // len(filler)))[:filler_tokens]
    position = round(fraction * filler_tokens)
    ids = pre + repeated[:position] + needle + repeated[position:] + post
    return ids, expected, len(pre) + position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--contexts", nargs="+", type=int, default=[2048, 8192, 32768])
    parser.add_argument("--positions", nargs="+", type=float, default=[0.05, 0.25, 0.5, 0.75, 0.95])
    parser.add_argument("--cases-per-position", type=int, default=2)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8", "fp8", "int4"), default="auto")
    parser.add_argument("--kv-sparse-mode", choices=("none", "window", "quest"), default="none")
    parser.add_argument("--kv-sparse-pages", type=int, default=16)
    parser.add_argument("--weight-quantization", choices=("auto", "w8a8"), default="auto")
    parser.add_argument("--model-dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--yarn-factor", type=float)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    args = parser.parse_args()

    if (min(args.contexts) <= args.output_tokens or args.output_tokens < 2 or args.cases_per_position < 1
            or any(not 0 <= pos <= 1 for pos in args.positions)):
        parser.error("Context lengths, output lengths, case counts or needle positions are invalid")
    engine = LLM(
        str(args.model.expanduser()), max_model_len=max(args.contexts), max_num_seqs=4,
        max_num_batched_tokens=2048, gpu_memory_utilization=args.gpu_memory_utilization,
        model_dtype=args.model_dtype, weight_quantization=args.weight_quantization, yarn_factor=args.yarn_factor,
        kv_cache_dtype=args.kv_cache_dtype, kv_sparse_mode=args.kv_sparse_mode, kv_sparse_pages=args.kv_sparse_pages,
        max_kv_cache_blocks=(max(args.contexts) + 255) // 256,
    )
    params = SamplingParams(temperature=0, max_tokens=args.output_tokens)
    for context in args.contexts:
        for fraction in args.positions:
            for case in range(args.cases_per_position):
                ids, expected, position = retrieval_prompt(
                    engine.tokenizer, context - args.output_tokens, fraction, case, args.seed,
                )
                result = run_batch(engine, [ids], params, include_tokens=True)
                answer = engine.tokenizer.decode(result["requests"][0]["token_ids"], skip_special_tokens=True)
                actual_codes = re.findall(r"\b\d{6}\b", answer)
                print(json.dumps({
                    "context_tokens": context, "needle_fraction": fraction, "needle_token_offset": position,
                    "case": case, "seed": args.seed, "expected": expected, "answer": answer,
                    "retrieved": expected in actual_codes, "exact_answer": answer.strip() == expected,
                    "kv_cache_dtype": args.kv_cache_dtype, "kv_sparse_mode": args.kv_sparse_mode,
                    "kv_sparse_pages": args.kv_sparse_pages, "weight_quantization": args.weight_quantization,
                    "model": str(args.model), "yarn_factor": args.yarn_factor,
                } | result), flush=True)


if __name__ == "__main__":
    main()
