"""独立检查结构化负载的原始 JSON 输出与声明的 Schema。"""

import argparse
import csv
import json
from pathlib import Path

from jsonschema import Draft202012Validator


def reject_nonfinite(value):
    raise ValueError(f"Non-JSON number {value}")


def object_from_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("workloads.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    cases = (json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines())
    validators = {case["id"]: Draft202012Validator(case["schema"]) for case in cases if case["kind"] == "json"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        fields = ("mode", "case", "repetition", "tokens", "json_parse_ok", "schema_ok", "error")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for path in args.results:
            for line in path.read_text(encoding="utf-8").splitlines():
                result = json.loads(line)
                if result.get("workload") != "json":
                    continue
                for item in result["requests"]:
                    valid_json, error = True, ""
                    try:
                        obj = json.loads(item["text"], parse_constant=reject_nonfinite, object_pairs_hook=object_from_pairs)
                    except ValueError as exc:
                        valid_json, error = False, str(exc)
                    if valid_json:
                        failure = next(validators[item["case_id"]].iter_errors(obj), None)
                        if failure is not None:
                            error = failure.message
                    writer.writerow({
                        "mode": path.stem, "case": item["case_id"], "repetition": result["repetition"],
                        "tokens": item["output_tokens"], "json_parse_ok": valid_json,
                        "schema_ok": not error, "error": error,
                    })


if __name__ == "__main__":
    main()
