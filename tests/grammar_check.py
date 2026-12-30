"""grammar_test が書き出した値を、別の実装 (jsonschema) で確かめる: uv run --no-project --with jsonschema python -X utf8 tests/grammar_check.py <values.jsonl>"""

import json, sys
from jsonschema import Draft202012Validator

n = bad = 0
for line in open(sys.argv[1], encoding="utf8"):
    x = json.loads(line)
    v = x["value"] if x["text"] is None else json.loads(x["text"])
    n += 1
    Draft202012Validator.check_schema(x["schema"])
    e = next(Draft202012Validator(x["schema"]).iter_errors(v), None)
    if e or v != x["value"]:
        bad += 1
        print("wrong", str(e)[:300])
print("FAILED" if bad else "all passed", f"{n} values, wrong: {bad}")
sys.exit(bad > 0 or not n)
