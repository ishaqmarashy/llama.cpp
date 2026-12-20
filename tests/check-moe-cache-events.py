"""Validate MoE cache event files, paired results, or source anchors."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, median, stdev
import sys
import unittest


TIMES = ("before_readback_ns", "after_sync_ns", "before_plan_ns", "after_plan_ns",
         "before_upload_ns", "after_upload_ns", "after_map_enqueue_ns")
COUNT_FIELDS = ("hits", "misses", "cpu", "bytes")
KEYS = {
    "submission_begin": ("graph_kind", "width", "sequences"),
    "submission_end": ("status",),
    "host_plan": ("logical_layer", "physical_layer", "group", "device", "width", "n_used",
                  "routed", "unique_selected", "small", "host_memory", "reader", "counts", *TIMES),
    "input_side": ("logical_layer", "physical_layer", "group", "in_graph"),
    "device_interval": ("group", "interval", "counts"),
    "pool_sample": ("cpu",),
    "cached_copy": ("experts", "bytes"),
}
ENVELOPE = ("kind", "cache_id", "ordinal", "submission_id", "request_id", "verifier_window_id")
BOOL_KEYS = {"small", "host_memory", "reader", "in_graph"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integer(value, label, minimum=0):
    require(type(value) is int and minimum <= value < (1 << 64), f"invalid {label}")
    return value


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(_value):
    raise ValueError("nonfinite JSON constant")


def strict_json(source):
    return json.loads(source, object_pairs_hook=strict_object, parse_constant=invalid_constant)


def keys(record, expected):
    require(isinstance(record, dict) and set(record) == set(expected), "unexpected schema fields")


def zero_counts():
    return dict.fromkeys(COUNT_FIELDS, 0)


def add_counts(target, source):
    for key in COUNT_FIELDS:
        target[key] += integer(source[key], key)
    require(target["cpu"] <= target["misses"], "CPU count exceeds misses")


def trace(lines):
    records = iter(lines)
    header = strict_json(next(records, "{}"))
    keys(header, ("schema", "kind", "cache_id"))
    require(integer(header["schema"], "schema") == 1 and header["kind"] == "header", "invalid header")
    identity = integer(header["cache_id"], "cache_id", 1)

    totals = {key: zero_counts() for key in ("small", "large", "copy")}
    active = None
    last_submission = 0
    last_interval = 0
    width = 0
    unscoped = 0
    retained = 0
    hosts = graphs = failures = 0
    for line in records:
        row = strict_json(line)
        require(isinstance(row, dict), "invalid record")
        require(integer(row.get("cache_id"), "cache_id", 1) == identity, "cache id changed")
        kind = row.get("kind")
        if kind == "summary":
            keys(row, ("kind", "cache_id", "retained", "attempted", "dropped", "unscoped",
                       "complete", "small", "large", "copy"))
            require(next(records, None) is None, "trailing data")
            require(row["complete"] is True and active is None, "incomplete trace")
            for field, expected in (("retained", retained), ("attempted", retained),
                                    ("dropped", 0), ("unscoped", unscoped)):
                require(integer(row[field], field) == expected, "summary count mismatch")
            for label, tally in totals.items():
                raw = row[label]
                keys(raw, COUNT_FIELDS)
                for field in COUNT_FIELDS:
                    require(integer(raw[field], field) == tally[field], "native total mismatch")
            return {"host_plans": hosts, "graph_inputs": graphs,
                    "failed_submissions": failures, "dropped": 0}

        require(isinstance(kind, str) and kind in KEYS, "unexpected record kind")
        keys(row, ENVELOPE + KEYS[kind])
        retained += 1
        require(integer(row["ordinal"], "ordinal", 1) == retained <= 32768, "invalid ordinal")
        require(row["request_id"] is None and row["verifier_window_id"] is None, "unsupported attribution")
        sid = row["submission_id"]
        if sid is None:
            unscoped += 1
        else:
            integer(sid, "submission", 1)

        for field in KEYS[kind]:
            if field in BOOL_KEYS:
                require(type(row[field]) is bool, f"invalid {field}")
            elif field == "counts":
                keys(row[field], COUNT_FIELDS)
                for key in COUNT_FIELDS:
                    integer(row[field][key], key)
            else:
                integer(row[field], field, -128 if field == "status" else 0)

        if kind == "submission_begin":
            require(active is None and sid == last_submission + 1, "invalid begin")
            require(0 < row["sequences"] <= row["width"], "invalid microbatch")
            active = last_submission = sid
            width = row["width"]
        elif kind == "submission_end":
            require(active is not None and sid == active, "invalid end")
            failures += row["status"] != 0
            active = None
        elif kind == "device_interval":
            require(sid is None and row["interval"] == last_interval + 1, "invalid interval")
            require(row["counts"]["cpu"] == 0, "device CPU attribution")
            last_interval = row["interval"]
            add_counts(totals["small"], row["counts"])
        elif kind == "pool_sample":
            require(sid is None, "invalid pool attribution")
            add_counts(totals["small"], {"hits": 0, "misses": row["cpu"], "cpu": row["cpu"], "bytes": 0})
        else:
            require(sid == active, "invalid callback attribution")
            if kind == "host_plan":
                counts = row["counts"]
                stamps = [row[key] for key in TIMES]
                require(stamps == sorted(stamps), "reversed host timestamps")
                require(row["width"] > 0 and row["n_used"] > 0, "invalid host dimensions")
                require(active is None or row["width"] <= width, "layer wider than submission")
                require(row["routed"] == row["width"] * row["n_used"], "routed count mismatch")
                require(row["unique_selected"] == counts["hits"] + counts["misses"] <= row["routed"],
                        "unique count mismatch")
                require(counts["cpu"] <= counts["misses"], "invalid CPU assignment")
                add_counts(totals["small" if row["small"] else "large"], counts)
                hosts += 1
            elif kind == "input_side":
                graphs += row["in_graph"]
            else:
                add_counts(totals["copy"], {"hits": row["experts"], "misses": 0,
                                            "cpu": 0, "bytes": row["bytes"]})
    raise ValueError("missing trailer")


def source(text):
    # Preserve string literals and strip comments before whitespace normalization.
    return re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda m: " " if m[0].startswith(("//", "/*")) else m[0],
                  text, flags=re.S)


def scope(text, signature):
    markers = list(re.finditer(signature, text))
    require(len(markers) == 1, f"missing or duplicate function: {signature}")
    start = text.find("{", markers[0].end())
    require(start >= 0, f"missing body: {signature}")
    depth = 0
    for token in re.finditer(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]', text[start:]):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if not depth:
                return text[start:start + token.end()]
    raise ValueError("unclosed function body")


def ordered(body, *expressions):
    offset = 0
    for expression in expressions:
        matches = list(re.finditer(expression, body))
        require(len(matches) == 1 and matches[0].start() >= offset, f"missing, duplicate or reordered: {expression}")
        offset = matches[0].end()


def anchors(root):
    cache = source((root / "src/llama-moe-cache.cpp").read_text(encoding="utf-8"))
    context = source((root / "src/llama-context.cpp").read_text(encoding="utf-8"))
    ordered(scope(cache, r"\bbool\s+copy\s*\(ggml_backend_t"),
            r"ggml_backend_tensor_get_async\s*\(", r"ggml_backend_synchronize\s*\(",
            r"g\.lru\.plan\s*\(", r"reader->upload\s*\(", r"st\.hits\s*\+=",
            r"ggml_backend_tensor_set_async\s*\(\s*backend\s*,\s*dst\s*,\s*l\.slot_map")
    ordered(scope(cache, r"\bvoid\s+download\s*\(group\s*&"), r"hp\.n_cpu\.exchange\s*\(",
            r"g\.dev\.counts\[0\]\s*=")
    ordered(scope(cache, r"~impl\s*\(\)"), r"download\s*\(g\)", r"events->finish\s*\(")
    ordered(scope(cache, r"llama_moe_cache::build_lookup\s*\("),
            r"pimpl->lookup_in_graph\s*\(", r"make_unique<impl::input>\s*\(")
    input_type = scope(cache, r"struct\s+input\s*:\s*public\s+llm_graph_input_i")
    ordered(scope(input_type, r"\bvoid\s+set_input\s*\(const llama_ubatch \* ubatch\)\s+override"),
            r"if\s*\(in_graph\)", r"cache->upload\s*\(", r"cache->download\s*\(")
    ordered(scope(context, r"llama_context::process_ubatch\s*\("), r"res->set_inputs\s*\(", r"\bgraph_compute\s*\(")
    ordered(cache, r'getenv\s*\(\s*"LLAMA_MOE_CACHE_TRACE"\s*\)', r"bool\s+in_graph\s*=\s*trace\s*==\s*nullptr")
    require('"MCT1"' in cache, "native trace magic missing")
    # Plan identity is frozen separately from the callback order.
    plan = scope(cache, r"\bbool\s+plan\s*\(")
    require("n_hit" in plan and "fills" in plan and "cpu" in plan, "plan outputs changed")


def paired(result):
    require(type(result) is dict and set(result) == {"host", "default"}, "paired paths missing")
    output = {}
    for path, blocks in result.items():
        require(isinstance(blocks, list) and len(blocks) == 5, "need five independent blocks")
        ratios = []
        for block in blocks:
            require(isinstance(block, list) and len(block) == 4, "expected ABBA")
            require([arm["arm"] for arm in block] == ["off", "on", "on", "off"], "wrong arm order")
            require(all(arm["token_sha256"] == block[0]["token_sha256"] for arm in block), "different tokens")
            require(all(isinstance(arm["token_sha256"], str) and
                        re.fullmatch(r"[0-9a-f]{64}", arm["token_sha256"]) for arm in block), "invalid digest")
            for arm in block:
                require(arm["tokens"] == 128 and type(arm["tokens"]) is int, "generation length mismatch")
                require(arm["side"] in {"host", "graph"} and arm["side"] == block[0]["side"],
                        "changed or unknown execution side")
                require(arm["side"] == ("host" if path == "host" else "graph"), "missing expected coverage")
                if arm["arm"] == "on":
                    counts = arm["trace"]
                    require(counts["dropped"] == counts["failed_submissions"] == 0, "trace dropped or failed")
                    require(counts["host_plans" if path == "host" else "graph_inputs"] > 0,
                            "missing event coverage")
                for key in ("warm_tok_seconds", "startup_seconds", "teardown_seconds"):
                    value = arm[key]
                    require(type(value) in (float, int) and math.isfinite(value) and value > 0, f"invalid {key}")
            ratios.append(mean(arm["warm_tok_seconds"] for arm in block if arm["arm"] == "on") /
                          mean(arm["warm_tok_seconds"] for arm in block if arm["arm"] == "off"))
        logs = [math.log(ratio) for ratio in ratios]
        upper = math.exp(mean(logs) + 2.132 * stdev(logs) / math.sqrt(5)) - 1
        output[path] = {"ratios": ratios, "median_overhead": median(ratios) - 1, "upper_95": upper,
                        "passed": median(ratios) <= 1.02 and upper <= 0.05}
    return output


class Fixtures(unittest.TestCase):
    def test_anchor_order(self):
        ordered(source("f(); /* g(); */\n  g();"), r"f\(\)", r"g\(\)")
        for text in ("f();", "g(); f();", "f(); g(); g();"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                ordered(text, r"f\(\)", r"g\(\)")

    def test_invalid_json_and_missing_summary(self):
        with self.assertRaises(ValueError):
            strict_json('{"x":1,"x":2}')
        with self.assertRaisesRegex(ValueError, "missing trailer"):
            trace(['{"schema":1,"kind":"header","cache_id":1}'])

    def test_mixed_accounting(self):
        def row(kind, ordinal, submission=None, **extra):
            return dict(kind=kind, ordinal=ordinal, submission_id=submission, cache_id=1,
                        request_id=None, verifier_window_id=None, **extra)

        header = {"schema": 1, "kind": "header", "cache_id": 1}
        selected = [2, 2, 4, 7]
        host_counts = dict(hits=1, misses=len(set(selected)) - 1, cpu=1, bytes=24 + 8)
        rows = [
            row("submission_begin", 1, 1, graph_kind=0, width=3, sequences=2),
            row("host_plan", 2, 1, logical_layer=7, physical_layer=3, group=0, device=0, width=2,
                n_used=2, routed=len(selected), unique_selected=len(set(selected)), small=True, host_memory=True, reader=False,
                counts=host_counts, **dict(zip(TIMES, range(7)))),
            row("input_side", 3, 1, logical_layer=8, physical_layer=3, group=0, in_graph=True),
            row("submission_end", 4, 1, status=0),
            row("device_interval", 5, group=0, interval=1, counts=dict(hits=2, misses=1, cpu=0, bytes=8)),
            row("pool_sample", 6, cpu=2),
            row("cached_copy", 7, experts=4, bytes=16),
        ]
        summary = dict(kind="summary", cache_id=1, retained=7, attempted=7, dropped=0, unscoped=3,
                       complete=True, small=dict(hits=3, misses=5, cpu=3, bytes=40),
                       large=zero_counts(), copy=dict(hits=4, misses=0, cpu=0, bytes=16))

        def validate():
            return trace(map(json.dumps, [header, *rows, summary]))

        self.assertEqual(validate()["host_plans"], 1)
        self.assertEqual(validate()["graph_inputs"], 1)
        for item, key, bad in ((rows[1], TIMES[-1], 0), (rows[1], "request_id", 7),
                               (rows[2], "ordinal", 2), (summary, "unscoped", 2),
                               (summary["small"], "cpu", 4), (summary, "complete", False)):
            old = item[key]
            item[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate()
            item[key] = old

    def test_device_only_intervals_and_zero_cpu_sample(self):
        header = {"schema": 1, "kind": "header", "cache_id": 1}
        rows = []
        for interval in (1, 2):
            envelope = dict(cache_id=1, submission_id=None, request_id=None, verifier_window_id=None)
            rows.append(dict(envelope, kind="device_interval", ordinal=len(rows) + 1, group=0,
                             interval=interval, counts=dict(hits=1, misses=1, cpu=0, bytes=64)))
            rows.append(dict(envelope, kind="pool_sample", ordinal=len(rows) + 1, cpu=interval - 1))
        summary = dict(kind="summary", cache_id=1, retained=4, attempted=4, dropped=0, unscoped=4,
                       complete=True, small=dict(hits=2, misses=3, cpu=1, bytes=128),
                       large=zero_counts(), copy=zero_counts())
        self.assertEqual(trace(map(json.dumps, [header, *rows, summary]))["host_plans"], 0)
        rows[2]["interval"] = 1
        with self.assertRaisesRegex(ValueError, "invalid interval"):
            trace(map(json.dumps, [header, *rows, summary]))

    def test_paired_equal_tokens_and_fixed_threshold(self):
        def blocks(side):
            return [[dict(arm=arm, side=side, token_sha256="a" * 64, tokens=128, warm_tok_seconds=1.01,
                          startup_seconds=1.0, teardown_seconds=1.0,
                          trace=dict(dropped=0, failed_submissions=0, host_plans=1, graph_inputs=1))
                     for arm in ("off", "on", "on", "off")] for _ in range(5)]

        result = {"host": blocks("host"), "default": blocks("graph")}
        self.assertTrue(paired(result)["host"]["passed"])
        for block in result["host"]:
            block[1]["warm_tok_seconds"] = block[2]["warm_tok_seconds"] = 1.05
        self.assertFalse(paired(result)["host"]["passed"])
        result["host"][0][1]["token_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different tokens"):
            paired(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--anchors", type=Path)
    group.add_argument("--trace", type=Path)
    group.add_argument("--paired", type=Path)
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Fixtures)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    try:
        if args.anchors:
            anchors(args.anchors)
            print("source anchors passed")
        elif args.trace:
            with args.trace.open(encoding="utf-8") as handle:
                print(json.dumps(trace(handle), sort_keys=True))
        else:
            outcome = paired(strict_json(args.paired.read_text(encoding="utf-8")))
            print(json.dumps(outcome, sort_keys=True))
            return 0 if all(path["passed"] for path in outcome.values()) else 1
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(f"invalid MoE event evidence: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
