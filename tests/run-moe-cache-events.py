"""Run the separately admitted llama-server MoE event comparison on loopback."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def load_checker():
    spec = importlib.util.spec_from_file_location("moe_event_check", Path(__file__).with_name("check-moe-cache-events.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_checker()
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT = "Write a short Python function that merges two sorted integer lists, then explain its complexity."


def port_number():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def call(port, resource, deadline, body=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("runner deadline elapsed")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/{resource}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(request, timeout=min(remaining, 120 if body else 2)) as response:
        payload = response.read(1024 * 1024 + 1)
    check.require(len(payload) <= 1024 * 1024, "oversize response")
    return json.loads(payload)


def complete(port, deadline):
    start = time.monotonic()
    obj = call(port, "completion", deadline, {
        "prompt": PROMPT, "n_predict": 128, "temperature": 0, "seed": 42,
        "return_tokens": True, "cache_prompt": False, "ignore_eos": True,
    })
    elapsed = time.monotonic() - start
    tokens = obj.get("tokens")
    check.require(isinstance(tokens, list) and len(tokens) == 128 and
                  all(type(token) is int and token >= 0 for token in tokens), "unexpected token response")
    check.require(obj.get("truncated") is False, "prompt truncated")
    return tokens, elapsed / len(tokens)


def graceful(process, deadline):
    if process.poll() is not None:
        return False
    if os.name == "nt":
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.send_signal(signal.SIGINT)
    try:
        return process.wait(timeout=max(0.1, min(10, deadline - time.monotonic()))) == 0
    except subprocess.TimeoutExpired:
        return False


def run_arm(args, arm, side, deadline, smoke=None):
    with tempfile.TemporaryDirectory(prefix="llama-moe-event-") as scratch:
        root = Path(scratch)
        events = root / "events"
        events.mkdir()
        native = root / "native.mct"
        env = os.environ.copy()
        for key in ("LLAMA_MOE_CACHE_TRACE", "LLAMA_MOE_CACHE_EVENTS_DIR", "LLAMA_MOE_CACHE_IN_GRAPH"):
            env.pop(key, None)
        if side == "host":
            env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
        if arm == "on" and smoke != "unset":
            env["LLAMA_MOE_CACHE_EVENTS_DIR"] = str(events)
        if smoke == "native":
            env["LLAMA_MOE_CACHE_TRACE"] = str(native)
        port = port_number()
        executable = args.on if arm == "on" else args.off
        command = [
            str(executable.resolve()), "-m", str(args.model.resolve()), "-cmoe",
            "--moe-cache-mib", str(args.cache_mib), "--moe-cache-cpu-share", "0",
            "--load-mode", "none", "-ngl", "all", "-np", "1", "-t", str(args.threads),
            "-tb", str(args.threads), "-c", "1024", "--host", "127.0.0.1", "--port", str(port),
        ]
        start = time.monotonic()
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log,
                                       creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            try:
                while time.monotonic() < deadline:
                    check.require(process.poll() is None, "server exited during startup")
                    try:
                        ready = call(port, "health", deadline)
                        if ready.get("status") == "ok":
                            break
                    except (OSError, urllib.error.URLError):
                        time.sleep(0.1)
                else:
                    raise TimeoutError("server did not become ready")
                startup = time.monotonic() - start
                warm_tokens, _ = complete(port, deadline)
                tokens, per_token = complete(port, deadline)
                check.require(tokens == warm_tokens, "nonrepeatable greedy output")
                stop = time.monotonic()
                check.require(graceful(process, deadline), "server did not exit cleanly")
                teardown = time.monotonic() - stop
                log.seek(0)
                native_log = log.read(8 * 1024 * 1024 + 1)
                check.require(len(native_log) <= 8 * 1024 * 1024, "native log exceeds validation limit")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
        files = list(events.glob("*.jsonl"))
        observed = None
        if smoke == "native":
            with native.open("rb") as handle:
                check.require(handle.read(4) == b"MCT1", "invalid native header")
        if arm == "on" and not smoke:
            check.require(len(files) == 1, "expected exactly one event trace")
            with files[0].open(encoding="utf-8") as handle:
                observed = check.trace(handle)
        else:
            check.require(not files, "unexpected event file")
        graph_enabled = bool(re.search(rb"ubatches of up to [1-9][0-9]* tokens look up and fill the cache within the graph",
                                       native_log))
        expected_side = "host" if side == "host" else "graph"
        check.require(graph_enabled == (side == "default"), "native cache configuration differs from arm")
        if observed:
            if side == "host":
                check.require(observed["host_plans"] > 0 and not observed["graph_inputs"], "host coverage mismatch")
            else:
                check.require(observed["graph_inputs"] > 0, "graph coverage absent")
        result = {
            "arm": arm, "side": expected_side, "tokens": len(tokens),
            "token_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
            "warm_tok_seconds": per_token, "startup_seconds": startup, "teardown_seconds": teardown,
        }
        if observed:
            result["trace"] = observed
        return result, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("off", "on", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--blocks", type=int, choices=[5], default=5)
    parser.add_argument("--cache-mib", required=True, type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=1800)
    args = parser.parse_args()
    if args.cache_mib <= 0 or args.threads <= 0 or not 1 <= args.timeout_s <= 1800:
        parser.error("invalid run limits")
    if args.output.exists():
        parser.error("output already exists")
    deadline = time.monotonic() + args.timeout_s
    try:
        run_arm(args, "on", "host", deadline, smoke="unset")
        run_arm(args, "on", "host", deadline, smoke="native")
        result = {}
        for side in ("host", "default"):
            blocks = []
            for _ in range(args.blocks):
                block = []
                expected = None
                for arm in ("off", "on", "on", "off"):
                    sample, tokens = run_arm(args, arm, side, deadline)
                    if expected is None:
                        expected = tokens
                    check.require(tokens == expected, "ON/OFF generated tokens differ")
                    block.append(sample)
                blocks.append(block)
            result[side] = blocks
        outcome = check.paired(result)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, sort_keys=True, allow_nan=False)
        print(json.dumps(outcome, sort_keys=True))
        return 0 if all(path["passed"] for path in outcome.values()) else 1
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        print("MoE event comparison stopped. Check the server configuration and test admission.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
