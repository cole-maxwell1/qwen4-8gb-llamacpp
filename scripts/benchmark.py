"""Replay the single-stream workload on a dedicated local llama.cpp router."""
import argparse
import base64
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPTS = [
    "Explain in detail the architecture of a Mixture-of-Experts transformer, covering routing, expert capacity, load balancing, and how sparsity affects inference throughput and memory bandwidth requirements.",
    "Implement an LRU cache with a configurable time-to-live in Python. Include type hints, tests, and a careful explanation of the concurrency and memory tradeoffs.",
    "Write a detailed travel diary about a week on the coast of Iceland, with a different small discovery each day. Include descriptions of the weather and local food.",
]


def api(path, body=None):
    req = urllib.request.Request(
        "http://127.0.0.1:18080/" + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with HTTP.open(req, timeout=3600) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: {error.code}: {error.read(500)!r}") from error


def load(model):
    def status():
        return {m["id"]: m["status"]["value"] for m in api("models")["data"]}

    states = status()
    if model not in states or any(s != "unloaded" for s in states.values()):
        raise RuntimeError("Start a fresh, empty benchmark router with configs/models.ini")
    api("models/load", {"model": model})
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline:
        state = status()[model]
        if state == "loaded":
            return {}
        if state == "unloaded":
            break
        time.sleep(0.3)
    raise RuntimeError("Load failed or timed out; check the server console")


def documents(repo, manual):
    docs = sorted((repo / "docs").glob("*.md"), key=lambda p: p.name)
    parts = [manual + "\n\n" + "\n".join(p.read_text(encoding="utf8") for p in docs)]
    for name in ("README.md", "tools/llama-bench/README.md", "include/llama.h"):
        parts.append((repo / name).read_text(encoding="utf8"))
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen4-35b-a3b", "huihui"], default="qwen4-35b-a3b")
    parser.add_argument("--source", type=Path, default=ROOT / "llama.cpp")
    parser.add_argument("--deep", action="store_true", help="extend the same prefix to ~126k tokens")
    args = parser.parse_args()
    manual = (args.source / "tools/server/README.md").read_text(encoding="utf8")
    prompts = PROMPTS + [
        "Read the following server manual excerpt and write a thorough guide with working examples:\n"
        + manual[:13500]
    ]
    run = time.strftime("%Y%m%d-%H%M%S-") + args.model
    path = ROOT / "runs" / (run + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    print("Results:", path)

    def measure(label, request):
        start = time.perf_counter()
        response = request()
        elapsed = time.perf_counter() - start
        timings = response.get("timings", {})
        usage = response.get("usage", {})
        row = dict(run=run, model=args.model, label=label, seconds=round(elapsed, 3),
                   timings=timings, usage=usage)
        with path.open("a", encoding="utf8") as out:
            print(json.dumps(row), file=out)
        print(f"{label:12} {elapsed:7.2f}s  input {usage.get('prompt_tokens', 0):6}"
              f"  cached {timings.get('cache_n', 0):6}"
              f"  prefill {timings.get('prompt_per_second', 0):7.2f}"
              f"  decode {timings.get('predicted_per_second', 0):6.2f} tok/s", flush=True)
        return response

    def chat(label, content, count, cache=False, digits=None):
        body = dict(model=args.model, messages=[dict(role="user", content=content)],
                    max_tokens=count, seed=42, stream=False, cache_prompt=cache)
        if digits:
            body.update(temperature=0, chat_template_kwargs={"enable_thinking": False})
        result = measure(label, lambda: api("v1/chat/completions", body))
        if digits:
            if digits not in result["choices"][0]["message"]["content"]:
                raise RuntimeError(f"{label}: unexpected OCR result")
        elif result["timings"]["predicted_n"] != count:
            raise RuntimeError(f"{label}: short generation, do not compare this run")
        return result

    measure("load", lambda: load(args.model))
    for i in (1, 2):
        chat(f"probe{i}", "Summarize this API guide for a developer: " + manual[:4500], 128)
    chat("warmup", prompts[1], 96)
    samples = [chat(f"chat{i}", prompt, 256) for i, prompt in enumerate(prompts)]
    mean = statistics.mean(r["timings"]["predicted_per_second"] for r in samples)
    print(f"Mean decode over four prompts: {mean:.2f} tok/s")
    for digits in ("7426", "3682"):
        image = (ROOT / "scripts" / f"ocr-{digits}.png").read_bytes()
        url = "data:image/png;base64," + base64.b64encode(image).decode()
        chat("ocr" + digits, [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "Read the number printed in the image. Reply with the digits only."},
        ], 64, cache=True, digits=digits)
    if args.deep:
        tokens = api("tokenize", {"model": args.model, "content": documents(args.source, manual)})["tokens"]
        if len(tokens) < 126000:
            raise RuntimeError("Documentation too short; check the llama.cpp revision")
        for depth in (32000, 65536, 98304, 126000):
            text = api("detokenize", {"model": args.model, "tokens": tokens[:depth]})["content"]
            prompt = ("Read this llama.cpp documentation carefully.\n\n" + text +
                      "\n\nBased on the above documentation, write a thorough guide with code examples "
                      "for the server HTTP API, with details on streaming responses and prompt caching.")
            result = chat(f"depth{depth}", prompt, 256, cache=True)
            if abs(result["usage"]["prompt_tokens"] - depth) >= 300:
                raise RuntimeError("Unexpected prompt size; check the source and context limit")


if __name__ == "__main__":
    main()
