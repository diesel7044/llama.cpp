#!/usr/bin/env python3
"""Three-turn OpenAI multimodal chat against a local llama-server with transient vision.

Usage: kv-paging-chat.py <port> <target_prompt_length> <output_json>

The long text is built from the markdown files of this repository (docs/**/*.md), repeated as needed. Set
KV_PAGING_FILLER to a glob pattern to use other text files.

Turn 1: long text with a hidden key + picture A + question (full prefill, one projector load).
Turn 2: the same conversation + picture B + picture A again (repeated photo) + question; only the new part may be
        processed (timings.prompt_n small, timings.cache_n ~ turn 1), one projector load for both pictures.
Turn 3: text only, asks about picture A and the key again; the KV must be intact after two page out/in cycles.
The pictures stay in memory as data URLs; only the output JSON is written. Exit code 0 if all checks pass.
"""

import base64
import glob
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FILLER_PATTERN = os.environ.get("KV_PAGING_FILLER", os.path.join(REPO_ROOT, "docs", "**", "*.md"))
PROMPT_OVERHEAD = 1400
HTTP_TIMEOUT = 3600
# turns 2 and 3 may process the new messages only, never the long text again
MAX_NEW_TOKENS = 8000


def post_json(url, payload):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, url, detail)) from exc


def make_image(code, shape, color):
    width, height = 768, 512
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 56)
    except OSError:
        try:
            font = ImageFont.load_default(size=56)
        except TypeError:
            font = ImageFont.load_default()
    box = (284, 96, 484, 196)
    if shape == "rectangle":
        draw.rectangle(box, fill=color)
    else:
        draw.ellipse(box, fill=color)
    left, top, right, bottom = draw.textbbox((0, 0), code, font=font)
    x = (width - (right - left)) // 2 - left
    y = (height - (bottom - top)) // 2 - top
    draw.text((x, y), code, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")}}


def load_filler():
    paths = sorted(glob.glob(FILLER_PATTERN, recursive=True))
    if not paths:
        raise RuntimeError("no filler files matched " + FILLER_PATTERN)
    parts = []
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            parts.append(handle.read())
    return "\n\n".join(parts)


def chat(url, messages):
    payload = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.monotonic()
    response = post_json(url, payload)
    elapsed = time.monotonic() - started
    choices = response.get("choices", [])
    answer = choices[0].get("message", {}).get("content", "") if choices else ""
    timings = response.get("timings", {})
    return answer, {
        "wall_s": round(elapsed, 3),
        "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
    }, response


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    base = "http://127.0.0.1:%d" % int(sys.argv[1])
    target = int(sys.argv[2])
    output_path = sys.argv[3]
    filler_tokens = target - PROMPT_OVERHEAD
    if filler_tokens <= 0:
        raise ValueError("target_prompt_length must exceed %d" % PROMPT_OVERHEAD)

    rng = random.SystemRandom()
    code_a = "%06d" % rng.randrange(1000000)
    code_b = "%06d" % rng.randrange(1000000)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    filler = load_filler()
    while True:
        key = "KEY-" + "".join(rng.choice(alphabet) for _ in range(16))
        if key not in filler:
            break

    tokens = post_json(base + "/tokenize", {"content": filler})["tokens"]
    if not tokens:
        raise RuntimeError("tokenize returned no tokens")
    while len(tokens) < filler_tokens:
        tokens.extend(tokens[: filler_tokens - len(tokens)])
    filler_text = post_json(base + "/detokenize", {"tokens": tokens[:filler_tokens]})["content"]
    middle = len(filler_text) // 2
    long_text = filler_text[:middle] + "\n\n" + key + "\n\n" + filler_text[middle:]

    img_a = make_image(code_a, "rectangle", "blue")
    img_b = make_image(code_b, "circle", "red")
    url = base + "/v1/chat/completions"

    turns = []
    messages = [{"role": "user", "content": [
        {"type": "text", "text": long_text},
        img_a,
        {"type": "text", "text": "Answer in English. (1) Give the six-digit code in the image. (2) Give the shape and its color. "
                                 "(3) Give the hidden text key embedded in the long text."},
    ]}]
    answer, info, raw = chat(url, messages)
    turns.append({"turn": 1, "answer": answer, "info": info, "raw": raw})
    print("turn 1: %s | %s" % (json.dumps(info), " ".join(answer.split())[:300]), flush=True)

    messages += [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": [
            {"type": "text", "text": "Here is a new picture:"},
            img_b,
            {"type": "text", "text": "and the first picture again:"},
            img_a,
            {"type": "text", "text": "Give the six-digit code, shape and color of the new picture, then the code of the first picture."},
        ]},
    ]
    answer, info, raw = chat(url, messages)
    turns.append({"turn": 2, "answer": answer, "info": info, "raw": raw})
    print("turn 2: %s | %s" % (json.dumps(info), " ".join(answer.split())[:300]), flush=True)

    messages += [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "Without looking again: repeat the hidden key from the long text and the code of the blue rectangle."},
    ]
    answer, info, raw = chat(url, messages)
    turns.append({"turn": 3, "answer": answer, "info": info, "raw": raw})
    print("turn 3: %s | %s" % (json.dumps(info), " ".join(answer.split())[:300]), flush=True)

    checks = {
        "t1_code_a": code_a in turns[0]["answer"],
        "t1_key": key in turns[0]["answer"],
        "t2_code_b": code_b in turns[1]["answer"],
        "t2_code_a": code_a in turns[1]["answer"],
        "t2_no_full_prefill": (turns[1]["info"]["prompt_n"] or 10**9) < MAX_NEW_TOKENS,
        "t3_key": key in turns[2]["answer"],
        "t3_code_a": code_a in turns[2]["answer"],
        "t3_no_full_prefill": (turns[2]["info"]["prompt_n"] or 10**9) < MAX_NEW_TOKENS,
    }
    expected = {"code_a": code_a, "code_b": code_b, "key": key, "target_prompt_length": target}
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump({"expected": expected, "checks": checks, "turns": turns}, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("expected: " + json.dumps(expected, sort_keys=True))
    print("checks: " + json.dumps(checks, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
