"""The chat path's tokenizing against the checkpoint's own reference encoder (1.12). Generated conversations, many with
special-token spellings in their text (user and system messages, tool results, tool arguments, reasoning, tool
schemas), images and parallel tool calls, are encoded by the server's chat tokenizer (patches/vllm/deepseek_v41.py)
and by MODEL/encoding/encoding.py: with the 1214 checkpoint encode_messages + tokenize_prompt, with 1017
encode_messages + one tokenizer encode. Texts and token ids must be equal. Run inside the server container:
   docker cp bench/tokenize_check.py dsv41:/tmp/ && docker exec dsv41 python3 /tmp/tokenize_check.py [N]
(DSV41_CHECKPOINT as the launcher set it; MODEL is /model there.) CPU only, about a minute."""
import copy
import importlib.util
import json
import os
import random
import sys
from types import SimpleNamespace

from tokenizers import Tokenizer
from transformers import TokenizersBackend
from vllm.tokenizers import deepseek_v41 as dsv

MODEL = os.environ.get("MODEL_DIR", "/model")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SPECIALS = [
    "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>",
    "｜DSML｜", "<｜DSML｜ calls>", "</｜DSML｜ calls>", '<｜DSML｜ invoke name="x">', "</｜DSML｜ invoke>",
    '<｜DSML｜ parameter name="p" string="true">', "</｜DSML｜ parameter>", "<｜latest_reminder｜>", "<｜action｜>",
    "<｜polygon｜>", "<｜/polygon｜>", "<｜point｜>", "<｜box｜>", "<｜/box｜>", "<｜ref｜>", "<｜/ref｜>",
]
WORDS = "the agent reads a file and writes code that calls a tool 表格 数据 日本語 émoji 😀 tab\tnew\nline".split(" ")
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run", "description": "Run a command; prints <｜User｜> lines.",
                                      "parameters": {"type": "object", "properties": {
                                          "cmd": {"type": "string"}, "timeout": {"type": "integer"}}}}},
]


def text(rng, rate):
    out = [rng.choice(SPECIALS) if rng.random() < rate else rng.choice(WORDS) for _ in range(rng.randint(1, 30))]
    return " ".join(out) if rng.random() < 0.7 else "".join(out)


def conversation(rng, k):
    rate = 0.0 if k % 4 == 0 else rng.choice([0.05, 0.2, 0.5])
    msgs, tools = [], (rng.sample(TOOLS, rng.randint(1, 2)) if rng.random() < 0.5 else None)
    if rng.random() < 0.6:
        msgs.append({"role": "system", "content": text(rng, rate)})
    for turn in range(rng.randint(1, 3)):
        if rng.random() < 0.25:
            parts = [{"type": "text", "text": text(rng, rate)} for _ in range(rng.randint(1, 3))]
            if rng.random() < 0.3:
                parts.insert(rng.randint(0, len(parts)), {"type": "image_url", "image_url": {"url": "data:,x"}})
            msgs.append({"role": "user", "content": parts})
        else:
            msgs.append({"role": "user", "content": text(rng, rate)})
        if rng.random() < 0.3:
            break
        a = {"role": "assistant", "content": text(rng, rate)}
        if rng.random() < 0.6:
            a["reasoning_content"] = text(rng, rate)
        if tools and rng.random() < 0.6:
            calls = []
            for c in range(rng.randint(1, 4)):   # parallel calls
                fn = rng.choice(tools)["function"]["name"]
                args = {"path": text(rng, rate)} if fn == "read_file" else {"cmd": text(rng, rate), "timeout": c}
                calls.append({"id": f"c{k}{turn}{c}", "type": "function",
                              "function": {"name": fn, "arguments": json.dumps(args, ensure_ascii=False)}})
            a["tool_calls"] = calls
            msgs.append(a)
            for call in calls:
                msgs.append({"role": "tool", "tool_call_id": call["id"], "content": text(rng, rate)})
        else:
            msgs.append(a)
    r = rng.random()
    kwargs = {"reasoning_effort": "none"} if r < 0.2 else {"reasoning_effort": rng.choice(["low", "max", 7])} if r < 0.5 else {}
    return msgs, tools, kwargs


def main():
    spec = importlib.util.spec_from_file_location("ds_reference_encoding", os.path.join(MODEL, "encoding", "encoding.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    release, rule = dsv._checkpoint_release(MODEL)
    tok = dsv.get_deepseek_v41_tokenizer(TokenizersBackend.from_pretrained(MODEL))
    backend = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    ref_tok = SimpleNamespace(backend_tokenizer=backend)
    rng = random.Random(1214)
    same_text = same_ids = 0
    fails = []
    for k in range(N):
        msgs, tools, kwargs = conversation(rng, k)
        ours = tok.apply_chat_template(copy.deepcopy(msgs), tools=tools, **kwargs)
        ours_text = str(tok.apply_chat_template(copy.deepcopy(msgs), tools=tools, tokenize=False, **kwargs))
        rmsgs = copy.deepcopy(msgs)
        if tools:
            system = next((m for m in rmsgs if m["role"] == "system"), None)
            if system is None:
                system = {"role": "system", "content": ""}
                rmsgs.insert(0, system)
            system["tools"] = copy.deepcopy(tools)
        effort = kwargs.get("reasoning_effort", "high")
        prompt = ref.encode_messages(rmsgs, thinking_mode="chat" if effort == "none" else "thinking",
                                     reasoning_effort=None if effort == "none" else effort)
        if release == "1214":
            ref_ids = ref.tokenize_prompt(prompt, ref_tok)
        else:
            ref_ids = backend.encode(str(prompt), add_special_tokens=False).ids
        if ours_text == str(prompt):
            same_text += 1
            if list(ours) == list(ref_ids):
                same_ids += 1
            else:
                fails.append(f"conversation {k}: token ids differ")
        else:
            fails.append(f"conversation {k}: rendered text differs")
    for f in fails[:10]:
        print("  FAIL", f)
    print(f"TOKENIZE CHECK ({release} release: {rule}): {N} conversations, text equal {same_text}, ids equal {same_ids}"
          + ("; ALL PASS" if same_ids == N else f"; {len(fails)} FAIL"))


if __name__ == "__main__":
    main()
