# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import array
import collections
import copy
import hashlib
import json
import os
import re
import threading
from typing import Any

from transformers import BatchEncoding, TokenizersBackend

from vllm.logger import init_logger
from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    _join_prompts,
    _Prompt,
    _special,
    encode_messages,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

logger = init_logger(__name__)


# dsv41 A6: which checkpoint release's tokenizing the chat path follows. The launchers (dsv41.sh, Derpseek's
# derpseek.sh; checkpoint.sh) pass DSV41_CHECKPOINT; without it the same checks run here on the model directory:
# the 1214 encoder defines tokenize_prompt; else each release's own weight index (git blob id); else the index's
# layout (1214 spreads the vision blocks over the layer shards); else 1214.
_INDEX_BLOBS = {
    "7c538bca9818b46aadcfd97986417d1848ac1d7f": "1214",
    "54c85064dd92c8550471302e9ae59bedbbf96ca4": "1017",
}


def _checkpoint_release(model_dir: str | None) -> tuple[str, str]:
    value = os.environ.get("DSV41_CHECKPOINT", "")
    if value in ("1214", "1017"):
        return value, f"DSV41_CHECKPOINT={value}"
    if model_dir and os.path.isdir(model_dir):
        encoder = os.path.join(model_dir, "encoding", "encoding.py")
        if os.path.isfile(encoder):
            with open(encoder, encoding="utf-8", errors="replace") as f:
                if any(line.startswith("def tokenize_prompt") for line in f):
                    return "1214", "encoding/encoding.py defines tokenize_prompt"
            return "1017", "encoding/encoding.py does not define tokenize_prompt"
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, "rb") as f:
                data = f.read()
            release = _INDEX_BLOBS.get(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest())
            if release:
                return release, f"the {release} weight index"
            shard = json.loads(data).get("weight_map", {}).get("vision.blocks.0.attn.wqkv.weight", "")
            if shard.startswith("model-00003-"):
                return "1214", "the weight index's layout"
            if shard.startswith("model-00001-"):
                return "1017", "the weight index's layout"
    return "1214", "could not tell which release the checkpoint is; using 1214's (set DSV41_CHECKPOINT=1017 for 1017)"


def _reject_image_placeholder(text: Any) -> None:
    # vLLM #62199
    if isinstance(text, str) and IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"Message text contains image special token {IMAGE_PLACEHOLDER!r}; "
            "provide images as image content parts."
        )


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[dict[str, Any]]:
    result = [dict(message) for message in copy.deepcopy(messages)]
    for message in result:
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        _reject_image_placeholder(message.get("reasoning_content"))
        content = message.get("content")
        if isinstance(content, str):
            _reject_image_placeholder(content)
        elif isinstance(content, list):
            parts = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    _reject_image_placeholder(block.get("text"))
                    parts.append(block.get("text", ""))
                elif part_type in ("image_url", "input_image", "image_pil"):
                    parts.append(_special(IMAGE_PLACEHOLDER))  # dsv41 A5: a template marker, not text
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = _join_prompts(parts, "\n\n")
    return result


# dsv41 A3: the chat path tokenizes the rendered prompt one added-token-delimited segment at a time, with an LRU cache
# of segments, and encodes a long uncached segment as parallel chunks (encode_batch). The tokenizer has an empty
# normalizer and no added token strips whitespace, so added tokens are extracted (leftmost-longest) before
# pre-tokenizing and the text between them encodes independently: the ids equal encode(prompt). A chunk boundary sits
# only where no pre-tokenizer pattern can span it (a space between two ASCII letters, or a newline followed by an
# ASCII letter), so the chunks' ids concatenate to the segment's ids too. Agent conversations grow append-only and
# clients resend the same prompt, so a request re-tokenizes only its new segments; a long new segment is ~5x faster.
_CUT = re.compile(r"(?<=[A-Za-z]) (?=[A-Za-z])|(?<=\n)(?=[A-Za-z])")
_CHUNK_CHARS = 32_000


class _SegmentEncoder:
    def __init__(
        self, tokenizer, added_vocab: dict[str, int], max_cached_tokens: int = 8_000_000, literal: bool = False
    ) -> None:
        # its own Rust tokenizer: HF's __call__ leaves truncation / padding set on the shared backend
        # (enable_truncation(max_length) persists between calls), which would truncate these encodes silently
        from tokenizers import Tokenizer

        data = tokenizer.backend_tokenizer.to_str()
        if literal:
            # dsv41 A6: the 1214 encoder's literal tokenizer: the same tokenizer without its added tokens, so a
            # special-token spelling between template markers is encoded as ordinary text
            spec = json.loads(data)
            spec["added_tokens"] = []
            spec["padding"] = None
            spec["truncation"] = None
            data = json.dumps(spec, ensure_ascii=False)
        self._backend = Tokenizer.from_str(data)
        self._backend.no_truncation()
        self._backend.no_padding()
        self._added = dict(added_vocab)
        self._split = re.compile("(" + "|".join(map(re.escape, sorted(self._added, key=len, reverse=True))) + ")")
        self._cache: collections.OrderedDict[str, array.array] = collections.OrderedDict()
        self._cached_tokens = 0
        self._max_cached_tokens = max_cached_tokens
        self._lock = threading.Lock()

    def encode(self, prompt: str) -> list[int]:
        ids: list[int] = []
        for index, part in enumerate(self._split.split(prompt)):
            if index % 2:
                ids.append(self._added[part])
            elif part:
                ids.extend(self._segment(part))
        return ids

    def encode_spans(self, prompt: _Prompt) -> list[int]:
        """dsv41 A6 (literal encoders only): the 1214 encoder's tokenize_prompt. The prompt's spans (the template
        markers) keep their ids; the text between them is encoded without added tokens."""
        ids: list[int] = []
        cursor = 0
        for start, end in prompt.special_spans:
            if start > cursor:
                ids.extend(self._segment(prompt[cursor:start]))
            token = prompt[start:end]
            if token not in self._added:
                raise ValueError(f"Tokenizer does not define control token {token!r}")
            ids.append(self._added[token])
            cursor = end
        if cursor < len(prompt):
            ids.extend(self._segment(prompt[cursor:]))
        return ids

    def _chunks(self, text: str) -> list[str]:
        n = len(text) // _CHUNK_CHARS
        if n < 2:
            return [text]
        step, out, start = len(text) // n, [], 0
        for k in range(1, n):
            m = _CUT.search(text, max(start + 1, k * step))
            if m is None:
                break
            out.append(text[start:m.start()])
            start = m.start()
        out.append(text[start:])
        return out

    def _segment(self, text: str) -> array.array:
        with self._lock:
            hit = self._cache.get(text)
            if hit is not None:
                self._cache.move_to_end(text)
                return hit
        chunks = self._chunks(text)
        if len(chunks) == 1:
            ids = array.array("i", self._backend.encode(text, add_special_tokens=False).ids)
        else:
            ids = array.array("i")
            for e in self._backend.encode_batch(chunks, add_special_tokens=False):
                ids.extend(e.ids)
        with self._lock:
            if text not in self._cache:
                self._cache[text] = ids
                self._cached_tokens += len(ids)
                while self._cached_tokens > self._max_cached_tokens and self._cache:
                    _, evicted = self._cache.popitem(last=False)
                    self._cached_tokens -= len(evicted)
        return ids


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    segments = _SegmentEncoder(tokenizer, added_vocab)  # dsv41 A3
    # dsv41 A6: with the 1214 checkpoint, chat prompts are tokenized as its encoder's tokenize_prompt does: the template
    # markers keep their ids and special-token spellings inside message text and tool results are plain text. With
    # 1017, a chat prompt is one encode of the rendered string, as before (the 1017 reference encoder's way).
    release, rule = _checkpoint_release(getattr(tokenizer, "name_or_path", None))
    spans = _SegmentEncoder(tokenizer, added_vocab, literal=True) if release == "1214" else None
    logger.info("DeepSeek-V4.1 chat tokenizing: the %s release's (%s)", release, rule)

    def encode_chat(prompt: str) -> list[int]:
        if spans is not None and isinstance(prompt, _Prompt):
            return spans.encode_spans(prompt)
        return segments.encode(prompt)

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            conversation = _normalize_messages(messages)
            if tools:
                system = next((m for m in conversation if m["role"] == "system"), None)
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = tools

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
            )
            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    key: kwargs[key]
                    for key in ("truncation", "max_length")
                    if key in kwargs
                }
                if spans is not None:  # dsv41 A6: 1214 (right-side truncation, as the tokenizer's own default)
                    ids = spans.encode_spans(prompt)
                    if tokenizer_kwargs.get("truncation"):
                        limit = tokenizer_kwargs.get("max_length") or self.model_max_length
                        ids = ids[:limit]
                    return ids
                if tokenizer_kwargs:
                    return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
                return segments.encode(prompt)  # dsv41 A3: same ids as self.encode(prompt, add_special_tokens=False)
            return prompt

        def __call__(self, text=None, *args, **kwargs):
            # dsv41 A3: the renderer tokenizes the rendered chat prompt here (tokenizer(prompt, truncation=...,
            # max_length=..., add_special_tokens=False)); the segment encoder returns the same input_ids
            # (dsv41 A6: a rendered chat prompt with the 1214 checkpoint as its encoder's tokenize_prompt does; other
            # text, such as a completion prompt, as one encode)
            if (isinstance(text, str) and not args and kwargs.get("add_special_tokens") is False
                    and set(kwargs) <= {"add_special_tokens", "truncation", "max_length"}):
                ids = encode_chat(text)
                limit = kwargs.get("max_length")
                if not (kwargs.get("truncation") and limit is not None and len(ids) > limit):
                    return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})
            return super().__call__(text, *args, **kwargs)

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
