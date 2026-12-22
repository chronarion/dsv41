# vLLM 0.32 patches (mounted over the image's files by `dsv41.sh`)

Backport of vLLM #61161 ("Avoid reusing random draws across block verification rounds", merged 2026-10-15, after
0.32): block verification and DSpark's drafting noise take a per-draft-step seed, `spec_step_seed(seed, i) = seed ^
(i << 32)`, so a position verified again in a later round gets fresh randomness. Without it vLLM 0.32's sampled (T > 0)
speculative decoding with `rejection_sample_method: block` is not exactly distribution-preserving (vLLM issue #61114;
measured here with the PR's multi-round test: P = 0.419 for a target of 0.5 at the third position).

| file | image path | change |
|---|---|---|
| `gumbel.py` | `vllm/v1/worker/gpu/sample/gumbel.py` | adds `spec_step_seed`; drafting draws (`gumbel_block_argmax` with a logits cache) use the step seed |
| `rejection_sampler_utils.py` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | block verification's uniforms use the step seed |

Both are the image's files (md5 06738070... / 9ef4edc4...) plus the hunks marked `dsv41 C1`. ds41's fused Markov loop
(`kernels/vendor/ds41/w6-moe/markov/w6mk.cu`) and W5 loop (`fastpath/w5_markov.py`) carry the same step seed.

`deepseek_v41_encoding.py` (`vllm/tokenizers/deepseek_v41_encoding.py`, the image's file plus the hunk marked `dsv41 A1`):
`reasoning_effort` also accepts OpenAI's `minimal` (low's budget, 50) and `medium` (62, halfway between low and high).
vLLM 0.32 accepted only low / high / xhigh / max and an integer, so agent clients that send `medium` got HTTP 400.

`sampling_params.py` (`vllm/sampling_params.py`, the image's file plus the hunk marked `dsv41 A2`): `min_p` and
`logit_bias` are accepted with speculative decoding. vLLM 0.32 refused both up front for every model. The GPU model
runner V4.1 uses applies both to every verified position before rejection sampling, the same way it already applies
top-k, top-p, `min_tokens` and `allowed_token_ids` there, so the output keeps the requested distribution.
`bench/api_check.py` checks it: a +100 bias holds at every position, `min_p` 0.999 at temperature 1 equals greedy, and
no sampled token falls below `min_p`'s bound.

`deepseek_v41.py` (`vllm/tokenizers/deepseek_v41.py`, the image's file plus the hunk marked `dsv41 A3`): the chat path
tokenizes the rendered prompt one special-token-delimited piece at a time, with an LRU cache of pieces (8M tokens),
and encodes a long new piece as parallel chunks (`encode_batch`), cut only where no pre-tokenizer pattern can span the
cut (a space between two ASCII letters, or a newline before an ASCII letter). The tokenizer has an empty normalizer and
no added token strips whitespace, so the ids equal one `encode` of the whole prompt; checked on ~1,400 texts and the
renderer's call arguments. The encoder keeps its own Rust tokenizer: HF's `__call__` leaves truncation set on the shared
one. Requests with `truncate_prompt_tokens` or other arguments take the stock call.

`detokenizer.py` (`vllm/v1/engine/detokenizer.py`, the image's file plus the hunk marked `dsv41 A4`): the incremental
detokenizer's decode stream is primed with the prompt's last 64 tokens instead of all of them. Its first step decoded
everything it was primed with (46 ms at 157K tokens) on the API server's output loop, which serves every stream; the
generated text is the same (checked on 1,672 prompt / continuation pairs, `skip_special_tokens` on and off).


`deepseek_v41.py` and `deepseek_v41_encoding.py` also carry the two code hunks of vLLM #62199 (merged 2026-10-19,
after 0.32; marked `vLLM #62199`), issue #11: in thinking mode, a user message that holds only tool results no longer
starts a new turn, so a request with tool-call history but no `tools` keeps the reasoning of the assistant turn that
made the call (it rendered `<｜Assistant｜></think>` instead of `<｜Assistant｜><think>...</think>`); and a literal
`<｜deepseek_image｜>` in message text is rejected (HTTP 400) instead of rendered as an image placeholder with no
image. The checkpoint's reference encoder (`encoding/encoding.py`) applies the same rule.

1.12, the 1214 checkpoint's tokenizing (hunks marked `dsv41 A5` and `dsv41 A6`). DeepSeek-V4.1-Flash-1214's reference
encoder renders the same prompt text as 1017's but keeps the boundaries of its template markers (a `str` subclass with
spans) and tokenizes with them (`tokenize_prompt`): the markers keep their ids, and text between them is encoded with
the tokenizer's added tokens switched off, so a special-token spelling inside a message or a tool result is ordinary
text. `deepseek_v41_encoding.py` (A5) carries that span tracking from the 1214 checkpoint's `encoding/encoding.py`
(DeepSeek, MIT; its licence is `LICENSE.deepseek`) into vLLM's encoder copy, marker for marker; the rendered text is
unchanged. `deepseek_v41.py` (A6)
encodes a rendered chat prompt by its spans when the checkpoint is 1214 (the launchers pass `DSV41_CHECKPOINT`; without
it the same checks as `checkpoint.sh` run on the model directory), and exactly as before with 1017. Plain-text prompts
(the completions API) keep the one-encode way, as the 1214 reference does for raw strings. Checked on CPU: 400 generated
conversations (special-token spellings in user text, tool results, tool arguments, reasoning, system prompts and tool
schemas; images; parallel tool calls) give 1214's reference token ids exactly in 1214 mode, and 1.11's texts and ids
exactly in 1017 mode; the 1214 encoder's own tests pass.

`dsv41.sh` (1.12) also passes `VLLM_DSV41_STRUCTURAL_DSML` from the environment to the server; before, setting it had no
effect.

`parser_deepseek_v41.py` (mounted over `vllm/parser/deepseek_v41.py`), issue #12: J-M-Recipes' structural-closers
overlay of the DeepSeek-V4.1 tool parser (Apache-2.0, vLLM's SPDX header; `J-M-Recipes/recipes` at `08650ec`, file
`recipes/dgx-spark-4x/deepseek-v4.1-flash-vllm-tp4-sparknet/overlays/dsml-structural/vllm/parser/deepseek_v41.py`,
sha256 `1c309d19...4da3ba`, unchanged; the same author's upstream PR is vLLM #66135, open). DSML has no escaping, so
the stock parser cut a tool argument at any DSML closer inside it: the argument was dropped or truncated and streaming
emitted unterminated JSON (9 of the 13 cases in #12, every streaming mode). The overlay treats `</parameter>` as the end
of a value only when whitespace and a new parameter head, or the end of the arguments, follow it, and holds an
`</invoke>` / `</calls>` met inside an open argument until what follows shows whether it is structure. Checked here:
all 9 failing cases fixed in every mode, and byte-identical to the stock parser on the matrix's ordinary cases and on
600 randomized ordinary tool-call outputs (1,210 calls; non-streamed and streamed in 1 / 3 / 7 / all-token chunks).
Known limits (the overlay's own): a value holding `</parameter>` followed by whitespace and a new parameter head reads
as two arguments, and a call cut by `max_tokens` still streams unterminated JSON. `VLLM_DSV41_STRUCTURAL_DSML=0`
restores the stock parser.

`serving.py` (`vllm/entrypoints/anthropic/serving.py`, the image's file (md5 7865d992...) plus the hunks marked
`vLLM #63594`), issue #14: backport of vLLM #63594 ("Probe non-jinja renderers for inline system message support
(Anthropic API)", merged 2026-10-29, after 0.32; vLLM issue #60537). On `/v1/messages`, vLLM 0.32 decides whether
inline `role: system` messages must be merged into the leading system prompt by rendering a sample with the jinja chat
template. A non-jinja renderer such as DeepSeek V4.1's encoder (`--tokenizer-mode deepseek_v41`) has no template unless
`--chat-template` is given, so 0.32 always merged them. Claude Code sends such messages mid-conversation (per-turn
reminders, hooks, subagents), so each new one changed the start of the prompt and the whole conversation missed the
prefix cache. The backport renders a probe (`system, user, system, user`) through the renderer itself and keeps inline
system messages in place when they render in order as distinct system turns, which V4.1's encoder does. The PR's
tests: 2 of 7 pass on the image's file, 7 of 7 with this one. On a GB300 serving Claude Code agents (long sessions,
prompts mostly 100K-500K tokens), the share of prompt tokens computed rather than read from the prefix cache fell from
about 87% to about 1% (`vllm:prompt_tokens_by_source_total`); prefill and decode throughput are unchanged.
