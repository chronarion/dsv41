# Which DeepSeek-V4.1-Flash release the checkpoint directory holds (sourced by dsv41.sh, and by Derpseek's launcher).
#   dsv41_checkpoint MODEL_DIR   sets CHECKPOINT (1214 or 1017) and CKPT_RULE (why); returns 1 on a bad CHECKPOINT value
# The two releases share config.json and the tokenizer files byte for byte, so those cannot tell them apart. In order:
#   CHECKPOINT=1214 or CHECKPOINT=1017 in the environment wins;
#   1. encoding/encoding.py: the 1214 encoder defines tokenize_prompt, the 1017 one does not;
#   2. the git blob id of model.safetensors.index.json (each release's own index file);
#   3. the index's layout: 1214 spreads the vision tower's blocks over the layer shards (block 0 in shard 3), 1017 keeps
#      them in the first shard;
#   4. none of these: 1214, the current release, with a warning to set CHECKPOINT=1017 for the older one.
# What depends on it: how chat prompts are tokenized (1214: special-token spellings in message text and tool results
# are plain text, as the 1214 encoder's tokenize_prompt does; 1017: as one tokenizer encode of the rendered prompt) and
# the server's sampling defaults (1214: its model card, temperature 1.0 and top_p 1.0; 1017: temperature 1.0, top_p 0.95).
dsv41_checkpoint() {
  local m=$1 e=$1/encoding/encoding.py i=$1/model.safetensors.index.json b s
  case "${CHECKPOINT:-auto}" in
    1214|1017) CKPT_RULE="CHECKPOINT=$CHECKPOINT set"; return 0 ;;
    auto) ;;
    *) echo "CHECKPOINT=$CHECKPOINT: use 1214, 1017 or auto" >&2; return 1 ;;
  esac
  if [ -f "$e" ]; then
    if grep -q '^def tokenize_prompt' "$e"; then
      CHECKPOINT=1214; CKPT_RULE="encoding/encoding.py defines tokenize_prompt"
    else
      CHECKPOINT=1017; CKPT_RULE="encoding/encoding.py does not define tokenize_prompt"
    fi
    return 0
  fi
  if [ -f "$i" ]; then
    b=$({ printf 'blob %d\0' "$(stat -c %s "$i")"; cat "$i"; } | sha1sum | cut -c1-40)
    case "$b" in
      7c538bca9818b46aadcfd97986417d1848ac1d7f) CHECKPOINT=1214; CKPT_RULE="the 1214 weight index"; return 0 ;;
      54c85064dd92c8550471302e9ae59bedbbf96ca4) CHECKPOINT=1017; CKPT_RULE="the 1017 weight index"; return 0 ;;
    esac
    s=$(grep -o '"vision\.blocks\.0\.attn\.wqkv\.weight": *"model-[0-9]*-' "$i" | grep -o 'model-[0-9]*' | head -1)
    case "$s" in
      model-00003) CHECKPOINT=1214; CKPT_RULE="the weight index's layout (the vision blocks in the layer shards)"; return 0 ;;
      model-00001) CHECKPOINT=1017; CKPT_RULE="the weight index's layout (the vision tower in the first shard)"; return 0 ;;
    esac
  fi
  CHECKPOINT=1214
  CKPT_RULE="WARNING: could not tell which release $m holds; using 1214's settings (set CHECKPOINT=1017 for the 1017 release)"
}

# The server's sampling defaults for a release (vLLM --override-generation-config).
dsv41_generation_defaults() {
  case "$1" in
    1214) echo '{"temperature": 1.0, "top_p": 1.0}' ;;    # the 1214 model card
    *) echo '{"temperature": 1.0, "top_p": 0.95}' ;;      # 1017: unchanged since 1.0
  esac
}
