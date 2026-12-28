# Transactional Continuations

Helios exposes a native HTTP/2 gRPC turn-boundary continuation service
(`flare.continuations.v1.ContinuationService`, defined in
[helios/proto/continuations.proto](../helios/proto/continuations.proto)) on the
same listener port as the HTTP/1.1 inference routes.

## Transport, discovery, and authentication

- **Single-port multiplexing:** `helios/src/server.rs` serves HTTP/1.1 routes
  (`/v1/responses`, `/v1/chat/completions`, `/v1/messages`, `/v1/systemone`,
  and media endpoints) alongside HTTP/2 `tonic` gRPC routes on one listener
  (`hyper_util::server::conn::auto` over `axum`).
- **Shared Bearer authentication:** When a serving API key is configured,
  `authorize` verifies `Authorization: Bearer <key>` for gRPC requests as well
  as HTTP routes, returning `grpc-status: 16` (`UNAUTHENTICATED`) on missing or
  invalid credentials.
- **mDNS advertisement:** `flare/src/mdns.rs` includes `"continuations-grpc"`
  in the `_ai-gateway._tcp.local.` `protocols` TXT attribute for text-capable
  serving cores and advertises loopback binds strictly on the loopback
  interface for same-machine discovery without emitting LAN packets.

## Service surface (`flare.continuations.v1.ContinuationService`)

| RPC | Purpose |
| --- | --- |
| `GetCapabilities` | Reports loaded `model_id`, aliases, `max_model_len`, `vocab_size`, `max_concurrency`, `strict_tools`, `speculative_grammar_delivery`, `tool_parser_kind`, `allow_logprobs`, `core_parameters`, `default_max_tokens`, `prefill_chunk_size`, sleep state, vision capabilities (`supports_vision`, `max_image_bytes`, `max_images_per_prompt`), and the `reasoning_effort` vocabulary (`reasoning_efforts`, `default_reasoning_effort`): the core's declared list or, when the contract declares none, the levels its prompt encoder or prepared chat template implements, with the level a turn that names none is served. Both are empty when that frontend implements no level; a derived list is advisory and does not reject a turn. |
| `CreateContinuation` | Creates an in-memory continuation record from initial messages, static tool schemas, `core_parameters`, `cache_salt`, and optional `reasoning_effort`, with optional zero-decode prompt prefill (`prefill: true`). |
| `GetContinuation` / `DeleteContinuation` | Looks up or removes an in-memory continuation record. When `DeleteContinuation.evict_prefix_cache` is true, Helios also reaps cancelled requests and eagerly evicts unpinned GPU prefix-cache checkpoints along the deleted continuation's branch strictly beyond `evict_stop_continuation_id` (or `parent_continuation_id` when unset) without advancing GDSF cache-pressure inflation, returning `evicted_checkpoints` and `evicted_pages`. |
| `Append` | Client-streaming zero-decode background prefill (`max_new_tokens = 0`, zero age price) publishing an `Anchor` checkpoint. Clients stream incremental chunks (`flush_prefill: true`) so post-tool prefill overlaps with local command execution. `Append` inherits the parent continuation's resolved `reasoning_effort` template options so subsequent `require_exact_prefix` turns match the prefilled prefix. Setting `AppendHeader.ephemeral_prefix_cache = true` keeps newly published checkpoints in GPU VRAM only (suppressing host-tier offload offers), evicts superseded intermediate `flush_prefill` side-leaves once a later chunk or final prefill replaces them, and eagerly evicts checkpoints published beyond the parent prefix if the stream aborts or fails before completing. |
| `Session` | Bidirectional single-branch turn stream handling `StartTurn` (immutable inherited headers, grammar-only `TOOL_CHOICE_ALLOWED` subsetting, `require_exact_prefix` verification, structured `AnswerConstraint`, sampling, `continue_final_message`, `reasoning_effort`, `ephemeral_prefix_cache`) and `CancelTurn`. Setting `StartTurn.ephemeral_prefix_cache = true` keeps newly published checkpoints in GPU VRAM only and eagerly evicts checkpoints published beyond the matched parent prefix if the turn is cancelled, disconnected, or errors before saving a continuation. `StartTurn.reasoning_effort` resolves standard level names through the same ladders as the HTTP routes and fails with `invalid_argument` outside a core-declared vocabulary; a turn that names none is served the core-declared `default_reasoning_effort`, or the encoder default when the core declares none. |

## Runtime execution invariants

- **Zero-decode `prefill_only` anchoring:** `Append` and
  `CreateContinuation(prefill: true)` submit `prefill_only` prompts
  (`max_new_tokens = 0`, `preserve_message_anchor = true`, zero age price).
  In `helios/src/model/packing.rs`, captured `INIT` kernels receive
  `MaxNewTokens = 1` so device slot status enters `RUNNING` and `PREFILL`
  executes normally, while `frame.samples[row] = 0` suppresses token sampling
  and publishes the prompt-end `Anchor` checkpoint on existing Format 2, 4, and
  6 signed cores without core re-export.
- **Bounded in-memory continuation store and exact prefix guarantees:**
  `helios/src/server/continuations.rs` retains continuation handles, exact
  prompt/generated token sequences, and incremental `RenderedPrefix` state in
  an in-memory LRU map bounded at 1,024 entries and 1 GiB (rejecting records
  that exceed the store byte budget with `resource_exhausted` instead of
  silently dropping them). Chaining `Append`
  or `StartTurn` off a `parent_continuation_id` inherits `tools`,
  `core_parameters`, and `cache_salt` immutably (rejecting header changes with
  `failed_precondition`). `TOOL_CHOICE_ALLOWED` restricts callable tools solely
  in the grammar and output validator without modifying rendered `tools`,
  `tool_choice`, or message 0 (`system`), even when paired with an
  `AnswerConstraint`. Setting `StartTurn.require_exact_prefix = true` verifies
  token-for-token before admission that the rendered prompt starts with the
  parent continuation's exact token prefix and fails closed with
  `failed_precondition` on any divergence, while `TurnStarted` reports both
  `parent_prefix_tokens` and KV `reused_tokens`. Selene's `--prefix-cache-disk`
  matches replayed prefixes by token hash across server restarts.
- **Sleep drain:** `Worker::handle_sleep_inner` flushes pending outbound Selene
  publications and deferred stores before setting `draining_for_sleep` and
  unmapping VMM physical backing.
