# Switchboard

A provider-agnostic LLM gateway. Point any OpenAI-compatible client at it and
get declarative routing, automatic failover across providers, semantic
caching, per-key rate limits and budgets, and first-class observability —
without touching application code.

```
your app ──▶ Switchboard ──┬──▶ OpenAI
                           ├──▶ Anthropic
                           ├──▶ self-hosted Ollama
                           └──▶ semantic cache (Redis)
```

```bash
docker compose up            # boots with zero API keys
open http://localhost:8080/dashboard
```

The demo policy routes to in-process mock providers, so routing, retries,
failover, caching, breakers, budgets and the live dashboard are all fully
exercisable before you supply a single credential.

---

## Why

Three problems show up the moment more than one team is calling an LLM API:

1. **Provider choice is hard-coded.** Switching a workload from GPT-4o to
   Claude, or spilling it onto a self-hosted model, means a code change and a
   deploy in every service that calls out.
2. **A provider outage is your outage.** Retries and fallbacks get
   reimplemented, badly, in each client.
3. **Spend is invisible until the invoice.** Nobody knows which team, route, or
   prompt shape is responsible for the bill.

Switchboard puts one hop in front of the providers and moves all three
concerns into a config file.

---

## What it does

| | |
|---|---|
| **OpenAI-compatible** | `POST /v1/chat/completions`, `GET /v1/models`. Existing SDKs work unchanged. |
| **Declarative routing** | Match on model glob, API-key tag, prompt size, or header; first match wins. |
| **Failover chains** | Each route is an ordered target list. Retryable failure or an open breaker walks to the next. |
| **Exponential backoff** | Per-target retries with full jitter; only transient statuses are retried. |
| **Circuit breakers** | N consecutive failures open a provider; a single probe closes it after a cooldown. |
| **Semantic cache** | Near-duplicate prompts served by embedding distance, not string equality. |
| **Rate limits & budgets** | Redis token bucket per API key, plus a rolling daily USD cap. |
| **Observability** | Prometheus metrics, structured JSON logs, `x-switchboard-*` response headers, live dashboard. |
| **Hot reload** | `POST /admin/reload` swaps routing policy; invalid policy leaves the running config untouched. |

---

## Quickstart

### Docker (no credentials needed)

```bash
docker compose up --build

curl -X POST localhost:8080/v1/chat/completions \
  -H 'Authorization: Bearer sk-demo-team' \
  -H 'content-type: application/json' \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"How do I rotate billing keys?"}],"temperature":0}' -i
```

```
HTTP/1.1 200 OK
x-switchboard-route: premium
x-switchboard-provider: demo-flaky
x-switchboard-cache: miss
x-switchboard-attempts: 3
x-switchboard-failover-from: demo-flaky
x-switchboard-latency-ms: 422.9
x-switchboard-cost-usd: 0.000174
```

Three attempts, because the demo's flaky provider fails twice before
recovering — that is the retry path, visible from the outside. Send the same
question reworded and the cache answers:

```
x-switchboard-cache: hit
x-switchboard-similarity: 1.0000
x-switchboard-latency-ms: 0.5
x-switchboard-cost-usd: 0.000000
```

### Local

```bash
make install
make demo          # zero-credential gateway on :8080
make bench         # synthetic traffic + cache savings report
make test
```

### With real providers

```bash
cp .env.example .env      # add OPENAI_API_KEY / ANTHROPIC_API_KEY
export SWITCHBOARD_CONFIG_PATH=routing.yaml
make run
```

### From an existing OpenAI client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-demo-team")
client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "hello"}],
)
```

---

## Routing policy

`routing.yaml` is the whole behavioural surface. Routes are evaluated top to
bottom, first match wins — it reads like a firewall rule set.

```yaml
providers:
  - name: ollama-llama3          # free per token, so it leads the cheap routes
    type: ollama
    model: llama3.1:8b
    weight: 3

  - name: openai-mini
    type: openai
    model: gpt-4o-mini
    api_key_env: OPENAI_API_KEY
    cost_per_1k_input: 0.00015
    cost_per_1k_output: 0.0006

routes:
  - name: bulk
    match:
      key_tags: [batch, internal]
      max_prompt_tokens: 4000
    targets: [ollama-llama3, openai-mini, static-fallback]
    strategy: weighted
    cache:
      threshold: 0.92            # loose: FAQ-shaped traffic
      ttl_s: 86400

  - name: code
    match:
      model: ["*code*", "*coder*"]
    targets: [anthropic-sonnet, openai-flagship]
    cache:
      threshold: 0.995           # tight: a stale hit here is harmful

  - name: default                # catch-all
    targets: [openai-mini, anthropic-haiku, ollama-llama3, static-fallback]

api_keys:
  - key: env:SWITCHBOARD_KEY_BATCH
    name: nightly-batch
    tags: [batch, internal]
    rpm: 120
    burst: 240
    daily_budget_usd: 15
```

**Match conditions:** `model` (globs), `key_tags` (any-of), `max_prompt_tokens`
/ `min_prompt_tokens`, `header` (exact), `stream`.

**Per route:** `targets` (ordered failover chain), `strategy`
(`failover` | `weighted`), `cache`, `retries`, `timeout_s`.

Validate before you deploy, reload without one:

```bash
switchboard validate routing.yaml
curl -XPOST localhost:8080/admin/reload -H "Authorization: Bearer $SWITCHBOARD_RELOAD_TOKEN"
```

---

## The semantic cache

Exact-match caching on LLM traffic barely fires: real callers vary whitespace,
punctuation, and phrasing between otherwise identical questions. Switchboard
embeds the prompt and compares it against recent entries in the same
namespace, serving a stored response when the best cosine similarity clears a
per-route threshold.

**Lookup path.** A namespace holds at most `cache_max_candidates` recent
entries, so an exact brute-force scan over one contiguous `float32` matrix is
both faster than an ANN index at this size and one fewer service to operate.
Redis holds the entries, so the cache survives restarts and is shared across
replicas.

**Correctness guards**, because a wrong hit is worse than a miss:

- Sampling parameters (`temperature`, `top_p`, `max_tokens`, `stop`) are part
  of the namespace key. A request at `temperature: 0.9` never reads an entry
  stored at `temperature: 0`.
- `scope_by_key: true` partitions per caller for multi-tenant routes.
- Only successful, non-empty, non-streaming responses are stored.
- The threshold is per route, not global.

**Embeddings.** `text-embedding-3-small` when an OpenAI key is present,
otherwise a dependency-free hashed bag of word unigrams, bigrams, and
character 4-grams. Recall is lower than a learned model, but it reliably
catches the whitespace/punctuation/word-order variants that make up most
near-duplicate traffic — and it needs no key, no model download, and no
network, which is why the gateway runs offline out of the box. If the
embedding API fails, the cache degrades to hashing rather than failing the
request: a cache is an optimisation, never a dependency.

**Measured on synthetic traffic** (`make bench`, 300 requests, 45% of them
rephrased duplicates, hashing embedder):

```
cache_hit_rate    0.347
cost_usd          0.067      # actually spent
cost_saved_usd    0.034      # avoided by cache hits
avg_latency_ms    80.7       # hits return in ~0.5ms
```

That is a **33% reduction against would-be spend** at this duplicate rate.
Real-world savings track how repetitive your traffic actually is — the
dashboard reports both numbers continuously so the claim stays honest.

---

## Reliability

```
request ─▶ rate limit ─▶ route ─▶ cache ─▶ target 1 ─(retryable)─▶ retry w/ backoff
                                              │                        │
                                        (breaker open)            (exhausted)
                                              ▼                        ▼
                                          target 2 ────────────────────┘
```

- **Retries** apply per target with full jitter (`delay = U(0, base · 2ⁿ)`,
  capped). Fixed delays reproduce the burst that caused the 429 in the first
  place.
- **Only transient statuses retry** — 408/409/425/429/5xx, timeouts, and
  transport errors. A 400 or 401 fails over immediately rather than burning
  the caller's latency budget.
- **Breakers** open after N consecutive failures per provider, then allow one
  half-open probe after a cooldown. An open breaker is skipped without dialling.
- **Rate limits** are a Redis token bucket driven by a single Lua script, so
  refill-and-consume is atomic across replicas. Losing Redis degrades to
  per-process buckets rather than locking every caller out.

---

## Observability

| Surface | What's there |
|---|---|
| `GET /dashboard` | Live: hit rate, p50/p95, spend vs. avoided spend, per-provider traffic, breaker state, recent requests. Polls `/admin/stats`, no build step. |
| `GET /metrics` | Prometheus: requests, provider calls, latency histogram, tokens, cost, cache events and similarity distribution, breaker gauges. |
| `GET /admin/stats` | JSON summary over a rolling window. |
| `GET /admin/routes` | Effective policy, defaults resolved. |
| `GET /admin/providers/health` | Live probe of every configured provider. |
| Response headers | `x-switchboard-route`, `-provider`, `-cache`, `-similarity`, `-attempts`, `-failover-from`, `-latency-ms`, `-cost-usd`. |
| Logs | Structured JSON via structlog, one line per `/v1` request. |

Starter PromQL lives in [`ops/prometheus.yml`](ops/prometheus.yml); run the
whole stack with `docker compose --profile observability up`.

---

## Layout

```
switchboard/
├── router/
│   ├── rules.py       policy models, matching, YAML loading
│   ├── engine.py      auth → limits → route → cache → retries → failover
│   └── breaker.py     per-provider circuit breaker
├── providers/         openai · anthropic · ollama · mock (one adapter each)
├── cache/
│   ├── semantic.py    namespacing, thresholds, store/lookup
│   ├── embeddings.py  OpenAI + hashing fallback
│   └── store.py       Redis / in-memory vector storage
├── api/               chat.py (inference) · admin.py (ops)
├── ratelimit.py       token bucket (Redis Lua + in-process fallback)
├── metrics.py         Prometheus collectors + rolling stats buffer
└── static/            the dashboard
```

`Gateway.complete()` in `router/engine.py` is the one place the whole
lifecycle is visible; start there.

---

## Testing

```bash
make test        # 72 tests, no network, no credentials
make cov
make lint typecheck
```

Provider adapters are tested against mocked upstreams with `respx`; routing,
failover, breaker transitions, cache semantics, and rate limiting are tested
through the real `Gateway`. CI additionally builds the image, boots it with
zero credentials, and asserts that a reworded prompt comes back with
`x-switchboard-cache: hit`.

---

## Configuration

Process settings are environment variables (`SWITCHBOARD_*`, see
[`.env.example`](.env.example)); traffic behaviour is `routing.yaml`. The split
is deliberate — anything an operator changes per deploy is env, anything that
changes how traffic flows is policy, and only policy is hot-reloadable.

Notable knobs: `SWITCHBOARD_REDIS_URL` (empty runs fully in-process),
`SWITCHBOARD_EMBEDDING_BACKEND` (`auto|openai|hashing`),
`SWITCHBOARD_CACHE_SIMILARITY_THRESHOLD`, `SWITCHBOARD_BREAKER_*`.

---

## Known limitations

Being explicit about what this does **not** do yet:

- **Streaming is emulated.** A `stream: true` request gets a well-formed SSE
  sequence, but the gateway resolves the completion fully before emitting it —
  it has to, to decide on failover and to write the cache. Token-level
  passthrough needs the cache write moved to a tee, which is the next
  substantial piece of work.
- **Tool calls and multimodal content** pass through the OpenAI-shaped path but
  are not translated for the Anthropic adapter.
- **Daily budgets are per process.** Rate limits are shared across replicas via
  Redis; budgets are not yet.
- **Costs are estimates** from the pricing table in `routing.yaml`, not from
  provider invoices, and providers that don't report usage get a ~4 chars/token
  approximation.
- **The cache scans recent entries only** (`cache_max_candidates` per
  namespace). That is the right trade at this size; a much larger working set
  wants a real ANN index.

---

## License

MIT — see [LICENSE](LICENSE).
