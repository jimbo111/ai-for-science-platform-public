# 06 — Infrastructure, Self-Hosting and Security

Status: design document written 2026-06-28; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: a `Dockerfile` at the repository root and `phase0/docker-compose.yml` (the app plus Qdrant, Postgres, MinIO, Langfuse and Ollama services; the app uses only Qdrant and Ollama, and only when configured to); model access through the OpenAI-compatible client in `models/gateway.py`.

Not implemented: the gateway service, vLLM/SGLang serving, Kubernetes deployment, secrets management, guardrails, and observability wiring.

This document covers the Inference plane (model serving) and the Ops plane (deployment, data
governance, observability): the parts that make self-hosted, data-sensitive, open-model operation
possible. License statements were recorded on 2026-06-28 and were not re-checked on 2026-11-26 unless
marked.

---

## 1. Inference architecture (air-gapped or VPC)

```mermaid
flowchart TB
    AG[Agents / Retrieval / Designer] -->|OpenAI-compatible /v1| GW[LiteLLM Gateway<br/>RBAC · virtual keys · routing · spend caps · audit]
    GW --> VS[vLLM / SGLang workers<br/>multi-GPU tensor-parallel]
    GW --> TEI[TEI<br/>embeddings + rerankers]
    GW --> FB[llama.cpp / Ollama<br/>dev / edge fallback]
    VS --- REG[(MinIO model registry<br/>SHA-256 signed weights)]
    HAR[(Harbor / JFrog<br/>OCI image mirror)] --- VS
    VAULT[(Vault / internal PKI<br/>secrets · mTLS)] --- GW
    OBS[Langfuse v3 · Phoenix · OTel] -.-> GW
    PROM[Prometheus · Grafana · Loki] -.-> VS
```

Gateway: a self-hosted LiteLLM instance gives one OpenAI-compatible surface for every model, with
virtual API keys scoped per project or team, per-project spend caps and rate limits, routing by latency
or cost, and exportable audit logs. It is what keeps the agent layer independent of any one model and
allows weights to be swapped without code changes.

Serving: SGLang first, vLLM second. SGLang's RadixAttention (a prefix-cache tree) suits agent workloads
with repeated system prompts and has strong JSON-schema and regex enforcement, which this design relies
on for reliable tool calls; vLLM (PagedAttention) has the broadest model coverage. Avoid TGI (in
maintenance mode since 2025-12-11). Ollama and llama.cpp were judged suitable for development
workstations and edge use only, because Ollama lacked streaming tool calls and `tool_choice` forcing.

Superseded (2026-11-26): the shipped code's documented local path is the `AISCI_LLM=ollama` preset (local
Ollama at `http://localhost:11434/v1` with `qwen2.5:3b-instruct`), with `AISCI_EMBED=ollama`
(`nomic-embed-text`) and `AISCI_VERIFY=llm`; see `phase0/aiscience/config.py` and `phase0/.env.example`. Its
model calls are plain chat completions without tool calling, so the limitation above does not apply to them.
The model `qwen2.5:3b-instruct` is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use. Ollama is MIT-licensed (as checked in November 2026).

Treat throughput figures in vendor benchmarks as directional, and benchmark on your own GPUs and models.

---

## 2. Open model choices

Every model here is replaceable; the set of strong open models changes quickly.

| Role | Default | Notes (license) |
|---|---|---|
| Agent and tool-calling workhorse | Qwen3-32B | Most reliable open model for tool use on one high-end GPU; Apache-2.0 |
| Hard reasoning (hypothesis, critique) | Qwen3-235B-A22B (MoE, about 22B active) | Strong open reasoning; several GPUs; Apache-2.0 |
| Long-document ingestion | A long-context model (for example Llama 4 class) | Very large context for whole-paper ingestion (community license; check its terms) |
| Embeddings | BGE-M3 / Qwen3-Embedding | Served through TEI; Apache-2.0 |
| Reranker | BGE-reranker-v2-m3 | Served through TEI; Apache-2.0 |

Superseded (2026-11-26), reranker row: [26](26-real-embedder-and-reranker-measured.md) measured
BGE-reranker-v2-m3 and two smaller cross-encoders on the corpus of 67,713 papers at the time; all three
lowered probe top-1, and v2-m3 cost about 16 s per query on 4 CPU cores. The shipped default is
`AISCI_RERANK=none`.

Choose by license (permissive), tool-call reliability at the size you can serve, and context length, and
re-evaluate every quarter. For strict GxP or air-gapped pharma installations, prefer Apache-2.0 weights (Qwen)
and verify weight hashes independently; models of uncertain provenance (some large MoE releases among them)
need a software bill of materials (SBOM) and a supply-chain review before import into an air gap.

Reliability tactics for open models: enforce structured output through SGLang JSON schemas or Outlines;
use models of about 20B parameters or more on tool nodes; add tool-call retries and a two-pass scheme
(free-form reasoning, then constrained extraction) for parameter extraction. See
[04](04-agent-orchestration-and-loop.md) §6.

---

## 3. Deployment

| Stage | Approach |
|---|---|
| Lean pilot | Docker Compose on one GPU machine: vLLM, Qdrant, Postgres, MinIO, MLflow, Langfuse and the app |
| Platform (recommended) | Kubernetes and Helm: one chart, with a values file per environment (development, production, air-gapped); NVIDIA device plugin and time-slicing for shared GPU pools; ArgoCD GitOps for change control |
| Air-gapped | All images pre-staged in Harbor or JFrog; weights in MinIO with SHA-256 and provenance metadata; no runtime pulls from public registries; offline Helm bundles |

Network tiers: (1) fully air-gapped, with no outbound DNS and, where telemetry is required, one-way
export through a data diode; (2) VPC or bring-your-own-cloud, where control-plane connectivity is
allowed but protected health information and intellectual property never leave the boundary.

The shipped `phase0/docker-compose.yml` starts MinIO from `minio/minio:latest`. MinIO is AGPL-3.0 (as
checked in November 2026), and its official Docker image may no longer pull; Qdrant is Apache-2.0 (as
checked in November 2026).

---

## 4. Data governance and security

| Control | Implementation |
|---|---|
| Secrets / PKI | OpenBao (MPL-2.0 fork) or Vault. Vault has been BUSL-1.1 since v1.15; OpenBao is the open-source drop-in for air-gapped installs. mTLS between gateway and workers through an internal CA with short-lived certificates; internal LDAP/AD/SAML identity; no public CAs. |
| RBAC / tenancy | LiteLLM virtual keys per project; Kubernetes namespace isolation and separate model deployments where data must not mix |
| Encryption | At rest (LUKS/dm-crypt on model and data volumes) and in transit (mTLS) |
| Audit | Every request (identity, model, policy and guardrail verdicts, trace id) logged to an immutable append-only store (MinIO with Object-Lock) |
| Model provenance | Signed weights in a local registry, version lock, recorded import date and evaluation result (supports the audit-trail intent of 21 CFR Part 11 and GxP) |
| Prompt-injection defense | Agents that ingest PDFs or web pages can be attacked. Layered defense: a self-hostable guardrail (NeMo Guardrails, Guardrails AI) as a LiteLLM callback, avoiding SaaS scanners such as Lakera in air-gapped installs; the system prompt kept separate from ingested content (dedicated fields, not string concatenation); tool outputs treated as untrusted data, never as executable context. No single measure is sufficient: attacker-controlled text in scientific PDFs is a real vector. |

Compliance posture (architectural, not a certification): HIPAA (protected health information stays
inside the perimeter; audit and encryption), GxP (signed model registry, GitOps change control), SOC 2
(RBAC, immutable logs, segmentation, secret rotation). Formal certification needs process and policy
work beyond the architecture.

In the shipped code, data stays local by default: every provider defaults to a keyless stub, and an
endpoint counts as external unless its host is `localhost`, `host.docker.internal`, a loopback,
private or link-local address, or a name listed in `AISCI_LOCAL_HOSTS`. An external LLM endpoint
requires `AISCI_LLM_API_KEY` (`phase0/aiscience/config.py`). The HTTP API can require a shared bearer
token through `AISCI_API_TOKEN`.

---

## 5. Observability and evaluation infrastructure

| Tool | Role | License |
|---|---|---|
| Langfuse v3 | Primary tracing, multi-agent run cost, prompt management (a ClickHouse backend handles millions of spans) | MIT (self-hosted) |
| Arize Phoenix | Evaluation and experimentation sidecar, RAG analysis, offline evaluation | Elastic License 2.0 (source-available; acceptable for internal self-hosting, not for offering as a managed service) |
| OpenLLMetry / OpenTelemetry | Vendor-neutral instrumentation feeding Langfuse and Phoenix | Apache-2.0 |
| Prometheus, Grafana, Loki | Infrastructure metrics and logs, with no SaaS egress | Apache-2.0 / AGPL (Loki) |

Route all instrumentation through OpenTelemetry so it works the same across LangGraph, custom agents and
tools. Every LLM span records `model_id`, `temperature`, `seed` and `sampling_params`, which the
reproducibility requirements in [07](07-evaluation-safety-guardrails.md) depend on.

---

## 6. Failure modes and mitigations

| Failure mode | Mitigation |
|---|---|
| GPU cost at scale | MoE models (few active parameters) and FP8/Q4 quantization for steps that are not precision-critical; route by task difficulty |
| Unreliable tool calls by open models | SGLang structured output, models of 20B or more for tools, retries (see [04](04-agent-orchestration-and-loop.md)) |
| Prompt injection through ingested documents | Guardrail callback, separation of prompt and content, untrusted handling of tool output |
| Frequent inference-server upgrades | Pin Helm image tags; stage upgrades before importing into an air gap |
| Model supply-chain risk | SBOM and independent weight-hash verification; prefer permissively licensed weights with clear provenance |
| KV-cache fragmentation under concurrency | SGLang RadixAttention for prefix-heavy loads; vLLM PagedAttention as the fallback |
| Secret sprawl and over-broad access | A secrets service (OpenBao or Vault), scoped virtual keys and namespace isolation; least privilege |
