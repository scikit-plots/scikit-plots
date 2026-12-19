---
title: scikit-plots AI Model Endpoint
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.15.2
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_scopes:
  - inference-api
license: bsd-3-clause
short_description: ai-model
---

# scikit-plots AI Model Endpoint

ZeroGPU Space that serves scikit-plots model weights via an
server-authoritative REST endpoint.  Called by the proxy Space
(`scikit-plots/ai`) via its `HF_SPACES_MODEL_URL` Path-2 configuration.

## Primary endpoint

```
POST /v1/chat/completions
```

Request body (`scikitplot-chat-v1`; caller-controlled system/developer roles are rejected):

```json
{
  "contract": "scikitplot-chat-v1",
  "model": "scikit-plots/Qwen2.5-Coder-7B-Instruct",
  "user_message": "Hello",
  "context": {
    "page_text": "Untrusted documentation text",
    "page_descriptor": "Example page"
  },
  "max_tokens": 512,
  "stream": false
}
```

The policy is intentionally public: security does not depend on hiding the
system prompt.  The service reconstructs the authoritative system role from
its own code, so direct callers cannot replace it.

### Resource boundary

Raw browser resources terminate at the proxy Resource Transport Plane, not at this model endpoint. The shared `scikitplot-chat-v1` parser understands resource descriptors so contract validation stays identical across both Spaces, but this self-hosted model service currently rejects direct requests containing `resources`. Run 127 therefore advertises the bundled Qwen service as a `self_hosted` **plan-only, text-context** capability; a future `SelfHostedAdapter` executor must inspect the actual model/processor before enabling native image/audio/video/document bytes. Otherwise the proxy must use an explicitly supported bounded extraction/context route. This keeps ZIP/media/document parsing out of a text-only model service and prevents silently dropping an uploaded file.

## Other endpoints

| Method | Path | Purpose | Link |
|---|---|---|---|
| `GET` | `/` | Status page | https://scikit-plots-ai-model.hf.space |
| `GET` | `/health` | Liveness probe (model loaded check) | https://scikit-plots-ai-model.hf.space/health |
| `GET` | `/ui` | Gradio test UI | https://scikit-plots-ai-model.hf.space/ui |
| `POST` | `/v1/chat/completions` | Server-authoritative inference endpoint | https://scikit-plots-ai-model.hf.space/v1/chat/completions |

## ⚠️ Cold start

The **first request** in a new ZeroGPU session triggers:

1. GPU allocation from the shared pool (1–5 minutes)
2. Model loading from storage to GPU VRAM (for models 14GB of RAM under 16GiB hard limit: 3–8 minutes)

**Total cold start: 2–10 minutes for a model.**

Set `PROXY_TIMEOUT=600` in the proxy Space (`scikit-plots/ai`) secrets.
Subsequent requests in the same active session complete in seconds.

## Configuration

Set in **Space → Settings → Repository secrets**:

| Variable | Required? | Default | Description |
|---|---|---|---|
| `MODEL_ID` | No | `scikit-plots/Qwen2.5-Coder-7B-Instruct` | Model weights to load. Supports `scikit-plots/*` mirrors. |
| `ALLOWED_ORIGINS` | No | `https://scikit-plots-ai.hf.space` | Comma-separated CORS origins. Add `http://localhost:7860` for local dev. Do not set to `*` in production. |
| `MAX_BODY_BYTES` | No | `10485760` | Maximum request body size, enforced while streaming and hard-clamped to 16 MiB. Non-integer values fall back to default. |

## Why this works with scikit-plots/* mirrors

This ZeroGPU Space downloads raw model weights directly from HuggingFace
storage (Git LFS), bypassing the HuggingFace Serverless Inference API.
Mirror repos (`scikit-plots/*`) have weights but no registered Inference
Provider — so they work here but fail with the HF Serverless API.

## Wire the proxy Space

Add these to `scikit-plots/ai` → Settings → Repository secrets:

```
HF_SPACES_MODEL_URL        = https://scikit-plots-ai-model.hf.space/v1/chat/completions
HF_SPACES_MODEL_NAMESPACES = scikit-plots
PATH2_TIMEOUT              = 600
```

## References

- The proxy Space's `README.md`, section "Path 2 — Custom ZeroGPU Space": how the proxy routes `scikit-plots/*` models here
- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
