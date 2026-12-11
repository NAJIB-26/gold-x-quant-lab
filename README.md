# gold-x-quant-lab

CrewAI sequential research workflow for an institutional-style, research-only XAU/USD quant lab.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill real FRED/Twelve Data credentials and at least one LLM provider key/model.
python main.py
```

## Streamlit

Streamlit Cloud should use `app.py` as the main file. Run locally with:

```bash
streamlit run app.py
```

`llm_router.py` provides ordered failover across Gemini, Groq, OpenRouter, Cerebras, FCC, and Ollama. Configure `LLM_PROVIDER_ORDER` and the corresponding `MODEL_*` values. The router advances on quota exhaustion, rate limits, timeouts, and transient server errors. It does not retry fabricated data, and it stops with `RESOURCE_REQUEST` when no provider is configured.

## Free Claude Code (FCC)

FCC is an optional OpenAI-compatible LLM proxy; it is not bundled into this repository or installed as a Python dependency. The upstream project currently requires Python 3.14.10, while this project runs on Python 3.11, so install and run FCC separately using its [official Quick Start](https://github.com/Alishahryar1/free-claude-code#quick-start). FCC is licensed separately under AGPL-3.0-only.

Start `fcc-server`, configure a provider and select a model in the FCC Admin UI, then set these values in `.env`:

```dotenv
LLM_PROVIDER_ORDER=fcc,gemini,groq
FCC_BASE_URL=http://127.0.0.1:8082/v1
MODEL_FCC=<exact-model-id-shown-by-fcc>
FCC_API_KEY=
```

Use the exact model ID returned by FCC's `/v1/models` endpoint. If FCC Proxy Authentication is enabled, set `FCC_API_KEY` to its bearer token; otherwise leave it empty. The shared LLM router supplies this provider to every CrewAI agent. FCC must be reachable from the same runtime as the app; the default loopback URL is for local use and is not reachable from GitHub-hosted runners or Streamlit Cloud. For hosted runs, configure `FCC_BASE_URL` to a trusted, securely reachable FCC endpoint and store its token as a secret. Do not expose an unauthenticated FCC server to the public internet.

The runner fails closed when data credentials are missing. It does not create synthetic observations, approve production deployment, or place live orders. The CIO can approve only after the audit, trading, risk, and stress gates pass.
