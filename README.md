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

The runner fails closed when data credentials are missing. It does not create synthetic observations, approve production deployment, or place live orders. The CIO can approve only after the audit, trading, risk, and stress gates pass.
