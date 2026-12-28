# gold-x-quant-lab

CrewAI sequential research workflow for an institutional-style, research-only XAU/USD quant lab. The recommended run path is GitHub Actions; no local Python, CrewAI installation, or local execution is required.

## Run on GitHub Actions

1. In the repository, open **Settings → Secrets and variables → Actions**.
2. Add these repository secrets:
   - `FRED_API_KEY`
   - `TWELVE_DATA_API_KEY`
   - At least one LLM key: `GEMINI_API_KEY` (Google AI Studio) or `OPENROUTER_API_KEY`
3. The default provider order is `openrouter`, with `MODEL_OPENROUTER=auto`. In auto mode the router reads OpenRouter's live model catalog, selects currently zero-priced models, prefers tool-capable models when tools are requested, and rotates through at most `OPENROUTER_MAX_FREE_MODELS` candidates after retryable failures. Set a concrete `MODEL_OPENROUTER` only when a pinned model is required.
4. Gemini/Google AI Studio is opt-in via `LLM_PROVIDER_ORDER=gemini,openrouter` and `MODEL_GEMINI`. Native Gemini tools are disabled in the router until a dedicated thought-signature adapter is validated; Gemini 3.x must not be selected for the current adapter.
5. Open **Actions → Gold X Quant Lab → Run workflow**, select `main`, and start the run. Pushes to `main` also start the workflow automatically.
6. When the run finishes, download the `gold-x-quant-lab-report-*` artifact from its summary. It contains the run output and CIO report.

The workflow runs on GitHub-hosted `ubuntu-latest` with Python 3.11. It fails closed when data credentials or a configured LLM provider are unavailable; it does not create synthetic observations, approve production deployment, or place live orders.

If a configured LLM provider returns a quota or billing response such as HTTP
402, the run is recorded as an auditable `NO_GO` with a `RESOURCE_REQUEST` and
published artifacts. This expected blocked research state no longer makes the
workflow itself fail; malformed gate artifacts and failed tests remain hard
failures.

## Optional local development

Local execution is not required to run the quant lab. If developing locally, install the dependencies and provide credentials through `.env`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python main.py
```

## Streamlit

Streamlit is an optional dashboard; GitHub Actions can run the report without it. `app.py` is the dashboard entrypoint. Configure these keys in **Streamlit Cloud → App settings → Secrets**:

```toml
FRED_API_KEY = "..."
TWELVE_DATA_API_KEY = "..."
OPENROUTER_API_KEY = "..." # optional fallback
MODEL_OPENROUTER = "auto"
GROQ_API_KEY = "..." # optional primary or fallback
# Ordered chain, strongest first; each model has its own free daily quota on Groq.
MODEL_GROQ = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
MODEL_GEMINI = "gemini-flash-latest,gemini-flash-lite-latest"
LLM_PROVIDER_ORDER = "groq,gemini,openrouter"
```

Use the exact name `GROQ_API_KEY`; `GROK_API_KEY` is a typo and will not be read. Each provider in `LLM_PROVIDER_ORDER` must have its matching API key and `MODEL_*` setting. `MODEL_GROQ`, `MODEL_GEMINI` and a pinned `MODEL_OPENROUTER` accept a comma-separated ordered list: the router moves to the next model on 429/quota exhaustion or any provider failure, then to the next provider. Unset, the defaults above apply. Free-tier limits change often; verify them on the providers' pages. For example, `groq,openrouter` tries Groq first and falls back to OpenRouter. If OpenRouter's free daily quota is exhausted, requests can continue through Groq when both are configured. Never commit real keys to GitHub.

Each Streamlit crew run now receives a unique `streamlit_<timestamp>` run id and writes non-secret audit artifacts under `artifacts/<run_id>/`: `agent_trace.json`, `task_outputs.json`, `final_cio_report.txt`, `llm_diagnostics.json`, and `run_manifest.json`; failed runs also write `error.json`. JSON writes are atomic, outputs are redacted for common bearer/API-key forms, and manifests always declare `paper_only=true` and `live_execution_allowed=false`. Streamlit Cloud's local filesystem is not a durable cross-deployment store, so copy these artifacts to an external store or CI artifact if long-term retention is required.

For permanent hosted retention, configure a dedicated private GitHub audit repository in Streamlit Secrets: `AUDIT_STORE_GITHUB_TOKEN`, `AUDIT_STORE_GITHUB_REPO`, `AUDIT_STORE_GITHUB_BRANCH`, and optionally `AUDIT_STORE_GITHUB_ROOT`. The token should be a fine-grained token with **Contents: write** only on that dedicated repository. After local atomic writes, the app uploads the redacted run files through the GitHub Contents API and writes `PUBLISHED.json` as the completion marker. `durable_store_status.json` and the manifest show `PUBLISHED`, `NOT_CONFIGURED`, or `FAILED`; a remote-store failure never deletes the local artifacts or fabricates a successful research result.

The Streamlit crew runner is checkpointed: it executes one agent task at a time, writes `checkpoints/<stage>_<agent>.json` and updates `run_manifest.json` after every successful stage. The **Start new checkpointed run** and **Resume latest interrupted run** controls skip verified completed stages and rerun only the failed/current stage. Resume is blocked when the input fingerprint changes, a checkpoint is corrupt, or the run is not marked resumable. A successful full run sets `resume_allowed=false`; a failed run preserves the last successful stage and remains resumable. Each checkpoint is uploaded to the configured audit repository when available.

يحتوي الموقع على تبويب **Operator Console** اختياري مرتبط بنفس `artifacts/monitoring` التي يقرأها `operator-tui`. يستطيع التبويب بناء snapshot مراقبة حتمي أو قراءة حالة GitHub Actions فقط؛ لا يشغل CrewAI ولا ينفذ Paper Execution ولا يغير `CIO_GATE`. وللتشغيل المحلي:

```bash
cd operator-tui
npm run check
npm start
```

مهارة OpenRouter `create-agent-tui` اختيارية للتشخيص وتجارب tool calling، وليست dependency للموقع أو مسار CI. المسار الأساسي يظل Python/CrewAI مع fallback والبوابات الحتمية.

### Streamlit health monitoring

أضيف مراقب مستقل في `scripts/streamlit_health_monitor.py` يفحص حالة تطبيق Streamlit Cloud عبر `api/v2/app/status`، ويستخدم مصافحة WebSocket وفحص `/_stcore/health` للخوادم التي لا تعرض واجهة Cloud. ويسجل JSONL للحالات، ويرسل Webhook عند تغير الحالة. لا يعتمد على HTTP 101 وحده لأن وسيط Streamlit Cloud قد يعيد ترقية WebSocket شكلية بلا بروتوكول صالح. المراقب لا يتصل بـCrewAI ولا بالتداول ولا يغير أي بوابة.

يوجد workflow باسم `.github/workflows/streamlit-health.yml` يعمل كل عشر دقائق. لتفعيله في GitHub أضف:

- Repository Variable باسم `STREAMLIT_HEALTHCHECK_URL` يساوي رابط Streamlit المنشور.
- Repository Secret باسم `STREAMLIT_ALERT_WEBHOOK_URL` يساوي Webhook موثوقًا لقناة التنبيه.

إذا لم يتم ضبط الرابط، يتوقف workflow بأمان ويعلن أن المراقبة غير مفعلة. لا تضع الرابط السري أو Webhook داخل الملفات. للتشغيل المحلي المستمر:

```bash
python scripts/streamlit_health_monitor.py \
  --url http://127.0.0.1:8501 \
  --interval-seconds 30 \
  --webhook-url "$STREAMLIT_ALERT_WEBHOOK_URL"
```

حالة الفحص الصحية لا تعني نجاحًا تحليليًا؛ `BLOCKED` بسبب نقص البيانات يبقى حالة صحيحة، بينما التنبيه هنا مخصص لتعطل خادم أو واجهة Streamlit.

`llm_router.py` supports ordered provider failover with isolated sessions. A provider-specific assistant/tool history is never replayed to another provider. OpenRouter is the default native-tool path; Gemini native tools are deliberately disabled until thought-signature handling is validated. The workflow runs `scripts/llm_smoke_test.py` before CrewAI and records a failed smoke test as `RESOURCE_REQUEST` instead of starting agents. The router enforces `LLM_MAX_TOOL_ROUNDS`, rejects empty provider responses, records the resolved model, and classifies provider HTTP errors without fabricating data.

## تشغيل الوكلاء على GitHub فقط

التشغيل البحثي الكامل يتم عبر **GitHub Actions** على خادم `ubuntu-latest`، وليس على جهاز المستخدم. افتح تبويب **Actions**، اختر **Gold X Quant Lab**، ثم اضغط **Run workflow**. بعد انتهاء التشغيل حمّل ملف `gold-x-quant-lab-report-*` من قسم **Artifacts** لرؤية تقرير CIO.

أضف مفاتيح مزود النموذج في **Settings → Secrets and variables → Actions**؛ مفاتيح `FRED_API_KEY` و`TWELVE_DATA_API_KEY` تُستخدم فقط بواسطة workflow تحديث الأرشيف. أضف `AUDIT_STORE_GITHUB_TOKEN` كـ fine-grained token بصلاحية **Contents: Read and write** على مستودع `NAJIB-26/gold-x-quant-lab-audit` لاستخدامه من updater. أضف `AUDIT_STORE_GITHUB_READ_TOKEN` بصلاحية **Contents: Read** لتشغيل Quant؛ إن لم تضفه سيستخدم workflow رمز الكتابة كاحتياطي. يمكن تحديد `AUDIT_STORE_GITHUB_REPO` و`AUDIT_STORE_GITHUB_BRANCH` اختياريًا؛ القيمة الافتراضية للمستودع والفرع هي `NAJIB-26/gold-x-quant-lab-audit` و`main`.

يمكن فصل أرشيف السوق عن مستودع سجلات التشغيل باستخدام أسرار `ARCHIVE_STORE_GITHUB_TOKEN`, `ARCHIVE_STORE_GITHUB_READ_TOKEN`, `ARCHIVE_STORE_GITHUB_REPO`, و`ARCHIVE_STORE_GITHUB_BRANCH`؛ يلزم رمز الكتابة للـupdater ورمز قراءة لـQuant. إذا لم تُضبط مفاتيح `ARCHIVE_STORE_*`، يستخدم التطبيق مفاتيح `AUDIT_STORE_*` الحالية كخيار توافق.

شغّل **Verified Market Data Archive → Run workflow → mode=bootstrap** مرة واحدة لتهيئة البيانات من 2008، ثم يحدّث الجدول `verified-market-data/` بعد إغلاق الجلسات في أيام العمل. تحديث الأرشيف منفصل عن تشغيل الوكلاء ولا يستدعي LLM. يبدأ Data Engineer بقراءة CSV وmanifest من الأرشيف، ثم يعيد استخدام أي ملف يدوي صالح، ولا يستدعي FRED/Twelve Data الحي إلا للسلاسل غير المغطاة عند توفر المفتاح. إذا تعذر الحصول على بيانات مطلوبة من المصادر المتاحة، يحجب DATA_GATE ويوقف الوكلاء اللاحقين حتى يرفع المشغل البيانات.

تظل إعدادات LLM مستقلة: المفتاح المطلوب هو `OPENROUTER_API_KEY` (أو مزود آخر مهيأ). الإعداد الافتراضي هو `LLM_PROVIDER_ORDER=openrouter` و`MODEL_OPENROUTER=auto`: يكتشف الـRouter النماذج المجانية الحالية من OpenRouter ويدوّر عددًا محدودًا منها عند `429` أو فشل قابل لإعادة المحاولة. قبل CrewAI ينفذ workflow اختبارًا متعدد الجولات للأداة، وإذا فشل يسجل `RESOURCE_REQUEST` ولا يبدأ الوكلاء.

### Streamlit Cloud secrets

يقرأ التطبيق القيم من `st.secrets` قبل فحص الجاهزية. يوصى بإضافة `ARCHIVE_STORE_GITHUB_READ_TOKEN` بصلاحية Contents: Read و`ARCHIVE_STORE_GITHUB_REPO` للأرشيف. إذا أردت أيضًا حفظ سجلات Streamlit الدائمة، استخدم `AUDIT_STORE_GITHUB_TOKEN` بصلاحية Contents: Read and write و`AUDIT_STORE_GITHUB_REPO` لمستودع السجلات. يمكن أن يشيرا إلى مستودعين مختلفين؛ وتظل مفاتيح `AUDIT_STORE_GITHUB_READ_TOKEN` و`AUDIT_STORE_GITHUB_REPO` صالحة كخيار توافق للأرشيف. لا يحتاج تشغيل الوكلاء إلى `FRED_API_KEY` أو `TWELVE_DATA_API_KEY` بعد تهيئة الأرشيف. يلزم أيضًا مفتاح مزود LLM مع قيمة `MODEL_*` المقابلة. استخدم `GROQ_API_KEY` لمفتاح Groq، وليس `GROK_API_KEY`.

إذا تعذر الأرشيف أو نقصت سلسلة مطلوبة، يمكن إضافة `FRED_API_KEY` و/أو `TWELVE_DATA_API_KEY` إلى Streamlit Secrets؛ لن يُستخدم المفتاح إلا بعد فشل الأرشيف وعدم وجود ملف يدوي يغطي السلسلة. أو افتح **إدخال / رفع بيانات يدويًا** في التطبيق، وارفع CSV أو الصق محتواه حسب رموز البيانات والأعمدة المطلوبة الظاهرة في النافذة. يفحص التطبيق التواريخ والأعمدة والقيم ويثبت SHA-256 للملف. تصنف هذه المدخلات `USER_PROVIDED` وتُعامل كأساس المستخدم للتحليل، لكنها لا تُعرض على أنها متحققة من المصدر استقلاليًا. عند حجب DATA_GATE، يدخل المشغل البيانات المطلوبة ويبدأ تشغيلًا جديدًا؛ لا تتابع الوكلاء بمدخلات قديمة. تفاصيل المخطط موجودة في [`docs/manual-market-data-intake.md`](docs/manual-market-data-intake.md).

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

The CIO can approve only after the audit, trading, risk, and stress gates pass.

## Research archive and scenario records

Each run now writes a compact, atomically saved summary under
`artifacts/runs/<run_id>/result.json`. The archive can be searched through
`storage.py` and is supplied to the economist as historical research context.
Archive context is advisory only: it cannot change a gate result and it is not
treated as validated performance or a trading signal.

`scenarios.py` provides validation for range-based research scenarios. A
scenario must include a horizon, low/high bounds, rationale, and evidence. The
`validated` flag is deliberately rejected by this layer; validated forecasts
must come from a deterministic evaluator and an auditable backtest, not an
LLM narrative.

### Deterministic scenario evaluator

Run the evaluator directly with real XAU/USD history and a JSON scenario file:

```bash
python scripts/evaluate_scenarios.py \
  --prices artifacts/input_data/XAU_USD.csv \
  --scenarios scenarios.json \
  --output-json artifacts/scenario_evaluation.json \
  --output-csv artifacts/scenario_evaluation.csv
```

The evaluator maps `daily`, `monthly`, `3m`, `6m`, and `12m` to 1, 21, 63,
126, and 252 observations. It reports historical observation count, the
percentage of historical forward returns inside the proposed range, p05/p50/p95
forward returns, implied returns, and—when `as_of` is old enough—the realized
outcome. Set `SCENARIO_FILE` in a full run to save the same JSON/CSV under that
run's artifacts. These are calibration reports, not trading signals or an
approval of the scenario.

The report also performs conditional calibration. It classifies the anchor date
using 20-session momentum (`bullish`, `neutral`, `bearish`) and annualized
20-session realized volatility (`low`, `normal`, `high`, with one-third and
two-thirds historical cutoffs). It then reports the same coverage and quantiles
for historical observations in the matching state. `conditional_status` is
`BLOCKED` when that state has fewer than `--min-observations`; the unconditional
result must not be silently substituted for a conditional conclusion.

## Probabilistic scenario measurement (experimental)

The repository now includes an append-only scenario registry and a deterministic
outcome resolver. The measurement contract is documented in
`docs/scenario_measurement_spec.md`. The registry preserves the scenario as it
was issued, while outcomes are calculated later from data after the anchor date.
This separation is intentional: future prices may resolve a scenario but must
never alter the information available when it was issued.

Example workflow:

```bash
python scripts/evaluate_scenarios.py \
  --prices artifacts/input_data/XAU_USD.csv \
  --scenarios scenarios.json \
  --output-json artifacts/evaluation.json

python scripts/register_scenarios.py \
  --evaluation-json artifacts/evaluation.json \
  --scenarios-json scenarios.json \
  --run-id run_001 \
  --registry artifacts/scenarios/registry.jsonl

python scripts/resolve_scenarios.py \
  --prices artifacts/input_data/XAU_USD.csv \
  --registry artifacts/scenarios/registry.jsonl \
  --outcomes artifacts/scenarios/outcomes.jsonl
```

Resolved outcomes include endpoint, path, and envelope hit measures, return-
based and price-based interval scores, range width, and midpoint error. Aggregate
binary metrics include 95% Wilson intervals and a sample-reliability state. These
outputs are experimental calibration evidence, not guarantees or live trading
signals. Paper decision policies will remain a separate layer from forecast
measurement.


## Paper decision and execution layer (experimental)

Paper trading is intentionally separate from forecast measurement. The policy in
`decision_policy.py` maps a registered bullish scenario to `BUY`, a bearish
scenario to `SELL`, and a base scenario to `HOLD`, subject to a configurable
minimum expected return. `paper_execution.py` uses the next observed close as
the fill, applies configurable fees and slippage, and exits at a close-only take
profit, stop loss, or horizon end.

Run the deterministic walk-forward paper simulation with:

```bash
python scripts/run_walk_forward.py \
  --prices artifacts/input_data/XAU_USD.csv \
  --registry artifacts/scenarios/registry.jsonl \
  --output-json artifacts/paper/walk_forward.json \
  --fee-rate 0.0005 \
  --slippage-rate 0.0005
```

The simulator never submits live orders. It records the policy and execution
versions, decision date, next-close entry, exit reason, gross return, fees,
slippage, and net return. Current version `paper_close_only_v1` is deliberately
conservative and does not infer intraday order sequencing from daily OHLC data.
Results are experimental paper evidence, not a recommendation or a live trading
approval.


## Experimental Signals

Agents may optionally emit a structured `metrics.experimental_signal` object for
research and paper simulation. It must be labelled `signal_type=experimental_decision`,
`paper_only=true`, and `live_execution_allowed=false`. Supported actions are
`BUY`, `SELL`, `HOLD`, `REDUCE`, and `NO_ACTION`. Every signal requires an expected
range, evidence, failure condition, data gaps, and a subjective uncalibrated
confidence value. It is never the deterministic CIO decision and it cannot submit
live orders.

The Streamlit **Experimental Signals** tab displays these signals with a prominent
research-only warning. It is intended for testing how agent proposals perform in
paper execution, not for investment advice or live trading.


## Agent experimental signal paper execution

A validated `metrics.experimental_signal` can be converted to the same execution
contract used by deterministic range policies. The adapter preserves
`decision_source=agent_research_signal`, rejects signals that are not explicitly
`paper_only=true` and `live_execution_allowed=false`, and never provides a live
execution path.

```bash
python scripts/run_signal_paper_execution.py \
  --signals artifacts/<run_id>/agent_trace.json \
  --prices artifacts/input_data/XAU_USD.csv \
  --output-json artifacts/<run_id>/paper/agent_signals.json \
  --fee-rate 0.0005 \
  --slippage-rate 0.0005
```

The output records the original signal, the converted decision, the paper trade,
execution costs, exit reason, and source. Agent signals remain experimental
research proposals; the deterministic gate decision is unchanged.

## Paper execution management and monitoring — phase 3 design

The phase-3 architecture separates validated signals, paper decisions, simulated
orders, positions, settlements, and monitoring metrics. It is specified in
[`docs/paper_execution_phase3_design.md`](docs/paper_execution_phase3_design.md).
The append-only ledger and run contracts are defined in
[`schemas/paper_execution_ledger.schema.json`](schemas/paper_execution_ledger.schema.json)
and [`schemas/paper_execution_run.schema.json`](schemas/paper_execution_run.schema.json).
This is a design contract for the next implementation increments; it does not
enable live execution and cannot change the deterministic CIO gate.

The phase-3 engine can be replayed with an agent trace or a signal list:

```bash
python scripts/run_paper_execution_engine.py \
  --signals artifacts/<run_id>/agent_trace.json \
  --prices artifacts/input_data/XAU_USD.csv \
  --run-id paper_<run_id> \
  --input-snapshot-id xau_snapshot_<date> \
  --output-json artifacts/<run_id>/paper/engine_run.json
```

The command writes the run result, deterministic metrics, and an append-only
`events.jsonl` ledger. It is paper-only and always reports
`live_execution_allowed=false`.

## Risk monitoring and paper capital — phase 4 design

Phase 4 adds a deterministic risk and hypothetical capital layer above the
paper execution engine. Its design is documented in
[`docs/paper_risk_capital_phase4_design.md`](docs/paper_risk_capital_phase4_design.md).
The decision and capital snapshot contracts are defined in
[`schemas/paper_risk_decision.schema.json`](schemas/paper_risk_decision.schema.json)
and [`schemas/paper_capital_snapshot.schema.json`](schemas/paper_capital_snapshot.schema.json).
This layer is paper-only, fails closed on missing risk inputs, and cannot change
the official deterministic CIO gate or submit live orders.

The phase-4 implementation is provided by `paper_risk_models.py`,
`paper_risk_sizing.py`, `paper_risk_engine.py`, and
`paper_capital_ledger.py`. `PaperRiskCapitalEngine` calculates a deterministic
stop-distance size, checks exposure/concurrency/drawdown limits, updates a
hypothetical capital snapshot after settlement, and records risk events through
the hash-chained ledger. It is intentionally a standalone gate before future
integration with `PaperExecutionEngine`.

## Monitoring and daily reporting — phase 5 design

Phase 5 defines operational monitoring for data freshness, pipeline health,
paper execution, hypothetical risk, alerts, and reproducible daily reports.
“Live” means observing incoming research data and artifacts; it does not mean
live trading. The design is documented in
[`docs/monitoring_reporting_phase5_design.md`](docs/monitoring_reporting_phase5_design.md).
Its contracts are defined in
[`schemas/monitoring_snapshot.schema.json`](schemas/monitoring_snapshot.schema.json),
[`schemas/monitoring_alert.schema.json`](schemas/monitoring_alert.schema.json),
and [`schemas/daily_report.schema.json`](schemas/daily_report.schema.json).
Reports fail closed on stale or invalid inputs, preserve revisions, and cannot
change the deterministic CIO gate or submit live orders.

## Paper execution (shadow mode) and drawdown limits
After every run, experimental signals go through `paper_pipeline.py`: paper risk engine (sizing, limits) then the close-only paper execution engine, with a hash-chained ledger in `artifacts/<run>/paper/`. It runs even when the CIO says NO_GO (paper trades risk nothing and are how signals earn evidence) but every result carries `cio_decision` and `approved_by_cio`. Two drawdown limits exist on purpose: 15% is what the research RISK_GATE tolerates for approval; 10% is the paper account's kill-switch, strictly tighter, so the account halts before the research limit would be breached (a test enforces this).
