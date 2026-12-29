"""Streamlit dashboard for the institutional-style gold quant lab."""
from __future__ import annotations

import os
import json
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from audit_store import AuditStoreError, audit_store_status, archive_access_check, market_archive_status, publish_run
from agents import build_agents
from agent_trace import build_agent_trace
from checkpoint_runner import ResumeBlocked, latest_resumable_run, run_checkpointed_crew
from control_config import ControlConfig, advisory_score, apply_model_config, save_control_config
from llm_router import build_llm, configured_provider_names, provider_requirement_names, tools_preflight
from runtime_config import llm_configuration_snapshot, load_runtime_secrets, secret_typo_hints
from tasks import build_tasks
from tools.manual_data import DATASET_SPECS, save_manual_csv, user_manifest

APP_REVISION = "archive-hydration-and-economist-v2"


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_ROOT = Path(os.getenv("GOLD_X_QUANT_ARTIFACTS_ROOT", PROJECT_ROOT / "artifacts"))
# Keep the tool and dashboard on the same artifact root on every Streamlit rerun.
# setdefault can retain a stale per-run path when AppTest or a hosted session changes roots.
os.environ["ARTIFACT_INPUT_DIR"] = str(ARTIFACTS_ROOT / "input_data")


@st.dialog("إدخال بيانات السوق المطلوبة")
def _manual_data_dialog() -> None:
    st.write(
        "لم تتوفر بعض البيانات من الأرشيف أو المصدر الحي. أدخل السلاسل المطلوبة أدناه "
        "بملف CSV أو بلصق محتوى CSV. ستُفحص البنية والتواريخ والقيم؛ يظل المصدر موسومًا "
        "بأنه مقدّم من المستخدم وغير متحقق منه استقلاليًا."
    )
    requested_ids = st.session_state.get("manual_requested_ids") or list(DATASET_SPECS)
    requested_ids = [item for item in requested_ids if item in DATASET_SPECS]
    saved = []
    errors = []
    with st.form("manual_market_data_form", clear_on_submit=False):
        payloads = {}
        for dataset_id in requested_ids:
            spec = DATASET_SPECS[dataset_id]
            with st.expander(spec["title"], expanded=True):
                st.caption("الأعمدة المطلوبة: " + ", ".join(spec["required"]))
                upload = st.file_uploader(
                    f"ارفع ملف CSV لـ {dataset_id}", type=["csv"], key=f"manual_file_{dataset_id}"
                )
                pasted = st.text_area(
                    f"أو الصق CSV لـ {dataset_id}", height=100,
                    placeholder=",".join(spec["required"]), key=f"manual_paste_{dataset_id}"
                )
                payloads[dataset_id] = upload.getvalue() if upload else pasted.strip() or None
        submitted = st.form_submit_button("فحص البيانات وحفظها لهذا التشغيل", type="primary")
    if submitted:
        for dataset_id, content in payloads.items():
            if content is None:
                continue
            try:
                saved.append(save_manual_csv(dataset_id, content, ARTIFACTS_ROOT))
            except ValueError as exc:
                errors.append(f"{dataset_id}: {exc}")
        st.session_state["manual_input_errors"] = errors
        if saved and not errors:
            st.session_state["show_manual_data"] = False
            st.session_state["manual_inputs_saved"] = [item["dataset_id"] for item in saved]
            st.session_state.pop("manual_requested_ids", None)
            st.rerun()
        if not saved and not errors:
            st.warning("لم يتم اختيار أي ملف أو لصق بيانات.")
        for error in errors:
            st.error(error)


def _redact_text(value: str) -> str:
    """Remove common credential forms before writing runtime output to disk."""
    text = str(value)
    text = re.sub(r"sk-or-v1-[A-Za-z0-9]+", "[REDACTED_OPENROUTER_KEY]", text)
    text = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED_GROQ_KEY]", text)
    text = re.sub(r"sk-proj-[A-Za-z0-9_-]+", "[REDACTED_OPENAI_KEY]", text)
    text = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", text, flags=re.IGNORECASE)
    return text


def _write_json_atomically(path: Path, payload: dict) -> None:
    """Write a complete JSON artifact or leave the previous artifact untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# Only these two stages are asked for a signal (tasks.py SIGNAL_CONTRACT); "no_signal" elsewhere is normal.
SIGNAL_EMITTING_AGENTS = {"Quant Researcher", "Professional Trader"}


def _failed_agent_records(trace: dict | None) -> list[dict]:
    """Return explicit agent failures instead of collapsing them into one warning."""
    failures: list[dict] = []
    for item in (trace or {}).get("agents", []):
        blockers = [str(reason) for reason in (item.get("blocking_reasons") or [])]
        if item.get("decision") in {"HYPOTHESIS_REGISTER", "DATA_GATE_COMPUTED", "NOT_RUN"} and not blockers:
            continue
        if item.get("summary") == "No output was returned." and item.get("decision") == "UNSTRUCTURED_OUTPUT":
            continue
        if item.get("decision") == "UNSTRUCTURED_OUTPUT" or blockers:
            failures.append({
                "agent": item.get("agent", "Unknown agent"),
                "stage": item.get("stage"),
                "decision": item.get("decision", "UNKNOWN"),
                "reasons": blockers or ["Agent output did not pass the structured-output contract."],
                "summary": item.get("summary", "No structured summary supplied."),
            })
    return failures


def _split_failures(failures: list[dict]) -> tuple[list[dict], list[dict]]:
    """Separate real output-format failures from valid gate outcomes (FAIL/BLOCKED/NO_GO)."""
    contract = [item for item in failures if item["decision"] == "UNSTRUCTURED_OUTPUT"]
    outcomes = [item for item in failures if item["decision"] != "UNSTRUCTURED_OUTPUT"]
    return contract, outcomes


def _render_agent_failures(trace: dict | None) -> None:
    failures = _failed_agent_records(trace)
    if not failures:
        return
    contract, outcomes = _split_failures(failures)

    def names_of(items: list[dict]) -> str:
        return ", ".join(f"{item['agent']} (stage {item['stage']})" for item in items)

    if contract:
        st.error(
            "Agent output contract failed — blocked agents: "
            + names_of(contract)
            + ". No valid CIO decision was derived from these outputs."
        )
    if outcomes:
        st.warning(
            "Research gates did not pass — " + names_of(outcomes)
            + ". These are valid, well-formed gate results (a NO-GO research outcome), "
            "not output-format errors."
        )
    with st.expander("Failed agent details", expanded=True):
        for item in failures:
            st.markdown(f"**{item['agent']} — stage {item['stage']}**")
            st.write({
                "decision": item["decision"],
                "reasons": item["reasons"],
                "summary": item["summary"],
            })


MARKET_INDICATORS = {
    "DFII10": "العائد الحقيقي لسندات الخزانة المحمية من التضخم لأجل 10 سنوات",
    "DGS10": "عائد سندات الخزانة الأمريكية لأجل 10 سنوات",
    "DGS2": "عائد سندات الخزانة الأمريكية لأجل سنتين",
    "T10YIE": "معدل التعادل للتضخم في السوق لأجل 10 سنوات",
}


def _latest_observation(path: Path, date_column: str, value_column: str) -> dict | None:
    """Read a latest valid observation from cached source data; never make a network call."""
    try:
        frame = pd.read_csv(path)
        if date_column not in frame.columns or value_column not in frame.columns:
            return None
        frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
        frame = frame.dropna(subset=[date_column, value_column]).sort_values(date_column)
        if frame.empty:
            return None
        last = frame.iloc[-1]
        manifest_path = path.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        source_class = manifest.get("source_class", "VERIFIED_ARCHIVE")
        source_label = {
            "VERIFIED_ARCHIVE": "أرشيف موثق",
            "LIVE_API": "مصدر حي",
            "USER_PROVIDED": "مدخل المستخدم",
        }.get(source_class, "مصدر غير محدد")
        return {
            "date": last[date_column].date().isoformat(),
            "value": float(last[value_column]),
            "history": frame[[date_column, value_column]].set_index(date_column),
            "source_class": source_class,
            "source_label": source_label,
        }
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


def _render_market_dashboard() -> None:
    """Render a mobile-responsive market panel, scoped to avoid styling other pages."""
    with st.container(key="market_dashboard"):
        st.markdown(
            """<style>
            @media (max-width: 700px) {
              .st-key-market_dashboard div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important; gap: .5rem !important;
              }
              .st-key-market_dashboard div[data-testid="column"] {
                flex: 1 1 calc(50% - .5rem) !important;
                min-width: calc(50% - .5rem) !important;
              }
              .st-key-market_dashboard div[data-testid="stMetric"] {
                min-height: 6rem; padding: .8rem; border: 1px solid rgba(128,128,128,.22);
                border-radius: 14px; background: rgba(128,128,128,.06);
              }
              .st-key-market_dashboard div[data-testid="stMetricLabel"] { white-space: normal; }
              .st-key-market_dashboard div[data-testid="stMetricValue"] {
                font-size: clamp(1.25rem, 5vw, 1.7rem);
              }
              .st-key-market_dashboard div[data-testid="stPlotlyChart"] { overflow: hidden; }
              .st-key-market_dashboard details summary { line-height: 1.5; }
            }
            </style>""",
            unsafe_allow_html=True,
        )
        _render_market_dashboard_content()


@st.cache_data(ttl=300, show_spinner=False)
def _read_verified_market_series_cached(
    series_id: str, repository: str, branch: str, root: str
) -> tuple[bytes, dict[str, object]]:
    """Cache archive bytes, not filesystem side effects; routing config is part of the cache key."""
    from audit_store import read_verified_market_series

    return read_verified_market_series(series_id)


def _hydrate_market_archive_cache() -> dict[str, object]:
    """Materialize cached verified archive bytes locally on every app rerun."""
    archive_config = market_archive_status()
    if not archive_config["configured"]:
        return {"status": "NOT_CONFIGURED", "loaded": []}

    input_dir = Path(os.getenv("ARTIFACT_INPUT_DIR", str(ARTIFACTS_ROOT / "input_data")))
    input_dir.mkdir(parents=True, exist_ok=True)
    datasets = (
        ("DFII10", "DFII10.csv"),
        ("DGS10", "DGS10.csv"),
        ("DGS2", "DGS2.csv"),
        ("T10YIE", "T10YIE.csv"),
        ("XAU_USD", "XAU_USD.csv"),
    )
    loaded: list[str] = []
    errors: list[str] = []
    for series_id, filename in datasets:
        try:
            content, manifest = _read_verified_market_series_cached(
                series_id,
                str(archive_config.get("repository") or ""),
                str(archive_config.get("branch") or ""),
                str(archive_config.get("root") or ""),
            )
            local_path = input_dir / filename
            manifest_path = local_path.with_suffix(".manifest.json")
            local_hash = hashlib.sha256(local_path.read_bytes()).hexdigest() if local_path.is_file() else None
            if local_hash != manifest.get("sha256"):
                local_path.write_bytes(content)
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            loaded.append(series_id)
        except AuditStoreError as exc:
            errors.append(f"{series_id}:{exc}")
        except Exception as exc:
            errors.append(f"{series_id}:{exc.__class__.__name__}")
    return {"status": "FAILED" if errors else "READY", "loaded": loaded, "errors": errors}


def _render_market_dashboard_content() -> None:
    """Show local market data, hydrating it from the private archive at most hourly."""
    archive_cache = _hydrate_market_archive_cache()
    input_dir = Path(os.getenv("ARTIFACT_INPUT_DIR", str(ARTIFACTS_ROOT / "input_data")))
    st.subheader("أسعار الذهب والمؤشرات الاقتصادية")
    st.caption(
        "أحدث المشاهدات المؤرشفة من Twelve Data وFRED؛ لا تُجرى طلبات إلى مزودي بيانات السوق عند فتح الصفحة. "
        "البيانات البحثية قد تكون متأخرة وليست سعرًا تنفيذيًا أو إشارة تداول."
    )
    if archive_cache.get("status") == "FAILED":
        errors = archive_cache.get("errors", [])
        diagnostic = "؛ ".join(str(item) for item in errors[:5]) if isinstance(errors, list) else ""
        st.info(
            "تعذر تحديث نسخة العرض المحلية من الأرشيف الخاص؛ سيُعرض الملف المحلي إن توفر، ولن تُستخدم قيم بديلة."
            + (f"\n\nتشخيص آمن: {diagnostic}" if diagnostic else "")
        )
    gold = _latest_observation(input_dir / "XAU_USD.csv", "datetime", "close")
    if gold:
        with st.container(border=True):
            st.metric("سعر الذهب XAU/USD", f"${gold['value']:,.2f}", help=f"آخر مشاهدة: {gold['date']} · {gold['source_label']}")
            st.caption(f"USD لكل أونصة تروي · آخر مشاهدة: {gold['date']} · {gold['source_label']}")
        with st.expander("سجل سعر الذهب — آخر 90 مشاهدة", expanded=False):
            st.line_chart(gold["history"].tail(90), y="close", x_label="التاريخ", y_label="USD/oz")
    else:
        with st.container(border=True):
            st.metric("سعر الذهب XAU/USD", "غير متاح")

    macro_rows = []
    macro_observations = {}
    metric_columns = st.columns(4, gap="small")
    for column, (series_id, label) in zip(metric_columns, MARKET_INDICATORS.items()):
        item = _latest_observation(input_dir / f"{series_id}.csv", "date", "value")
        macro_observations[series_id] = item
        with column:
            with st.container(border=True):
                st.metric(series_id, f"{item['value']:.3f}%" if item else "غير متاح", help=label)
                st.caption(label)
                st.caption(f"آخر مشاهدة: {item['date']} · {item['source_label']}" if item else "بانتظار البيانات")
        macro_rows.append({
            "المؤشر": label,
            "FRED ID": series_id,
            "آخر قيمة": f"{item['value']:.3f}%" if item else "غير متاح",
            "تاريخ المشاهدة": item["date"] if item else "—",
        })
    with st.expander("تفاصيل المؤشرات ومواعيد المشاهدة", expanded=False):
        st.dataframe(macro_rows, hide_index=True, width="stretch")
    missing = (["XAU/USD"] if gold is None else []) + [
        series_id for series_id, item in macro_observations.items() if item is None
    ]
    if missing:
        st.info(
            "لا تتوفر محليًا الآن ملفات السلاسل التالية: " + ", ".join(missing)
            + ". ستظهر بعد نجاح قراءة الأرشيف أو جلب البيانات وحفظها."
        )

    st.markdown("#### الرسوم التاريخية التفاعلية لمؤشرات FRED")
    st.caption("المخططات قابلة للتكبير والتحريك. استخدم شريط النطاق أسفل المخطط للتنقل بين الفترات.")
    for series_id, label in MARKET_INDICATORS.items():
        with st.expander(f"{series_id} · {label}", expanded=False):
            item = macro_observations[series_id]
            if item is None:
                st.info(f"لا تتوفر سلسلة تاريخية صالحة لـ FRED {series_id} حتى الآن.")
                continue
            history = item["history"].reset_index()
            value_column = history.columns[1]
            figure = go.Figure(go.Scatter(
                x=history.iloc[:, 0],
                y=history[value_column],
                mode="lines",
                name=series_id,
                line={"color": "#d4a017", "width": 2},
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}%<extra>" + series_id + "</extra>",
            ))
            figure.update_layout(
                title=label,
                autosize=True,
                font={"size": 12},
                xaxis={
                    "title": "تاريخ المشاهدة",
                    "type": "date",
                    "rangeslider": {"visible": True, "thickness": 0.08},
                    "rangeselector": {"buttons": [
                        {"count": 1, "label": "سنة", "step": "year", "stepmode": "backward"},
                        {"count": 5, "label": "5 سنوات", "step": "year", "stepmode": "backward"},
                        {"step": "all", "label": "الكل"},
                    ]},
                },
                yaxis={"title": "النسبة المئوية (%)", "ticksuffix": "%", "fixedrange": False},
                hovermode="x unified",
                margin={"l": 35, "r": 10, "t": 55, "b": 25},
            )
            st.plotly_chart(
                figure,
                width="stretch",
                key=f"fred_chart_{series_id}",
                config={"responsive": True, "displaylogo": False},
            )
            st.caption(f"المصدر: {item['source_label']} · {series_id} · آخر مشاهدة: {item['date']} · {len(history):,} مشاهدة تاريخية")


def _render_paper_result() -> None:
    """Show the newest shadow paper run (risk decisions and simulated outcome)."""
    candidates = sorted(ARTIFACTS_ROOT.glob("streamlit_*/paper/paper_result.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return
    try:
        result = json.loads(candidates[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    st.divider()
    st.subheader("Paper Execution (Shadow)")
    st.error(result.get("notice", "مخرجات المختبر تجريبية للاختبار فقط"))
    st.caption(
        f"التشغيل {result.get('run_id')} · القرار: {result.get('cio_decision')} · "
        f"معتمد من CIO: {result.get('approved_by_cio')} · الحالة: {result.get('status')}"
    )
    if result.get("capital"):
        st.write(result["capital"])
    if result.get("risk_decisions"):
        st.dataframe(
            [{"signal": r["signal_id"], "risk_status": r["status"], "blockers": "; ".join(r["blocking_reasons"])}
             for r in result["risk_decisions"]],
            use_container_width=True, hide_index=True,
        )
    if result.get("metrics"):
        st.write(result["metrics"])


def _persist_streamlit_run(
    run_id: str,
    *,
    trace: dict,
    task_outputs: list[dict],
    final_report: str,
    status: str,
    controls: dict | None,
    error: str | None = None,
) -> Path:
    """Persist all non-secret Streamlit run outputs under one auditable run id."""
    run_root = ARTIFACTS_ROOT / run_id
    trace_path = run_root / "agent_trace.json"
    tasks_path = run_root / "task_outputs.json"
    report_path = run_root / "final_cio_report.txt"
    diagnostics_path = run_root / "llm_diagnostics.json"
    manifest_path = run_root / "run_manifest.json"
    durable_status = audit_store_status()
    durable_status["status"] = "PENDING" if durable_status["configured"] else "NOT_CONFIGURED"

    _write_json_atomically(trace_path, trace)
    _write_json_atomically(tasks_path, {"run_id": run_id, "tasks": task_outputs})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_redact_text(final_report), encoding="utf-8")
    diagnostics = llm_configuration_snapshot()
    diagnostics["audit_store"] = durable_status
    _write_json_atomically(diagnostics_path, diagnostics)
    manifest: dict = {}
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest.update(loaded)
        except (OSError, json.JSONDecodeError):
            manifest = {}
    manifest.update({
        "schema_version": manifest.get("schema_version", "streamlit_run_manifest_v1"),
        "run_id": run_id,
        "status": status,
        "paper_only": True,
        "live_execution_allowed": False,
        "control_config": controls or {},
        "failed_agents": _failed_agent_records(trace),
        "agent_trace_path": str(trace_path),
        "task_outputs_path": str(tasks_path),
        "final_report_path": str(report_path),
        "llm_diagnostics_path": str(diagnostics_path),
        "durable_store": durable_status,
        "error": _redact_text(error) if error else None,
    })
    _write_json_atomically(manifest_path, manifest)
    if error:
        _write_json_atomically(
            run_root / "error.json",
            {"run_id": run_id, "status": status, "error": _redact_text(error)},
        )
    if durable_status["configured"]:
        try:
            durable_status = publish_run(run_root, run_id)
        except (AuditStoreError, OSError, requests.RequestException) as persist_error:
            durable_status = {
                **audit_store_status(),
                "status": "FAILED",
                "error": _redact_text(persist_error),
            }
        _write_json_atomically(run_root / "durable_store_status.json", durable_status)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["durable_store"] = durable_status
        _write_json_atomically(manifest_path, manifest)
    return run_root


def load_streamlit_secrets() -> set[str]:
    """Copy Streamlit secrets into the environment and return the secret names."""
    names: set[str] = set()
    try:
        secrets = st.secrets
        for name, value in secrets.items():
            names.add(str(name))
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(name, str(value))
    except StreamlitSecretNotFoundError:
        return names
    return names


def latest_monitoring_report() -> dict | None:
    reports = sorted((ARTIFACTS_ROOT / "monitoring").glob("**/daily_report.json"), reverse=True)
    if not reports:
        return None
    try:
        return json.loads(reports[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_safe_monitoring_snapshot() -> tuple[int, str, str]:
    """Run only the deterministic monitoring builder; never runs CrewAI or trading."""
    run_id = "operator_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_root = ARTIFACTS_ROOT / "monitoring/operator_runs" / run_id
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/run_monitoring_snapshot.py"),
        "--artifacts-root",
        str(ARTIFACTS_ROOT),
        "--run-id",
        run_id,
        "--output",
        str(output_root),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)


def read_github_actions() -> str:
    """Read-only GitHub Actions status when gh is available on the host."""
    if not shutil.which("gh"):
        return "gh is not installed on this host."
    try:
        completed = subprocess.run(
            ["gh", "run", "list", "--limit", "10", "--json", "databaseId,name,status,conclusion,createdAt"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return (completed.stdout or completed.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


st.set_page_config(
    page_title="Gold X Quant Lab",
    page_icon="📊",
    layout="wide",
)
load_dotenv()
secret_names = load_streamlit_secrets()
os.environ.setdefault("AUDIT_STORE_GITHUB_REPO", "NAJIB-26/gold-x-quant-lab-audit")
os.environ.setdefault("MARKET_DATA_ARCHIVE_MODE", "verified_archive")
load_runtime_secrets()
# The archive repository, branch, and root are routing configuration, not secrets.
# Keep the dashboard reader aligned with the verified archive updater workflow.
os.environ["ARCHIVE_STORE_GITHUB_REPO"] = "NAJIB-26/gold-x-quant-lab-audit"
os.environ["ARCHIVE_STORE_GITHUB_BRANCH"] = "main"
os.environ["ARCHIVE_STORE_MARKET_DATA_ROOT"] = "verified-market-data"

st.title("Gold X Quant Lab")
st.caption("Institutional-style, research-only XAU/USD quant workflow")
st.caption(f"Application revision: `{APP_REVISION}`")
st.warning(
    "EXPERIMENTAL RESEARCH ONLY — PAPER SIMULATION — NO LIVE EXECUTION. "
    "BUY/SELL/HOLD outputs are not investment advice or live orders."
)
_render_market_dashboard()

if "agent_trace" not in st.session_state:
    trace_paths = sorted(ARTIFACTS_ROOT.glob("*/agent_trace.json"), reverse=True)
    if trace_paths:
        try:
            st.session_state["agent_trace"] = json.loads(trace_paths[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

ARCHIVE_REASON_MESSAGES = {
    "NOT_CONFIGURED": (
        "أسرار الأرشيف غير مضبوطة في Streamlit. أضف ARCHIVE_STORE_GITHUB_READ_TOKEN "
        "(صلاحية Contents: Read) وARCHIVE_STORE_GITHUB_REPO في App settings ← Secrets. "
        "يمكن استخدام AUDIT_STORE_GITHUB_READ_TOKEN وAUDIT_STORE_GITHUB_REPO كإعدادات مشتركة قديمة."
    ),
    "BAD_TOKEN": "رمز GitHub مرفوض (HTTP 401): منتهي الصلاحية أو منسوخ خطأ. أنشئ رمزاً جديداً وحدّث السر.",
    "FORBIDDEN": "GitHub رفض الطلب (HTTP 403): صلاحية الرمز غير كافية، أو تجاوز حد الطلبات مؤقتاً.",
    "NO_REPO_ACCESS": (
        "الرمز لا يرى مستودع الأرشيف الخاص: تأكد أن صلاحياته تشمل المستودع المحدد في "
        "ARCHIVE_STORE_GITHUB_REPO (أو AUDIT_STORE_GITHUB_REPO) بصيغة owner/repository."
    ),
    "ARCHIVE_EMPTY": (
        "المستودع متاح لكن ملف الذهب غير موجود: تحقق من ARCHIVE_STORE_GITHUB_BRANCH "
        "ومن أن تشغيل Verified Market Data Archive (bootstrap) اكتمل."
    ),
    "NETWORK": "تعذر الاتصال بـ GitHub من Streamlit؛ أعد المحاولة بعد قليل.",
    "ERROR": "ردّ GitHub غير متوقع؛ راجع سجلات التطبيق.",
}


@st.cache_data(ttl=300, show_spinner=False)
def _archive_access() -> dict:
    return archive_access_check()


archive_status = market_archive_status()
archive_access = _archive_access()
manual_ids = [
    dataset_id for dataset_id in DATASET_SPECS
    if user_manifest(dataset_id, ARTIFACTS_ROOT) is not None
]
live_data_keys = bool(os.getenv("FRED_API_KEY")) or bool(os.getenv("TWELVE_DATA_API_KEY"))
data_source_available = bool(archive_access["ok"] or live_data_keys or manual_ids)
missing_data = [] if data_source_available else ["verified archive, live data API, or manual datasets"]
providers = configured_provider_names()
llm_config = llm_configuration_snapshot()
if "control_config" not in st.session_state:
    default_provider = providers[0] if providers else "openrouter"
    default_model_env = {
        "openrouter": "MODEL_OPENROUTER",
        "gemini": "MODEL_GEMINI",
        "groq": "MODEL_GROQ",
        "cerebras": "MODEL_CEREBRAS",
        "fcc": "MODEL_FCC",
        "ollama": "MODEL_OLLAMA",
    }.get(default_provider)
    st.session_state["control_config"] = ControlConfig(
        provider_order=default_provider,
        model=os.getenv(default_model_env, "auto") if default_model_env else "auto",
    )

left, right = st.columns(2)
with left:
    st.subheader("Resource status")
    if missing_data:
        st.error(
            "لا يوجد حاليًا مصدر بيانات جاهز. "
            + ARCHIVE_REASON_MESSAGES.get(archive_access["reason"], ARCHIVE_REASON_MESSAGES["ERROR"])
            + " أضف مفتاح المصدر الحي عند الحاجة أو أدخل ملفات CSV يدويًا."
        )
        st.caption(f"رمز التشخيص: {archive_access['reason']}")
    else:
        if archive_access["ok"]:
            st.success(
                "الأرشيف الخاص متاح؛ ستُفضّل بياناته، ولن يُستدعَ مصدر حي إلا عند وجود نقص. "
                f"آخر مشاهدة ذهب بالأرشيف: {archive_access.get('last_observation_date', 'غير معروف')}."
            )
        else:
            st.info(
                "الأرشيف غير متاح؛ ستُستخدم ملفات المستخدم المتاحة، ثم مفاتيح البيانات الحية "
                "للسلاسل التي لا يغطيها الأرشيف فقط."
            )
    if st.button("إدخال / رفع بيانات يدويًا", key="open_manual_data"):
        st.session_state["show_manual_data"] = True
        st.session_state["manual_requested_ids"] = list(DATASET_SPECS)
with right:
    st.subheader("LLM status")
    if providers:
        st.info(
            "Configured providers (credentials not yet validated): "
            + " → ".join(providers)
        )
    else:
        st.error("No LLM provider with a key and model is configured")
        required_names = provider_requirement_names()
        missing_names = [name for name in required_names if not os.getenv(name)]
        if required_names:
            st.caption(
                "LLM_PROVIDER_ORDER=" + (os.getenv("LLM_PROVIDER_ORDER") or "groq,gemini,openrouter")
                + " reads: " + ", ".join(required_names)
                + (". Missing or empty: " + ", ".join(missing_names) if missing_names else ".")
            )
    typo_hints = secret_typo_hints(secret_names)
    if typo_hints:
        st.error(
            "Secret name typo detected in App settings → Secrets: "
            + "; ".join(f"`{item['found']}` should be `{item['expected']}`" for item in typo_hints)
            + ". The app ignores unknown secret names, so the provider stays disabled."
        )
    with st.expander("LLM configuration diagnostics"):
        st.json(llm_config)
    if st.button("Test LLM connection", disabled=not providers):
        with st.spinner("Testing the configured LLM provider…"):
            try:
                diagnostic_llm = build_llm()
                response = diagnostic_llm.call("Reply with exactly: LLM_OK")
                st.success(
                    f"LLM connectivity passed: provider={diagnostic_llm.last_provider}, "
                    f"model={diagnostic_llm.last_model}, response_length={len(str(response))}"
                )
            except Exception as exc:
                st.error("LLM connectivity failed; no research crew was started.")
                st.code(str(exc), language="text")

st.divider()
st.subheader("Research gates")
st.write(
    "The CIO can issue GO_FOR_FURTHER_RESEARCH only after audit, trading, risk, "
    "and stress gates pass. Missing real data produces NO-GO."
)

preflight = tools_preflight()
can_run = data_source_available and bool(providers) and preflight["ok"]
if preflight["ok"]:
    st.success("فحص الإعدادات الأولي جاهز: يوجد مزود مؤهل لاستدعاء الأدوات.")
else:
    st.error("تعذر اجتياز فحص إعدادات الأدوات؛ راجع سبب كل مزود والإجراء المقترح أدناه.")
provider_status_labels = {
    "READY": "مؤهل — لم يُختبر حيًا",
    "MISSING_KEY": "مفتاح المزود مفقود",
    "MISSING_MODEL": "معرّف النموذج مفقود",
    "MISSING_KEY_AND_MODEL": "المفتاح والنموذج مفقودان",
    "NON_CHAT_MODEL": "النموذج ليس نموذج محادثة",
    "UNSUPPORTED_TOOL_CALLING": "استدعاء الأدوات غير مدعوم لهذا المزود",
    "UNKNOWN_PROVIDER": "اسم مزود غير معروف",
}
provider_reason_labels = {
    "READY": "الإعداد مؤهل مبدئيًا؛ لم يتم التحقق من صلاحية المفتاح أو توفر النموذج لدى المزود.",
    "MISSING_KEY": "أضف مفتاح المزود إلى إعدادات Secrets. لا تُعرض قيمة المفتاح هنا.",
    "MISSING_MODEL": "أضف معرّف نموذج محادثة متاح لهذا الحساب.",
    "MISSING_KEY_AND_MODEL": "أضف مفتاح المزود ومعرّف نموذج محادثة متاح.",
    "NON_CHAT_MODEL": "اختر نموذج محادثة بدل نموذج صوت أو Guard أو Embedding أو مهمة غير محادثية.",
    "UNSUPPORTED_TOOL_CALLING": "اختر مزودًا آخر؛ موائم LLM الحالي لا يفعّل استدعاء الأدوات لهذا المزود.",
    "UNKNOWN_PROVIDER": "صحح اسم المزود في LLM_PROVIDER_ORDER إلى اسم مدعوم.",
}
preflight_rows = [
    {
        "المزود": item.get("provider", "غير معروف"),
        "النموذج": item.get("model") or "غير محدد",
        "المفتاح": "موجود" if item.get("key_configured") else "مفقود",
        "دعم الأدوات": "نعم" if item.get("supports_tools") else "لا",
        "حالة الفحص": provider_status_labels.get(item.get("status"), item.get("status", "غير معروف")),
        "السبب / الإجراء التالي": provider_reason_labels.get(
            item.get("status"), item.get("reason", "لا يتوفر تشخيص إضافي.")
        ),
    }
    for item in preflight.get("providers", [])
]
if preflight_rows:
    st.markdown("**تفاصيل حالة كل مزود**")
    st.dataframe(preflight_rows, hide_index=True, width="stretch")
st.caption(
    "يفحص Preflight وجود الإعدادات ودعم موائم الأدوات فقط؛ ولا يتحقق من صلاحية المفتاح أو "
    "إتاحة النموذج لهذا الحساب أو توفر الخدمة أو الحصة. استخدم «Test LLM connection» "
    "لاختبار اتصال نصي حي."
)
if missing_data or not providers:
    st.warning(
        "The crew is blocked until the missing resources are added. "
        "No synthetic observations or fabricated results will be used."
    )

resume_candidate = latest_resumable_run(ARTIFACTS_ROOT)
start_col, resume_col = st.columns(2)
with start_col:
    start_run = st.button("Start new checkpointed run", type="primary", disabled=not can_run)
with resume_col:
    resume_run = st.button(
        "Resume latest interrupted run",
        disabled=not can_run or resume_candidate is None,
    )

if start_run or resume_run:
    selected_controls = st.session_state["control_config"]
    resume_id = str(resume_candidate.get("run_id")) if resume_run and resume_candidate else None
    run_id = resume_id or datetime.now(timezone.utc).strftime("streamlit_%Y%m%dT%H%M%S%fZ")
    with st.spinner("Running checkpointed nine-agent workflow…"):
        try:
            apply_model_config(selected_controls)
            agents = build_agents()
            tasks = build_tasks(agents)
            runner_result = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=ARTIFACTS_ROOT,
                controls=selected_controls.to_dict(),
                run_id=run_id,
                resume_run_id=resume_id,
                publish_checkpoint=publish_run,
            )
            run_id = runner_result["run_id"]
            raw_outputs = runner_result["raw_outputs"]
            trace = build_agent_trace(raw_outputs, run_id, control_config=selected_controls.to_dict())
            task_outputs = [
                {
                    "index": item.get("task_index"),
                    "agent": _redact_text(item.get("agent", "")),
                    "raw": _redact_text(item.get("raw_output", item.get("output", ""))),
                    "status": item.get("status"),
                }
                for item in runner_result["checkpoints"]
            ]
            final_report = _redact_text(raw_outputs[-1] if raw_outputs else "")
            gate_or_contract_failures = _failed_agent_records(trace)
            # A failed research gate is a valid NO-GO outcome; only contract failures degrade a run.
            failed_agents, _gate_outcomes = _split_failures(gate_or_contract_failures)
            st.session_state["agent_trace"] = trace
            run_status = (
                "COMPLETED"
                if runner_result["status"] == "COMPLETED" and not failed_agents
                else "DEGRADED" if runner_result["status"] == "COMPLETED"
                else "FAILED"
            )
            run_root = _persist_streamlit_run(
                run_id,
                trace=trace,
                task_outputs=task_outputs,
                final_report=final_report,
                status=run_status,
                controls=selected_controls.to_dict(),
                error=(
                    f"Checkpoint failed at {runner_result.get('failed_agent')}: "
                    f"{runner_result.get('failure_reason', 'No exception detail available')}"
                    if runner_result.get("failed_agent")
                    else None
                ),
            )
            try:
                from paper_pipeline import run_paper_pipeline

                cio_cp = next((c for c in runner_result["checkpoints"] if c.get("agent_key") == "cio"), None)
                run_paper_pipeline(
                    trace, ARTIFACTS_ROOT / "input_data" / "XAU_USD.csv", run_root / "paper", run_id=run_id,
                    cio_status=(cio_cp or {}).get("output", {}).get("status"),
                )
            except Exception as paper_error:  # shadow paper run must never break the research run
                st.caption(f"Paper pipeline skipped: {type(paper_error).__name__}")
            if runner_result.get("failed_agent"):
                st.error(
                    f"Run stopped at {runner_result['failed_agent']} (stage {runner_result.get('failed_stage')}). "
                    + (
                        "المعلومات السابقة محفوظة. أدخل البيانات المطلوبة ثم ابدأ تشغيلًا جديدًا؛ "
                        "لن تُشغّل بقية الوكلاء على بيانات ناقصة."
                        if runner_result.get("awaiting_data_input")
                        else "Earlier completed checkpoints were preserved; resume is available."
                    )
                )
                if runner_result.get("awaiting_data_input"):
                    st.session_state["show_manual_data"] = True
                    requested_ids = []
                    for item in runner_result.get("checkpoints", [])[-1:]:
                        output = item.get("output", {})
                        requests = output.get("resource_requests", []) if isinstance(output, dict) else []
                        request_text = " ".join(
                            str(value) for request in requests if isinstance(request, dict)
                            for value in request.values()
                        ).upper()
                        for dataset_id in DATASET_SPECS:
                            aliases = (dataset_id, "XAU/USD", "XAUUSD") if dataset_id == "XAU_USD" else (dataset_id,)
                            if any(alias in request_text for alias in aliases):
                                requested_ids.append(dataset_id)
                    st.session_state["manual_requested_ids"] = list(dict.fromkeys(requested_ids)) or list(DATASET_SPECS)
                failure_reason = runner_result.get("failure_reason")
                if failure_reason:
                    with st.expander("Failure details (credentials redacted)", expanded=True):
                        st.code(_redact_text(failure_reason), language="text")
                        excerpt = runner_result.get("failure_raw_excerpt")
                        if excerpt:
                            st.caption("Start of the model's reply (for diagnosis):")
                            st.code(_redact_text(excerpt), language="text")
            elif failed_agents:
                st.warning(f"Run archived as DEGRADED: {len(failed_agents)} agent(s) failed the output contract.")
            elif gate_or_contract_failures:
                st.info(f"Run archived: {run_id} — research gates did not pass (valid NO-GO outcome).")
            else:
                st.success(f"Run archived: {run_id}")
            st.caption(f"Artifacts: {run_root}")
            if final_report:
                st.subheader("Latest agent output")
                st.code(final_report, language="text")
        except (ResumeBlocked, OSError, TypeError, ValueError) as exc:
            error_text = str(exc)
            st.error("Checkpointed run stopped safely: " + error_text)
            st.info("No prior checkpoint was discarded. Correct the input or configuration and resume the same run.")

_render_agent_failures(st.session_state.get("agent_trace"))

if st.session_state.get("show_manual_data"):
    _manual_data_dialog()

st.divider()
trace_tab, signals_tab, collaboration_tab, controls_tab, monitoring_tab, operator_tab, forecast_tab = st.tabs([
    "Agent audit trail", "Experimental Signals", "Collaboration plan", "Model & Decision Controls", "Monitoring & Daily Reporting", "Operator Console", "Price Forecasts"
])
with forecast_tab:
    from forecast_ui import render_forecast_tab
    render_forecast_tab(Path(os.getenv("ARTIFACT_INPUT_DIR", str(ARTIFACTS_ROOT / "input_data"))))
with trace_tab:
    st.subheader("Agent decisions and handoffs")
    st.caption(
        "This tab shows concise, auditable summaries of outputs and handoffs; "
        "it does not expose private chain-of-thought."
    )
    trace = st.session_state.get("agent_trace")
    if not trace:
        st.info("Run the crew to populate the agent audit trail.")
    else:
        agents_trace = trace.get("agents", [])
        labels = [f"{item.get('stage')}. {item.get('agent')}" for item in agents_trace]
        selected = st.selectbox("Agent", labels) if labels else None
        item = agents_trace[labels.index(selected)] if selected else None
        if item:
            fields = [
                ("ملخص التحليل", item.get("summary")),
                ("الأدلة المستخدمة", item.get("evidence") or "لا توجد أدلة منظمة"),
                ("القرار / الحالة", item.get("decision")),
                ("درجة الحسم", item.get("certainty")),
                ("الأدوات المستخدمة", item.get("tools_used") or "لا توجد أدوات مسجلة"),
                ("نقص البيانات / طلبات الموارد", item.get("data_gaps") or "لا توجد طلبات موارد"),
                ("أسباب الحجب أو المخاطر", item.get("blocking_reasons") or "لا توجد أسباب حجب مسجلة"),
                ("التسليم والخطوة التالية", item.get("next_step")),
            ]
            for title, value in fields:
                st.markdown(f"**{title}**")
                st.write(value)
            st.caption(f"التسليم إلى: {item.get('handoff_to')}")

with signals_tab:
    st.subheader("Experimental Signals")
    st.error(
        "RESEARCH ONLY — PAPER SIMULATION — NO LIVE EXECUTION. "
        "الإشارات المعروضة اقتراحات تجريبية وليست توصيات استثمارية."
    )
    trace = st.session_state.get("agent_trace")
    st.subheader("Agent Thought Process — Auditable Summaries")
    st.caption(
        "يعرض هذا القسم ملخص التفكير القابل للتدقيق والأدلة والقرارات والتسليمات، "
        "ولا يعرض السلسلة الداخلية السرية للنموذج."
    )
    trace_agents = (trace or {}).get("agents", [])
    extraction_counts = {status: sum(1 for item in trace_agents if (item.get("signal_extraction") or {}).get("status") == status) for status in ("success", "partial", "rejected", "no_action", "no_signal")}
    st.caption(
        "استخراج الإشارات: "
        f"صالحة {extraction_counts['success']} | جزئية {extraction_counts['partial']} | "
        f"مرفوضة {extraction_counts['rejected']} | NO_ACTION {extraction_counts['no_action']} | بلا إشارة {extraction_counts['no_signal']} "
        "(طبيعي لغير الـQuant والـTrader)"
    )
    if not trace_agents:
        st.info("لا يوجد أثر وكلاء محفوظ بعد. شغّل الوكلاء أولًا.")
    else:
        for agent_item in trace_agents:
            label = f"{agent_item.get('stage')}. {agent_item.get('agent')} — {agent_item.get('decision')}"
            with st.expander(label, expanded=False):
                left, right = st.columns(2)
                with left:
                    st.markdown("**ملخص التحليل القابل للتدقيق**")
                    st.write(agent_item.get("summary"))
                    st.markdown("**الأدلة المستخدمة**")
                    st.write(agent_item.get("evidence") or "لا توجد أدلة منظمة")
                    st.markdown("**الأدوات المستخدمة**")
                    st.write(agent_item.get("tools_used") or "لا توجد أدوات مسجلة")
                    st.markdown("**المقاييس**")
                    st.json(agent_item.get("metrics") or {})
                with right:
                    st.markdown("**القرار والحسم**")
                    st.write({"decision": agent_item.get("decision"), "certainty": agent_item.get("certainty")})
                    st.markdown("**نقص البيانات وطلبات الموارد**")
                    st.write(agent_item.get("data_gaps") or "لا توجد طلبات موارد")
                    st.markdown("**المخاطر وأسباب الحجب**")
                    st.write(agent_item.get("blocking_reasons") or "لا توجد أسباب حجب")
                    st.markdown("**التسليم التالي**")
                    st.write({"handoff_to": agent_item.get("handoff_to"), "next_step": agent_item.get("next_step")})
                if agent_item.get("experimental_signal"):
                    st.markdown("**الإشارة البحثية المرتبطة**")
                    st.json(agent_item["experimental_signal"])
                st.markdown("**حالة استخراج الإشارة**")
                extraction_item = agent_item.get("signal_extraction") or {"status": "not_recorded"}
                if (
                    extraction_item.get("status") == "no_signal"
                    and agent_item.get("agent") not in SIGNAL_EMITTING_AGENTS
                ):
                    st.caption(
                        "هذا الوكيل لا يُنتج إشارات (حالة طبيعية، وليست فشلًا): "
                        "الإشارات من مرحلتي Quant Researcher وProfessional Trader فقط."
                    )
                else:
                    st.json(extraction_item)

    _render_paper_result()
    from research_reports_ui import render_research_reports

    st.divider()
    render_research_reports(ARTIFACTS_ROOT)
    st.divider()
    st.subheader("Structured Experimental Signals")
    signals = [
        {"agent": item.get("agent"), **item["experimental_signal"]}
        for item in trace_agents
        if item.get("experimental_signal")
    ]
    if not signals:
        st.info("لم تُسجل إشارة تجريبية منظمة في آخر تشغيل.")
    else:
        for signal in signals:
            st.markdown(f"### {signal['agent']} — {signal['action']} — {signal['status']}")
            st.caption("paper_only=true | live_execution_allowed=false | confidence is subjective and uncalibrated")
            left, right = st.columns(2)
            with left:
                st.write("**النطاق المتوقع:**", signal.get("expected_range"))
                st.write("**الدخول / الهدف / الوقف:**", signal.get("entry_price"), signal.get("take_profit"), signal.get("stop_loss"))
                st.write("**الأفق وتاريخ المرساة:**", signal.get("horizon"), signal.get("anchor_date"))
            with right:
                st.write("**درجة الاقتناع الذاتية:**", signal.get("agent_confidence"))
                st.write("**ملخص السبب:**", signal.get("rationale_summary"))
                st.write("**شرط الفشل:**", signal.get("failure_condition"))
                st.write("**نقص البيانات:**", signal.get("data_gaps") or "لا يوجد")

with collaboration_tab:
    st.subheader("Structured collaboration contract")
    st.markdown(
        "1. **Economist** يحدد فرضيات قابلة للاختبار وشروط الفشل.  "
        "\n2. **Data Engineer** يثبت المصدر والتاريخ والنقص قبل التحليل.  "
        "\n3. **Event Analyst** يرصد الأحداث الجيوسياسية وقرارات البنوك المركزية والمؤشرات الكلية المؤثرة في الذهب فقط، "
        "ويصدّر سجلاً مهيكلاً (نوع الحدث، معامل التأثير −1..+1، تعديل التقلب، الأفق). مرحلة استشارية غير حاجبة ومعاملاتها غير مُتحقَّق منها.  "
        "\n4. **Quant Researcher** يحول الفرضية إلى تجربة قابلة لإعادة التشغيل.  "
        "\n5. **Code Auditor** يفحص التسريب والتقسيم والمعالجة.  "
        "\n6. **Trader** يختبر التنفيذ الورقي والتكاليف.  "
        "\n7. **Risk Manager** يراجع السحب والمخاطر.  "
        "\n8. **Devil's Advocate** يختبر الأزمات والحالات المضادة.  "
        "\n9. **CIO** يلخص الأدلة، بينما يبقى القرار النهائي حتميًا من ملفات البوابات."
    )
    st.info(
        "إذا طلب وكيل بيانات مفقودة، تنتقل كطلب مورد صريح إلى المرحلة التالية ولا "
        "يُستبدل النقص بتخمين أو بيانات اصطناعية."
    )

with controls_tab:
    st.subheader("Model & Decision Controls")
    st.warning(
        "هذه الإعدادات تجريبية وقابلة للتدقيق. أوزان Risk وCIO تنتج درجة استشارية فقط، "
        "ولا تغير قرار البوابات الحتمي ولا تسمح بالتنفيذ الحي."
    )
    configured = configured_provider_names()
    default_provider = (configured[0] if configured else "openrouter")
    current = st.session_state["control_config"]
    provider_options = configured or [default_provider]
    provider_index = provider_options.index(current.provider_order) if current.provider_order in provider_options else 0
    provider = st.selectbox("LLM provider", provider_options, index=provider_index)
    model = st.text_input("Model identifier", value=current.model)
    risk_weight = st.slider("Risk Manager weight", 0.0, 1.0, float(current.risk_weight), 0.05)
    cio_weight = round(1.0 - risk_weight, 2)
    st.metric("CIO weight (normalized)", cio_weight)
    st.caption("يجب أن يكون مجموع Risk وCIO مساويًا لـ 1. الأوزان لا تتجاوز البوابات الحتمية.")
    candidate = ControlConfig(provider_order=provider, model=model, risk_weight=risk_weight, cio_weight=cio_weight)
    if st.button("Save experimental controls"):
        try:
            path = save_control_config(candidate)
            st.session_state["control_config"] = candidate
            st.success(f"Saved reproducible controls to {path}")
        except ValueError as exc:
            st.error(str(exc))
    st.json({
        "provider_order": candidate.provider_order,
        "model": candidate.model,
        "risk_weight": candidate.risk_weight,
        "cio_weight": candidate.cio_weight,
        "official_gate_override_allowed": False,
        "purpose": "experimental_advisory_only",
    })

with monitoring_tab:
    st.subheader("Monitoring & Daily Reporting")
    st.warning(
        "عرض تشغيلي قابل للتدقيق — paper-only. هذا التبويب لا يرسل أوامر، "
        "ولا يغير CIO_GATE أو حدود المخاطر."
    )
    report = latest_monitoring_report()
    if not report:
        st.info("لا يوجد daily report محفوظ بعد. شغّل دورة monitoring عبر CLI أولًا.")
    else:
        executive = report.get("sections", {}).get("executive", {})
        left, right, third = st.columns(3)
        left.metric("Report status", report.get("status", "UNKNOWN"))
        right.metric("Overall status", executive.get("overall_status", "UNKNOWN"))
        third.metric("Open alerts", executive.get("open_alert_count", 0))
        st.caption(
            f"Report: {report.get('report_id')} | Snapshot: {report.get('snapshot_id')} | "
            f"As of UTC: {report.get('as_of_utc')}"
        )
        st.markdown("**Data health**")
        st.json(report.get("sections", {}).get("data_health", {}))
        st.markdown("**Pipeline / paper execution / risk health**")
        st.json({
            "pipeline": report.get("sections", {}).get("pipeline_health", {}),
            "paper_execution": report.get("sections", {}).get("paper_execution", {}),
            "risk_and_capital": report.get("sections", {}).get("risk_and_capital", {}),
        })
        if report.get("open_alerts"):
            st.markdown("**Open alerts**")
            st.dataframe(report["open_alerts"], width="stretch")
        st.markdown("**Audit manifest**")
        st.json(report.get("audit", {}))
        st.markdown("**Limitations**")
        st.write(report.get("limitations") or ["None recorded."])

with operator_tab:
    st.subheader("Operator Console — Optional")
    st.caption(
        "هذه الواجهة مرتبطة بنفس artifacts التي يقرأها Operator TUI. "
        "الإجراءات المتاحة read-only أو تبني تقرير مراقبة حتميًا فقط."
    )
    st.warning(
        "لا يشغل هذا التبويب CrewAI، ولا ينفذ Paper Execution، ولا يرسل أوامر، "
        "ولا يغير CIO_GATE أو حدود المخاطر."
    )
    current_report = latest_monitoring_report()
    if current_report:
        executive = current_report.get("sections", {}).get("executive", {})
        left, right, third = st.columns(3)
        left.metric("Latest status", executive.get("overall_status", current_report.get("status", "UNKNOWN")))
        right.metric("Open alerts", executive.get("open_alert_count", 0))
        third.metric("Paper only", "YES" if current_report.get("paper_only", True) else "CHECK")
    else:
        st.info("لا يوجد تقرير حالي؛ يمكن بناء snapshot من artifacts الموجودة.")

    if st.button("Build safe monitoring snapshot", type="secondary"):
        with st.spinner("Building deterministic monitoring snapshot…"):
            return_code, stdout, stderr = run_safe_monitoring_snapshot()
        if return_code == 0:
            st.success("تم بناء تقرير المراقبة دون تشغيل الوكلاء أو التداول.")
            if stdout:
                st.code(stdout, language="json")
            st.rerun()
        else:
            st.error("فشل بناء تقرير المراقبة؛ لم يتم اعتبار الدورة ناجحة.")
            if stdout:
                st.code(stdout, language="text")
            if stderr:
                st.code(stderr, language="text")

    st.divider()
    st.markdown("**GitHub Actions — read-only**")
    if st.button("Refresh Actions status"):
        st.code(read_github_actions(), language="json")

    st.divider()
    st.markdown("**Optional OpenRouter Agent TUI**")
    st.write(
        "يمكن تشغيل TUI الاختياري محليًا للتشخيص وتجارب tool calling، "
        "لكن لا يعتمد عليه الموقع كمصدر وحيد للنموذج ولا يملك صلاحية تجاوز البوابات."
    )
    st.code(
        "cd operator-tui\nnpm start\n\n"
        "# optional skill integration\n"
        "gh skill install OpenRouterTeam/skills create-agent-tui --scope project",
        language="bash",
    )
    st.json({
        "operator_tui": "optional",
        "shared_artifacts": "artifacts/monitoring",
        "paper_only": True,
        "live_execution_allowed": False,
        "official_gate_override_allowed": False,
        "openrouter_agent_required": False,
    })

st.caption("Research and paper-trading only. This app never places live orders.")
