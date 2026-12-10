"""Phase 3 integration tests. No external credentials or model calls."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import duckdb
import httpx
import openai
import pandas as pd
import plotly.graph_objects as go
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from agent import graph, semantic, tools
from app import _get_setting, ensure_warehouse_ready
from data import generate_data

CASES = {
    "reloan_drop": (2, ["P2_Core", "P3_Growth", "2026-12-01", "55.55%", "48.15%"], 2),
    "bad_debt_bridge": (1, ["C4_Affiliate", "P2_Core", "P3_Growth", "63,881.53", "2026-11-01"], 3),
    "maturity_mtd_trap": (
        1,
        ["INSUFFICIENT_MATURITY", "MTD_PARTIAL_MONTH", "2026-11-01", "3.36%", "75,390.55"],
        5,
    ),
    "delay_zero_denom": (
        1,
        ["C5_PartnerAPI", "2026-12-05", "P4_Lite", "SOURCE_DELAYED", "NO_DENOMINATOR"],
        5,
    ),
}


@pytest.mark.parametrize("case_id", CASES)
def test_replay(case_id, monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: pytest.fail("Demo used a model"))
    assert {case["id"] for case in graph.DEMO_CASES} == set(CASES)
    r = graph.run_demo_case(case_id)
    charts, phrases, queries = CASES[case_id]
    assert r["status"] == "OK" and r["answer"] and r["tool_trace"]
    assert all(p in r["answer"] for p in phrases)
    assert len(r["charts"]) == charts
    assert all(
        c["title"] and isinstance(c["figure"], go.Figure) and c["figure"].data for c in r["charts"]
    )
    codes = [w["code"] for w in r["warnings"]]
    assert len(codes) == len(set(codes))
    for i, step in enumerate(r["tool_trace"], 1):
        assert step["step"] == i
        assert {"tool_name", "arguments", "status", "warnings", "result"} <= step.keys()
    report = graph.export_markdown_report(r)
    assert all(
        x in report for x in [r["question"], r["answer"], "2026-12-08", "SQL", r["timestamp"], *codes]
    )
    assert len(r["sql_evidence"]) == queries
    for item in r["sql_evidence"]:
        assert item["sql"] in report
        if item["parameters"]:
            assert json.dumps(item["parameters"], ensure_ascii=False) in report
    if case_id == "maturity_mtd_trap":
        assert {"INSUFFICIENT_MATURITY", "MTD_PARTIAL_MONTH"} <= set(codes)
        assert list(r["charts"][0]["figure"].data[0].y) == [
            row["daily_avg_gmv_usd"] for row in r["tool_trace"][-1]["result"]["rows"]
        ]
    if case_id == "delay_zero_denom":
        assert {"NO_DENOMINATOR", "SOURCE_DELAYED"} <= set(codes)
        assert r["tool_trace"][-1]["result"]["rows"][0]["fpd7_rate"] is None
        assert list(r["charts"][0]["figure"].data[0].x) == [f"2026-12-0{i}" for i in range(1, 6)]


def call(name, **kwargs):
    return SimpleNamespace(
        id="call_" + name,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(kwargs)),
    )


def reply(*calls, answer=None):
    msg = SimpleNamespace(content=answer, tool_calls=calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def mock_client(*responses):
    client = Mock()
    client.chat.completions.create.side_effect = list(responses)
    return client


def test_multistep_and_parallel_tools():
    client = mock_client(
        reply(call("lookup_metric_spec", metric_query="复借率"), call("check_data_health")),
        reply(call("analyze_reloan_attribution", base_month="2026-10", compare_month="2026-11")),
        reply(answer="复借率下降，先排查审批环节。"),
    )
    app = graph.build_credit_agent_graph(client, "offline")
    r = app.invoke({"question": "复借率为何下降？", "history": [{"role": "user", "content": "11 月"}]})
    assert {"plan_or_act", "execute_tools", "finalize"} <= set(app.get_graph().nodes)
    assert r["steps"] == 2 and len(r["tool_trace"]) == 3
    assert r["status"] == "OK" and "审批" in r["answer"]
    assert len(r["charts"]) == 2 and len(r["sql_evidence"]) == 5
    first, second, _ = client.chat.completions.create.call_args_list
    assert first.kwargs["tools"] == tools.OPENAI_TOOL_SCHEMAS
    assert first.kwargs["model"] == "offline"
    prompt, history, question = first.kwargs["messages"]
    assert prompt["role"] == "system" and semantic.get_schema_summary_text() in prompt["content"]
    assert history["content"] == "11 月" and question["content"] == r["question"]
    assert [m["tool_call_id"] for m in second.kwargs["messages"][-2:]] == [
        "call_lookup_metric_spec",
        "call_check_data_health",
    ]


BAD = reply(call("run_safe_sql", sql="SELECT missing_column FROM dwd_loan_orders"))


def test_sql_repair_with_hint():
    client = mock_client(
        BAD,
        reply(call("run_safe_sql", sql="SELECT COUNT(*) AS n FROM dwd_loan_orders")),
        reply(answer="已修正字段。"),
    )
    r = graph.build_credit_agent_graph(client, "mock").invoke(
        {"messages": [{"role": "user", "content": "订单数"}]}
    )
    feedback = json.loads(
        client.chat.completions.create.call_args_list[1].kwargs["messages"][-1]["content"]
    )
    assert feedback["status"] == "SQL_ERROR" and feedback["error"]
    assert "dwd_loan_orders" in feedback["schema_hint"]
    assert r["status"] == "OK" and r["sql_error_retries"] == 1
    assert [s["status"] for s in r["tool_trace"]] == ["SQL_ERROR", "OK"]
    assert len(r["charts"]) == 1 and r["answer"] == "已修正字段。"


def test_sql_exhaustion():
    client = mock_client(BAD, BAD, BAD)
    r = graph.build_credit_agent_graph(client, "mock").invoke({"question": "坏查询"})
    assert r["status"] == "ERROR" and r["sql_error_retries"] == 2
    assert len(r["tool_trace"]) == 3 and "SQL" in r["answer"]


def test_step_budget():
    client = Mock()
    client.chat.completions.create.return_value = reply(call("lookup_metric_spec", metric_query="GMV"))
    r = graph.build_credit_agent_graph(client, "mock", max_steps=2).invoke({"question": "循环"})
    assert r["steps"] == len(r["tool_trace"]) == 2
    assert r["status"] == "MAX_STEPS" and "上限" in r["answer"]
    assert client.chat.completions.create.call_count == 3
    assert client.chat.completions.create.call_args.kwargs["tool_choice"] == "none"


@pytest.mark.parametrize("key", ["", " \t ", None])
def test_missing_key(key, monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: pytest.fail("Missing key reached OpenAI"))
    r = graph.run_agent_live("问题", key)
    assert r["status"] == "ERROR" and "API Key" in r["answer"]


@pytest.mark.parametrize("code,expected", [(401, "鉴权"), (429, "429"), (None, "网络")])
def test_live_errors_are_sanitized(code, expected, monkeypatch):
    secret = "do-not-echo-this"
    request = httpx.Request("POST", "https://example.invalid")
    if code:
        exc = openai.AuthenticationError if code == 401 else openai.RateLimitError
        error = exc(secret, response=httpx.Response(code, request=request), body=None)
    else:
        error = openai.APIConnectionError(message=secret, request=request)
    monkeypatch.setattr(openai, "OpenAI", Mock(return_value=mock_client(error)))
    r = graph.run_agent_live("问题", secret)
    assert r["status"] == "ERROR" and expected in r["answer"]
    assert secret not in repr(r) and secret not in graph.export_markdown_report(r)


def test_ensure_warehouse_ready(tmp_path, monkeypatch):
    path = tmp_path / "data" / "credit_dw.duckdb"
    assert ensure_warehouse_ready(path) == path
    with duckdb.connect(str(path), read_only=True) as db:
        months, orders = db.execute(
            "SELECT COUNT(*), SUM(order_cnt) FROM vw_monthly_credit_summary"
        ).fetchone()
    assert months == 12 and orders > 0
    assert tools.check_data_health(db_path=path)["status"] == "OK"

    # A fresh Streamlit cache should reuse the published warehouse, too.
    ensure_warehouse_ready.clear(path)
    monkeypatch.setattr(generate_data, "main", lambda *_: pytest.fail("Rebuilt existing warehouse"))
    assert ensure_warehouse_ready(path) == path


def test_failed_warehouse_rebuild_preserves_previous_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "credit_dw.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE previous_snapshot AS SELECT 1 AS version")
    # DuckDB rejects this last table, after the earlier tables have been written.
    monkeypatch.setattr(generate_data, "build_pipeline_status", pd.DataFrame)
    with pytest.raises(duckdb.Error):
        generate_data.main(path)
    with duckdb.connect(str(path), read_only=True) as db:
        assert db.execute("SELECT version FROM previous_snapshot").fetchone() == (1,)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "secrets",
    [{}, {"LLM_MODEL": ""}, Mock(get=Mock(side_effect=FileNotFoundError))],
    ids=["empty-store", "empty-value", "missing-file"],
)
def test_get_setting_without_secrets(secrets, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr(st, "secrets", secrets)
    assert _get_setting("LLM_MODEL", "default-model") == "default-model"
    assert _get_setting("LLM_MODEL") == ""


def test_get_setting_prefers_environment_then_cloud_secrets(monkeypatch):
    monkeypatch.setattr(st, "secrets", {"LLM_MODEL": "cloud-model"})
    monkeypatch.setenv("LLM_MODEL", "local-model")
    assert _get_setting("LLM_MODEL", "default-model") == "local-model"
    monkeypatch.delenv("LLM_MODEL")
    assert _get_setting("LLM_MODEL", "default-model") == "cloud-model"


def test_app_offline(tmp_path, monkeypatch):
    path = tmp_path / "credit_dw.duckdb"
    monkeypatch.setattr(generate_data, "DB_PATH", path)
    monkeypatch.setattr(tools, "_DB", path)
    st.cache_resource.clear()
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: pytest.fail("App used a model"))
    app = AppTest.from_file(str(semantic.ROOT_DIR / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.error
    assert path.is_file()
    assert [tab.label for tab in app.tabs] == [
        "智能问数与异动诊断", "自动化报表与沙盘", "指标字典与数据健康", "消融评测看板"
    ]
    assert app.chat_input[0].disabled
    assert [card.value for card in app.metric] == [
        "2026-12-08",
        "1",
        "2026-11-01",
        "2026-12-01",
        "8 / 31 天",
    ]
    for case in graph.DEMO_CASES:
        app.button(key=case["id"]).click().run()
        assert not app.exception and not app.error
    assert len(app.chat_message) == 8 and len(app.get("download_button")) == 4
    app.sidebar.button[0].click().run()
    assert not app.chat_message and not app.exception


def test_app_live_routing(monkeypatch):
    fake = Mock(return_value=mock_client(reply(answer="实时诊断完成"), reply(answer="继续诊断")))
    monkeypatch.setattr(openai, "OpenAI", fake)
    monkeypatch.setenv("LLM_API_KEY", "mock-only")
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.invalid/v1")
    app = AppTest.from_file(str(semantic.ROOT_DIR / "app.py"), default_timeout=20).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    assert app.sidebar.text_input[0].value == ""
    assert app.sidebar.text_input[1].disabled
    app.button(key="reloan_drop").click().run()
    app.chat_input[0].set_value("再查一下").run()
    assert not app.exception and not app.error
    assert fake.call_count == 2
    fake.assert_called_with(api_key="mock-only", base_url="https://provider.invalid/v1")
    messages = fake.return_value.chat.completions.create.call_args.kwargs["messages"]
    assert [m["content"] for m in messages[1:]] == [
        graph.DEMO_CASES[0]["question"],
        "实时诊断完成",
        "再查一下",
    ]
    app.sidebar.text_input[0].set_value("visitor-only").run()
    assert not app.sidebar.text_input[1].disabled
    app.sidebar.text_input[1].set_value("https://visitor.invalid/v1").run()
    app.sidebar.text_input[0].set_value("").run()
    assert app.sidebar.text_input[1].value == "https://provider.invalid/v1"
    assert app.sidebar.text_input[1].disabled


def test_invalid_rate_kept_out_of_model_and_chart():
    sql = "SELECT COUNT(*) AS order_cnt, AVG(fpd7_flag) AS fpd7 FROM dwd_loan_orders WHERE product_line='P4_Lite' AND tenor_months=6 AND is_fpd7_mature"
    client = mock_client(reply(call("run_safe_sql", sql=sql)), reply(answer="FPD7 为 0.0%。"))
    result = graph.build_credit_agent_graph(client, "mock").invoke({"question": "FPD7"})
    assert "N/A" in result["answer"] and "0.0%" not in result["answer"]
    assert not result["charts"] and result["tool_trace"][0]["result"]["rows"][0]["fpd7"] is None
    feedback = json.loads(client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
    assert feedback["status"] == "NO_DENOMINATOR" and "rows" not in feedback


@pytest.fixture
def immature_fpd7_entry():
    sql = """
        SELECT grant_month, COUNT(*) AS total_orders,
               COUNT(*) FILTER (WHERE is_fpd7_mature) AS mature_orders,
               AVG(fpd7_flag) FILTER (WHERE is_fpd7_mature) AS mature_fpd7_rate,
               100 * AVG(fpd7_flag) FILTER (WHERE is_fpd7_mature) AS fpd7_pct_of_mature_orders
        FROM dwd_loan_orders WHERE grant_month = '2026-11'
        GROUP BY grant_month
    """
    entry = graph._execute(1, "run_safe_sql", {"sql": sql})
    assert entry["status"] == "INSUFFICIENT_MATURITY"
    return entry


def test_blocked_feedback_keeps_counts_and_context(immature_fpd7_entry):
    feedback = json.loads(graph._feedback(immature_fpd7_entry))
    assert "rows" not in feedback
    assert feedback["sample_counts"] == [
        {"grant_month": "2026-11", "total_orders": 6602, "mature_orders": 222}
    ]
    assert immature_fpd7_entry["result"]["rows"][0]["mature_fpd7_rate"] > 0


def test_finalize_preserves_negation_and_heading_but_redacts_zero_claim(immature_fpd7_entry):
    negation = "2026年11月 FPD7 绝非降到 0%"
    heading = "为什么会误以为 FPD7 降到 0%？"
    claim = "2026年11月 FPD7 为 0%"
    answer = graph._finalize(
        {"answer": f"{negation}。\n### {heading}\n{claim}。", "tool_trace": [immature_fpd7_entry]}
    )["answer"]
    assert negation in answer and f"### {heading}" in answer
    assert claim not in answer and "N/A" in answer


def test_benchmark_input(tmp_path, monkeypatch):
    # Only a temporary fixture, never place scores in the project's eval directory.
    monkeypatch.setattr(semantic, "ROOT_DIR", tmp_path)
    folder = tmp_path / "eval"
    folder.mkdir()
    path = folder / "results.json"
    path.write_text(
        json.dumps(
            {
                "summary": {v: {"fixture": n} for n, v in enumerate(["V0", "V1", "V2"])},
                "failure_to_fix": [{"question": "fixture", "V0": "error", "V2": "ok"}],
            }
        )
    )
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20
    ).run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 2
    assert app.dataframe[-1].value["question"].tolist() == ["fixture"]
    path.write_text("{")
    app.run()
    assert not app.exception and any("无法解析" in item.value for item in app.warning)
