"""Phase 5 offline reporting, maturity protection and scenario reconciliation."""

import json
import shutil
from collections import Counter
from io import BytesIO

import duckdb
import openai
import plotly.graph_objects as go
import pytest
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from agent import semantic, workflows
from agent.charts import PRODUCT_LABELS, build_bad_debt_sandbox_chart
from agent.graph import DEMO_CASES


@pytest.mark.parametrize(
    "month,days,expected_qa,fpd7,reloan",
    [
        ("2026-10", 31, ["PASS", "PASS", "PASS", "PASS"], "15.91%", "55.55%"),
        ("2026-11", 30, ["WARN", "PASS", "PASS", "PASS"], "-", "48.15%"),
        ("2026-12", 8, ["WARN", "WARN", "WARN", "PASS"], "-", "-"),
    ],
)
def test_periodic_report(month, days, expected_qa, fpd7, reloan):
    report = workflows.generate_periodic_report(month)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["period_month"] == month
    values = {r["key"]: r for r in report["executive_summary"]}
    assert len(values) == 13
    assert values["elapsed_days"]["current"] == days
    assert values["fpd7_rate"]["current_display"] == fpd7
    assert values["reloan_7d_rate"]["current_display"] == reloan
    for metric, protected in (
        ("fpd7_rate", fpd7 == "-"),
        ("est_loss_rate", fpd7 == "-"),
        ("reloan_7d_rate", reloan == "-"),
    ):
        assert (values[metric]["current"] is None) == protected
        assert (values[metric]["current_display"] == "-") == protected

    matrix = report["product_kpi_matrix"]
    assert len(matrix) == 12
    assert {(r["product_line"], r["tenor_months"]) for r in matrix} == {
        (p, t) for p in PRODUCT_LABELS for t in (1, 3, 6)
    }
    for row in matrix:
        assert row["product_label"] == PRODUCT_LABELS[row["product_line"]]
        empty = row["product_line"] == "P4_Lite" and row["tenor_months"] in (3, 6)
        assert (row["orders"] == 0) == empty
        for key in ("fpd7_rate", "est_loss_rate", "reloan_7d_rate"):
            if empty or values[key]["current"] is None:
                assert row[key] is None and row[f"{key}_display"] == "-"

    channels = report["channel_acquisition"]
    assert len(channels) == 5
    for rows in (matrix, channels):
        assert sum(r["orders"] for r in rows) == values["orders"]["current"]
        assert sum(r["gmv_usd"] for r in rows) == pytest.approx(
            values["gmv_usd"]["current"]
        )
    spend = sum(r["ad_spend_usd"] for r in channels)
    assert spend == pytest.approx(values["ad_spend_usd"]["current"])
    assert spend / sum(r["new_orders"] for r in channels) == pytest.approx(
        values["cpa_usd"]["current"]
    )
    for row in channels:
        assert row["cpa_usd"] == pytest.approx(row["ad_spend_usd"] / row["new_orders"])
    qa = report["qa_checks"]
    assert [r["status"] for r in qa] == expected_qa
    assert all(r["check_name"] and r["detail"] for r in qa)
    assert "P4_Lite" in qa[3]["detail"] and "-" in qa[3]["detail"]
    assert (
        month in report["markdown_summary"] and "日均放款" in report["markdown_summary"]
    )
    delayed = [r for r in channels if r["pipeline_status"] == "延迟待补"]
    if month == "2026-12":
        assert [(r["channel"], r["latest_data_date"]) for r in delayed] == [
            ("C5_PartnerAPI", "2026-12-05")
        ]
        assert values["fpd7_rate"]["previous"] is None
        assert values["fpd7_rate"]["previous_display"] == "-"
        assert values["daily_avg_gmv_mom"]["current"] == pytest.approx(
            0.01966, abs=0.00001
        )
        assert "8/31" in qa[1]["detail"] and "日均" in qa[1]["detail"]
        assert (
            "缺失日期不计零" in qa[2]["detail"] and "C5_PartnerAPI" in qa[2]["detail"]
        )
    else:
        assert not delayed


def test_first_warehouse_month_has_no_fabricated_previous_comparison():
    report = workflows.generate_periodic_report("2026-01")
    assert report["previous_month"] == "2025-12"
    assert all(
        r["previous"] is None and r["previous_display"] == "-"
        for r in report["executive_summary"]
    )
    mom = next(
        r for r in report["executive_summary"] if r["key"] == "daily_avg_gmv_mom"
    )
    assert mom["current"] is None and mom["current_display"] == "-"


def _formatted_workbook(content, titles):
    assert isinstance(content, bytes) and content.startswith(b"PK")
    workbook = load_workbook(BytesIO(content))
    assert workbook.sheetnames == titles
    for sheet in workbook:
        assert sheet.max_row > 1 and sheet.freeze_panes == "A2"
        for header in sheet[1]:
            assert header.value and header.font.bold
            assert header.font.color.rgb.endswith("FFFFFF")
            assert header.fill.fgColor.rgb.endswith("1E3A8A")
            assert header.border.bottom.style
    return workbook


def test_periodic_excel_format_and_missing_values():
    report = workflows.generate_periodic_report("2026-12")
    content = workflows.export_periodic_report_excel(report)
    workbook = _formatted_workbook(
        content,
        ["整体达成汇总", "产品线KPI矩阵", "渠道获客与CPA", "周报质检与口径说明"],
    )
    assert workbook.properties.modified.date().isoformat() == report["as_of_date"]
    assert workflows.export_periodic_report_excel(report) == content
    summary = {r[0].value: r[1] for r in workbook.worksheets[0].iter_rows(min_row=2)}
    formats = {"integer": "#,##0", "money": "#,##0.00", "percent": "0.00%"}
    for r in report["executive_summary"]:
        cell = summary[r["metric"]]
        if r["current"] is None:
            assert cell.value == "-" and cell.fill.fgColor.rgb.endswith("FEF3C7")
        else:
            assert cell.value == pytest.approx(r["current"]) and cell.data_type == "n"
            assert cell.number_format == formats[r["format"]]
    matrix = workbook.worksheets[1]
    assert matrix.max_row == 13
    header = {c.value: c.column - 1 for c in matrix[1]}
    empty_rows = [
        r
        for r in matrix.iter_rows(min_row=2)
        if r[header["产品线"]].value == PRODUCT_LABELS["P4_Lite"]
        and r[header["期限（月）"]].value in (3, 6)
    ]
    assert len(empty_rows) == 2
    assert all(
        r[header["放款订单数"]].value == 0 and r[header["成熟 FPD7"]].value == "-"
        for r in empty_rows
    )
    warnings = [
        c
        for row in workbook.worksheets[3].iter_rows()
        for c in row
        if c.value == "WARN"
    ]
    assert len(warnings) == 3 and all(
        c.fill.fgColor.rgb.endswith("FEF3C7") for c in warnings
    )
    workbook.close()


def test_sandbox_scenarios_and_profit_reconciliation():
    scenarios = {
        key: workflows.run_bad_debt_sandbox(scenario=key)
        for key in ("conservative", "baseline", "optimistic")
    }
    baseline = scenarios["baseline"]["scenario_summary"]
    assert baseline == scenarios["baseline"]["baseline_summary"]
    assert all(value == 0 for value in scenarios["baseline"]["deltas"].values())
    for result in scenarios.values():
        assert result["status"] == "OK" and result["baseline_summary"] == baseline
        assert json.loads(json.dumps(result, allow_nan=False)) == result
        s, deltas = result["scenario_summary"], result["deltas"]
        assert s["net_profit_usd"] == pytest.approx(
            s["gross_income_usd"]
            - s["funding_cost_usd"]
            - s["est_bad_debt_usd"]
            - s["acq_cost_usd"]
        )
        assert deltas["loss_rate_delta_pp"] == pytest.approx(
            100 * (s["est_loss_rate"] - baseline["est_loss_rate"])
        )
        assert deltas["ue_rate_delta_pp"] == pytest.approx(
            100 * (s["ue_rate"] - baseline["ue_rate"])
        )
        assert deltas["bad_debt_delta_usd"] == pytest.approx(
            s["est_bad_debt_usd"] - baseline["est_bad_debt_usd"]
        )
        assert deltas["net_profit_delta_usd"] == pytest.approx(
            -deltas["bad_debt_delta_usd"]
        )
        assert sum(
            r["sim_bad_debt_usd"] for r in result["product_comparison"]
        ) == pytest.approx(s["est_bad_debt_usd"])
        assert sum(r["sim_net_profit_usd"] for r in result["slices"]) == pytest.approx(
            s["net_profit_usd"]
        )
    debt = [r["scenario_summary"]["est_bad_debt_usd"] for r in scenarios.values()]
    assert debt[0] > debt[1] > debt[2]
    assert debt[0] / debt[1] == pytest.approx(1.05 * 1.02)
    assert debt[2] / debt[1] == pytest.approx(0.95 * 0.96)
    report = workflows.generate_periodic_report("2026-10")
    loss = next(
        r["current"] for r in report["executive_summary"] if r["key"] == "est_loss_rate"
    )
    assert baseline["est_loss_rate"] == pytest.approx(loss)


@pytest.mark.parametrize("shock", [-0.2, 0.3, 100])
def test_sandbox_relative_shock_product_filter_and_cap(shock):
    result = workflows.run_bad_debt_sandbox(
        scenario="baseline", product_line="P2_Core", fpd7_shock_pct=shock
    )
    assert result["status"] == "OK"
    assert [p["product_line"] for p in result["product_comparison"]] == ["P2_Core"]
    assert {row["product_line"] for row in result["slices"]} == {"P2_Core"}
    for row in result["slices"]:
        assert row["sim_fpd7"] == pytest.approx(
            min(1.0, row["base_fpd7"] * (1 + shock))
        )
    if shock == 100:
        assert any(row["sim_fpd7"] == 1.0 for row in result["slices"])
    assert (result["deltas"]["bad_debt_delta_usd"] > 0) == (shock > 0)


def test_sandbox_acquisition_costs_and_maturity_gate():
    with_cost = workflows.run_bad_debt_sandbox(month="2026-09", product_line="P1_Prime")
    without_cost = workflows.run_bad_debt_sandbox(
        month="2026-09", product_line="P1_Prime", include_acq_cost=False
    )
    for name in ("baseline_summary", "scenario_summary"):
        a, b = with_cost[name], without_cost[name]
        assert a["acq_cost_usd"] > 0 and b["acq_cost_usd"] == 0
        assert b["net_profit_usd"] - a["net_profit_usd"] == pytest.approx(
            a["acq_cost_usd"]
        )
        assert a["est_bad_debt_usd"] == b["est_bad_debt_usd"]
    immature = workflows.run_bad_debt_sandbox("2026-11")
    assert immature["status"] == "INSUFFICIENT_MATURITY"
    assert immature["maturity_coverage"] == {
        "total": 6602,
        "mature": 222,
        "coverage": 222 / 6602,
    }
    for key in (
        "scenario_summary",
        "baseline_summary",
        "slices",
        "product_comparison",
        "deltas",
    ):
        assert not immature.get(key)


def test_sandbox_excel_and_chart():
    result = workflows.run_bad_debt_sandbox(
        "2026-08", scenario="optimistic", fpd7_shock_pct=0.1
    )
    workbook = _formatted_workbook(
        workflows.export_bad_debt_excel(result),
        ["情景汇总对比", "分产品期限测算明细", "参数与假设说明"],
    )
    assert workbook.worksheets[1].max_row == 1 + len(result["slices"])
    assert any(
        "乐观版" in str(c.value)
        for row in workbook.worksheets[2].iter_rows()
        for c in row
    )
    debt_row = next(
        r
        for r in workbook.worksheets[0].iter_rows()
        if r[0].value == "预估坏账额（美元）"
    )
    assert debt_row[2].value == pytest.approx(
        result["scenario_summary"]["est_bad_debt_usd"]
    )
    assert debt_row[2].number_format == "#,##0.00"
    workbook.close()
    fig = build_bad_debt_sandbox_chart(result)
    assert isinstance(fig, go.Figure)
    assert [trace.name for trace in fig.data] == [
        "基准预估坏账额",
        "当前情景预估坏账额",
    ]
    assert fig.layout.legend.x == 0.5 and fig.layout.legend.xanchor == "center"
    for trace, field in zip(
        fig.data, ("base_bad_debt_usd", "sim_bad_debt_usd"), strict=True
    ):
        rows = result["product_comparison"]
        assert list(trace.x) == pytest.approx([r[field] for r in rows])
        assert list(trace.y) == [r["product_label"] for r in rows]
        assert "美元" in trace.hovertemplate
    assert list(fig.layout.yaxis.ticktext) == [
        r["product_label"].split(" ", 1)[0] for r in result["product_comparison"]
    ]


def test_radar_alerts_and_demo_links():
    result = workflows.scan_anomaly_radar()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    alerts = result["alerts"]
    assert len({a["id"] for a in alerts}) == len(alerts) == 5
    assert Counter(a["severity"] for a in alerts) == {"high": 2, "medium": 2, "ok": 1}
    linked = {a["suggested_demo_case"]: a for a in alerts if a["suggested_demo_case"]}
    assert set(linked) == {case["id"] for case in DEMO_CASES}
    for case, phrases, severity in (
        ("reloan_drop", ["-7.40"], "high"),
        ("bad_debt_bridge", ["15.91%", "4.90", "9.07"], "high"),
        ("delay_zero_denom", ["C5_PartnerAPI", "2026-12-05", "3 天"], "medium"),
        ("maturity_mtd_trap", ["3.4%", "50%", "8/31", "+2.0%"], "medium"),
    ):
        alert = linked[case]
        assert alert["severity"] == severity and alert["cta_label"].startswith(
            "交给 Agent"
        )
        body = " ".join(
            alert[k] for k in ("tag", "title", "metric_highlight", "detail")
        )
        assert all(phrase in body for phrase in phrases)
    healthy = next(a for a in alerts if a["severity"] == "ok")
    assert healthy["suggested_demo_case"] is None
    assert all(code in str(healthy) for code in ("P1_Prime", "C1_Organic"))


def test_radar_recalculates_reloan_threshold(tmp_path, warehouse_path):
    # A counterfactual snapshot with a much lower October conversion removes the November drop.
    path = tmp_path / "counterfactual.duckdb"
    shutil.copyfile(warehouse_path, path)
    with duckdb.connect(str(path)) as db:
        db.execute(
            "UPDATE dws_reloan_funnel SET granted_7d_cnt = 0 WHERE eligible_month = '2026-10'"
        )
    alerts = workflows.scan_anomaly_radar(db_path=path)["alerts"]
    assert not any(
        a["suggested_demo_case"] == "reloan_drop" and a["severity"] == "high"
        for a in alerts
    )
    assert any(
        a["suggested_demo_case"] == "bad_debt_bridge" and a["severity"] == "high"
        for a in alerts
    )


def test_reporting_tab_and_radar_agent_handoff(monkeypatch):
    monkeypatch.setattr(
        openai, "OpenAI", lambda **kw: pytest.fail("Offline workflow requested a model")
    )
    page = AppTest.from_file(
        str(semantic.ROOT_DIR / "app.py"), default_timeout=20
    ).run()
    assert [tab.label for tab in page.tabs] == [
        "智能问数与异动诊断",
        "自动化报表与沙盘",
        "指标字典与数据健康",
        "消融评测看板",
    ]
    assert not page.exception and not page.error
    page.button(key="radar_reloan_drop").click().run()
    agent, workflow = page.tabs[:2]
    assert not page.exception and not page.error
    offline = page.session_state["runs"][False]
    assert len(offline) == 1 and offline[0]["status"] == "OK"
    assert len(agent.chat_message) == 2
    assert (
        len(agent.get("plotly_chart"))
        == len(workflow.get("plotly_chart"))
        == len(offline[0]["charts"])
    )
    assert any("已同步" in message.value for message in workflow.caption)
    assert any("48.15%" in entry.value for entry in workflow.markdown)

    # Radar actions stay local even if the user is viewing a live conversation.
    page.sidebar.radio[0].set_value(page.sidebar.radio[0].options[1]).run()
    page.button(key="radar_delay_zero_denom").click().run()
    assert not page.exception and not page.error and not page.tabs[0].chat_message
    assert (
        not page.session_state["runs"][True]
        and len(page.session_state["runs"][False]) == 2
    )
    assert len(page.tabs[1].get("plotly_chart")) == 1
    page.sidebar.radio[0].set_value(page.sidebar.radio[0].options[0]).run()
    assert len(page.tabs[0].chat_message) == 4

    page.segmented_control(key="workflow_view").set_value("一键周报与月报").run()
    workflow = page.tabs[1]
    assert not page.exception and not page.error
    assert len(workflow.dataframe) == 3 and len(workflow.get("download_button")) == 2
    table = workflow.dataframe[0].value.set_index("指标")
    assert table.loc["7日复借率", "本期（2026-12）"] == "-"
    page.selectbox(key="report_month").set_value("2026-10").run()
    table = page.tabs[1].dataframe[0].value.set_index("指标")
    assert table.loc["成熟 FPD7", "本期（2026-10）"] == "15.91%"

    page.segmented_control(key="workflow_view").set_value("坏账预估沙盘").run()
    page.selectbox(key="sandbox_product").set_value("P1_Prime")
    page.slider(key="sandbox_shock").set_value(10).run()
    workflow = page.tabs[1]
    assert not page.exception and not page.error
    assert len(workflow.metric) == 4 and len(workflow.get("plotly_chart")) == 1
    assert set(workflow.dataframe[0].value["产品线"]) == {PRODUCT_LABELS["P1_Prime"]}
    assert len(workflow.get("download_button")) == 1

    page.segmented_control(key="workflow_view").set_value("异动巡检雷达").run()
    assert len(page.session_state["runs"][False]) == 2
    page.sidebar.button[0].click().run()
    assert not page.tabs[0].chat_message and not page.tabs[1].get("plotly_chart")
    assert not page.exception and not page.error
