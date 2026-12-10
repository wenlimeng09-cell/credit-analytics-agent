"""Offline contract, warehouse regression and edge-case tests for Phase 2."""

import json

import duckdb
import plotly.graph_objects as go
import pytest

from agent import tools
from agent.charts import (
    build_generic_sql_chart,
    build_profit_bridge_waterfall,
    build_reloan_attribution_chart,
    build_reloan_funnel_chart,
)
from agent.tools import (
    OPENAI_TOOL_SCHEMAS,
    check_data_health,
    execute_tool,
    lookup_metric_spec,
    run_safe_sql,
)
from agent.tools import (
    analyze_bad_debt_and_profit_bridge as profit,
)
from agent.tools import (
    analyze_reloan_attribution as reloan,
)

SEP, OCT, NOV, DEC = ("2026-09", "2026-10", "2026-11", "2026-12")


def strict_json(result):
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


@pytest.mark.parametrize(
    ("query", "key"),
    [
        ("复借率", "reloan_7d_rate"),
        ("FPD7", "fpd7_rate"),
        ("预估终损", "est_final_loss_rate"),
        ("UE", "est_ue_rate"),
    ],
)
def test_lookup_alias(query, key):
    spec = strict_json(lookup_metric_spec(query))
    assert key in {m["metric_key"] for m in spec["matched_metrics"]}
    assert spec["global_rules"]["maturity_coverage_threshold"] == 0.5


def test_lookup_unknown():
    result = strict_json(lookup_metric_spec("指标不存在XYZ"))
    assert result["matched_count"] == 0
    assert result["matched_metrics"] == []
    assert "gmv_usd" in result["available_metric_keys"]


def test_query_cap_and_types():
    result = strict_json(
        run_safe_sql(
            """
        WITH days AS (SELECT DISTINCT grant_date FROM dwd_loan_orders)
        SELECT grant_date, NULL AS missing, 'NaN'::DOUBLE AS nan, [1,NULL] AS nested
        FROM days ORDER BY grant_date;
    """,
            "Calendar",
            max_rows=2,
        )
    )
    assert result["purpose"] == "Calendar"
    assert result["status"] == "OK" and result["as_of_date"] == "2026-12-08"
    assert result["columns"] == ["grant_date", "missing", "nan", "nested"]
    assert result["total_rows"] == 342 and result["truncated"]
    assert len(result["rows"]) == 2
    assert result["rows"][0] == {
        "grant_date": "2026-01-01",
        "missing": None,
        "nan": None,
        "nested": [1, None],
    }
    assert run_safe_sql("SELECT 1", max_rows=0)["status"] == "OK"
    assert run_safe_sql("SELECT 1", max_rows=-1)["status"] == "INVALID_ARGUMENT"


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE dwd_loan_orders",
        "SELECT 1; SELECT 2",
        "",
        "UPDATE t SET x = 2",
        "WITH t AS (SELECT 1) DELETE FROM dwd_loan_orders",
        "COPY t TO 'output'",
    ],
)
def test_blocked_without_connection(query, tmp_path):
    result = strict_json(run_safe_sql(query, db_path=tmp_path / "does-not-exist.db"))
    assert result["status"] == "BLOCKED_UNSAFE_SQL" and result["error"]
    assert result["warnings"] == []


@pytest.mark.parametrize(
    "query",
    ["SELECT FROM", "SELECT * FROM absent_table", "SELECT * FROM read_text('pyproject.toml')"],
)
def test_sql_error(query):
    result = strict_json(run_safe_sql(query))
    assert result["status"] == "SQL_ERROR" and result["error"]
    assert "dwd_loan_orders" in result["schema_hint"]


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("SELECT AVG(COALESCE(fpd7_flag, 0)) FROM dwd_loan_orders", "NULL_COERCED_TO_ZERO"),
        (
            "SELECT SUM(principal_amt) AS gmv FROM dwd_loan_orders WHERE grant_month='2026-12'",
            "MTD_PARTIAL_MONTH",
        ),
        ("SELECT COUNT(*) FROM dwd_loan_orders WHERE channel='C5_PartnerAPI'", "SOURCE_DELAYED"),
        ("SELECT SUM(apply_7d_cnt) FROM dws_reloan_funnel", "MISSING_MATURITY_FILTER"),
    ],
)
def test_query_warning(query, code):
    result = strict_json(run_safe_sql(query))
    assert result["status"] == "OK"
    assert code in {w["code"] for w in result["warnings"]}


def test_deduplication(monkeypatch):
    warning = {"code": "SOURCE_DELAYED", "message": "delay", "severity": "medium"}
    monkeypatch.setattr(tools, "inspect_sql_semantic_warnings", lambda _: [warning])
    monkeypatch.setattr(tools, "inspect_result_guardrails", lambda *_: ("OK", [warning.copy()]))
    assert run_safe_sql("SELECT 1")["warnings"] == [warning]


@pytest.mark.parametrize("expr", ["COUNT(*) AS order_cnt", "COUNT(*) AS n", "AVG(fpd7_flag)", "*"])
def test_empty_product_tenor(expr):
    result = strict_json(
        run_safe_sql(f"""
        SELECT {expr} FROM dwd_loan_orders
        WHERE product_line='P4_Lite' AND tenor_months=6 AND grant_month='2026-11'
    """)
    )
    assert result["status"] == "NO_DENOMINATOR"
    assert any(w["code"] == "NO_DENOMINATOR" for w in result["warnings"])


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ("is_fpd7_mature = TRUE AND grant_date <= DATE '2026-11-01'", "OK"),
        ("grant_month = '2026-11'", "INSUFFICIENT_MATURITY"),
        ("grant_date >= DATE '2026-11-02'", "INSUFFICIENT_MATURITY"),
        ("grant_date = DATE '2026-11-30'", "INSUFFICIENT_MATURITY"),
        ("grant_date BETWEEN DATE '2026-11-01' AND DATE '2026-11-10'", "INSUFFICIENT_MATURITY"),
    ],
)
def test_fpd7_november_cutoff(predicate, expected):
    result = run_safe_sql(f"SELECT AVG(fpd7_flag) AS fpd7 FROM dwd_loan_orders WHERE {predicate}")
    assert result["status"] == expected
    codes = {warning["code"] for warning in result["warnings"]}
    assert ("INSUFFICIENT_MATURITY" in codes) == (expected == "INSUFFICIENT_MATURITY")


def test_sql_immaturity_and_nulls():
    result = strict_json(
        run_safe_sql("""
        SELECT AVG(fpd7_flag) AS fpd7 FROM dwd_loan_orders
        WHERE grant_month = '2026-11' AND is_fpd7_mature
    """)
    )
    assert result["status"] == "INSUFFICIENT_MATURITY"
    assert result["rows"][0]["fpd7"] is not None
    assert build_generic_sql_chart(result) is None
    nulls = strict_json(
        run_safe_sql("""
        SELECT grant_date, fpd7_flag FROM dwd_loan_orders WHERE NOT is_fpd7_mature LIMIT 2
    """)
    )
    assert nulls["status"] == "INSUFFICIENT_MATURITY"
    assert all(r["fpd7_flag"] is None for r in nulls["rows"])


def test_reloan_drivers():
    result = strict_json(reloan(OCT, NOV))
    assert result["status"] == "OK"
    assert result["dimensions"] == ["product_line", "tenor_months"]
    summary = result["funnel_summary"]
    assert summary["base"]["eligible_cnt"] == 8607
    assert summary["compare"]["granted_cnt"] == 4884
    assert summary["delta_pp"]["approval_rate"] == pytest.approx(-7.59, abs=0.01)
    totals = result["decomposition_totals"]
    assert totals["total_delta_pp"] == pytest.approx(-7.40, abs=0.01)
    assert totals["mix_effect_pp"] == pytest.approx(-3.323, abs=0.001)
    assert totals["rate_effect_pp"] == pytest.approx(-4.073, abs=0.001)
    assert abs(totals["reconciliation_diff_pp"]) < 0.02
    slices = result["slices"]
    assert slices == sorted(slices, key=lambda s: s["total_effect_pp"])
    assert sum(s["total_effect_pp"] for s in slices) == pytest.approx(totals["total_delta_pp"])
    rate = min(slices, key=lambda s: s["rate_effect_pp"])
    assert (rate["product_line"], rate["tenor_months"], rate["primary_driver"]) == (
        "P2_Core",
        3,
        "rate",
    )
    assert rate["approval_rate_compare"] < rate["approval_rate_base"] - 0.18
    mix = min(slices, key=lambda s: s["mix_effect_pp"])
    assert (mix["product_line"], mix["primary_driver"]) == ("P3_Growth", "mix")
    assert result["top_negative_drivers"][0] == rate
    assert result["top_positive_drivers"][0] == slices[-1]


@pytest.mark.parametrize("dims", [["channel"], ["channel", "tenor_months", "product_line"]])
def test_custom_dimensions(dims):
    result = strict_json(reloan(OCT, NOV, dims))
    assert result["dimensions"] == dims
    assert abs(result["decomposition_totals"]["reconciliation_diff_pp"]) < 1e-10
    assert all(set(dims) <= s.keys() for s in result["slices"])


@pytest.mark.parametrize(
    "dims", [[], ["channel", "channel"], ["risk_tier"], ["channel; DROP TABLE t"]]
)
def test_invalid_dimensions(dims):
    assert strict_json(reloan(OCT, NOV, dims))["status"] == "INVALID_ARGUMENT"


def test_one_sided_slices_and_exact_threshold(tmp_path):
    path = tmp_path / "fixture.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("""
            CREATE TABLE dws_reloan_funnel AS SELECT * FROM (VALUES
            ('2026-10', 'A', 10, true, 8, 7, 5),
            ('2026-10', 'B', 0, true, 0, 0, 0),
            ('2026-11', 'B', 10, true, 0, 0, 0),
            ('2026-11', 'B', 10, false, NULL, NULL, NULL)
            ) t(eligible_month, channel, eligible_user_cnt, is_7d_mature,
                apply_7d_cnt, approved_7d_cnt, granted_7d_cnt)
        """)
    result = strict_json(reloan(OCT, NOV, ["channel"], path))
    assert result["status"] == "OK"
    assert result["maturity_coverage"][NOV]["coverage"] == 0.5
    assert result["funnel_summary"]["compare"]["eligible_cnt"] == 10
    assert result["funnel_summary"]["delta_pp"]["approval_rate"] is None
    assert result["decomposition_totals"] == {
        "total_delta_pp": -50,
        "mix_effect_pp": -50,
        "rate_effect_pp": 0,
        "reconciliation_diff_pp": 0,
    }
    assert all(s["rate_base"] == s["rate_compare"] for s in result["slices"])


@pytest.mark.parametrize(
    ("fn", "base", "month", "mature", "total", "absent"),
    [
        (reloan, NOV, DEC, 316, 2550, "decomposition_totals"),
        (profit, OCT, NOV, 222, 6602, "profit_bridge"),
        (profit, NOV, DEC, 0, 1821, "monthly_summary"),
    ],
)
def test_immature(fn, base, month, mature, total, absent):
    result = strict_json(fn(base, month))
    assert result["status"] == result["warnings"][0]["code"] == "INSUFFICIENT_MATURITY"
    assert result["maturity_coverage"][month] == {
        "mature": mature,
        "total": total,
        "coverage": mature / total,
    }
    assert absent not in result and len(result["sql_evidence"]) == 1


@pytest.mark.parametrize("fn", [profit, reloan])
def test_absent_month_precedes_immaturity(fn):
    result = strict_json(fn("2025-01", DEC))
    assert result["status"] == "NO_DENOMINATOR"
    assert result["maturity_coverage"]["2025-01"]["coverage"] is None


@pytest.mark.parametrize("include", [True, False])
def test_profit_bridge(include):
    result = strict_json(profit(SEP, OCT, include))
    assert result["status"] == "OK" and result["include_acq_cost"] is include
    summary = result["monthly_summary"]
    a, b = summary["base"], summary["compare"]
    assert b["gmv"] > a["gmv"] and b["net_profit"] < a["net_profit"]
    assert b["est_bad_debt"] == pytest.approx(348711.03, abs=0.01)
    assert a["acq_cost"] == pytest.approx(30394.10 if include else 0)
    assert b["acq_cost"] == pytest.approx(53602.43 if include else 0)
    bridge = result["profit_bridge"]
    effects = ["volume", "yield_and_funding", "bad_debt_rate", "acq_cost"]
    reconciled = bridge["base_net_profit_usd"] + sum(bridge[f"{key}_effect_usd"] for key in effects)
    assert abs(reconciled - bridge["compare_net_profit_usd"]) < 0.05
    assert abs(bridge["reconciliation_diff_usd"]) < 0.05
    assert bridge["acq_cost_effect_usd"] == pytest.approx(-23208.33 if include else 0)
    assert bridge["bad_debt_rate_effect_usd"] == pytest.approx(-95381.85, abs=0.01)
    risk = result["top_worsening_risk_slices"]
    assert len(risk) == 8 and risk == sorted(risk, key=lambda r: -r["est_bad_debt_delta_usd"])
    first = risk[0]
    assert (first["channel"], first["loan_type"], first["tenor_months"]) == (
        "C4_Affiliate",
        "new",
        3,
    )
    assert first["est_bad_debt_delta_usd"] == pytest.approx(
        first["est_bad_debt_compare"] - first["est_bad_debt_base"]
    )


@pytest.mark.parametrize("product", [None, "P2_Core"])
def test_relative_shock(product):
    normal = profit(SEP, OCT, target_product=product)
    shock = strict_json(profit(SEP, OCT, fpd7_shock_pct=0.10, target_product=product))
    a, b = normal["monthly_summary"], shock["monthly_summary"]
    assert a["base"] == b["base"]
    assert b["compare"]["est_bad_debt"] > a["compare"]["est_bad_debt"]
    assert b["compare"]["net_profit"] < a["compare"]["net_profit"]
    assert abs(shock["profit_bridge"]["reconciliation_diff_usd"]) < 0.05
    if product:
        assert all(r["product_line"] == product for r in shock["top_worsening_risk_slices"])
        spend = run_safe_sql(
            "SELECT SUM(ad_spend_usd) AS spend FROM dim_channel_cost WHERE stat_month='2026-10' AND product_line='P2_Core'"
        )
        assert b["compare"]["acq_cost"] == pytest.approx(spend["rows"][0]["spend"])


def test_shock_limits_and_bound_product():
    high = strict_json(profit(SEP, OCT, fpd7_shock_pct=100))
    assert max(r["effective_fpd7_compare"] for r in high["top_worsening_risk_slices"]) == 1
    assert profit(SEP, OCT, fpd7_shock_pct=-1)["monthly_summary"]["compare"]["est_bad_debt"] == 0
    assert profit(SEP, OCT, fpd7_shock_pct=-2)["status"] == "INVALID_ARGUMENT"
    assert profit(SEP, OCT, target_product="' OR TRUE --")["status"] == "NO_DENOMINATOR"


def test_health():
    result = strict_json(check_data_health())
    assert result["as_of_date"] == "2026-12-08"
    (delayed,) = result["delayed_channels"]
    assert (delayed["channel"], delayed["status"], delayed["latest_data_date"]) == (
        "C5_PartnerAPI",
        "DELAYED",
        "2026-12-05",
    )
    assert result["mtd_info"] == {"month": DEC, "elapsed_days": 8, "calendar_days": 31}
    assert result["maturity_cutoffs"] == {
        "fpd7_mature_grant_cutoff": "2026-11-01",
        "reloan_7d_mature_cutoff": "2026-12-01",
    }
    assert len(result["monthly_fpd7_coverage"]) == 12
    assert result["monthly_fpd7_coverage"][-2]["fpd7_maturity_coverage"] == 222 / 6602
    assert {
        (r["product_line"], r["tenor_months"]) for r in result["zero_denominator_combinations"]
    } == {("P4_Lite", 3), ("P4_Lite", 6)}


def test_health_filters():
    result = strict_json(check_data_health(NOV, "C1_Organic"))
    assert result["delayed_channels"] == [] and len(result["pipeline_status"]) == 1
    (row,) = result["monthly_fpd7_coverage"]
    assert row["grant_month"] == NOV and 0 < row["order_cnt"] < 6602


def test_dispatch_omits_optional_nulls():
    args = {"base_month": SEP, "compare_month": OCT, "target_product": None}
    result = execute_tool("analyze_bad_debt_and_profit_bridge", args)
    assert result["status"] == "OK"
    assert "target_product" in args
    health = execute_tool("check_data_health", {"month": None, "channel": "C5_PartnerAPI"})
    assert health["status"] == "OK"
    assert [r["channel"] for r in health["pipeline_status"]] == ["C5_PartnerAPI"]
    # Omitting null must restore non-null Python defaults as well.
    query = execute_tool("run_safe_sql", '{"sql":"SELECT 1", "max_rows":null, "purpose":null}')
    assert query["status"] == "OK" and query["purpose"] == "" and len(query["rows"]) == 1


@pytest.mark.parametrize("args", [{"metric_query": None}, {"metric_query": "UE", "extra": None}])
def test_dispatch_rejects_required_or_unknown_nulls(args):
    assert execute_tool("lookup_metric_spec", args)["status"] == "INVALID_ARGUMENT"


def test_schemas_and_dispatch():
    calls = {
        "lookup_metric_spec": {"metric_query": "UE"},
        "run_safe_sql": {"sql": "SELECT 1"},
        "analyze_reloan_attribution": {"base_month": OCT, "compare_month": NOV},
        "analyze_bad_debt_and_profit_bridge": {"base_month": SEP, "compare_month": OCT},
        "check_data_health": {},
    }
    assert len(strict_json(OPENAI_TOOL_SCHEMAS)) == len(calls)
    for schema in OPENAI_TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn = schema["function"]
        name = fn["name"]
        assert "db_path" not in fn["parameters"]["properties"]
        assert set(fn["parameters"]["required"]) == set(calls[name])
        result = strict_json(execute_tool(name, json.dumps(calls[name])))
        assert result["as_of_date"] == "2026-12-08"
    for name, args in [
        ("unknown", {}),
        ("run_safe_sql", {}),
        ("check_data_health", "{"),
        ("run_safe_sql", {"sql": "SELECT 1", "db_path": "private.db"}),
    ]:
        assert strict_json(execute_tool(name, args))["status"] == "INVALID_ARGUMENT"


def test_charts():
    result = reloan(OCT, NOV)
    funnel = build_reloan_funnel_chart(result)
    bars = build_reloan_attribution_chart(result, 3)
    waterfall = build_profit_bridge_waterfall(profit(SEP, OCT))
    sql = run_safe_sql(
        "SELECT grant_month, SUM(principal_amt) AS gmv FROM dwd_loan_orders GROUP BY 1 ORDER BY 1"
    )
    generic = build_generic_sql_chart(sql, title="Monthly GMV")
    for fig in (funnel, bars, waterfall, generic):
        assert isinstance(fig, go.Figure) and json.loads(fig.to_json())["data"]
    assert len(funnel.data) == 2 and funnel.data[0].type == "funnel"
    assert funnel.data[0].x[-1] == pytest.approx(4781 / 8607)
    assert [t.name for t in bars.data] == ["客群结构效应", "组内转化变化"]
    assert len(bars.data[0].x) == 3
    assert waterfall.data[0].type == "waterfall"
    assert waterfall.data[0].measure == (
        "absolute",
        "relative",
        "relative",
        "relative",
        "relative",
        "total",
    )
    assert generic.layout.title.text == "Monthly GMV" and len(generic.data[0].x) == 12
    assert build_generic_sql_chart(sql, y_col="bad") is None
    assert build_generic_sql_chart(run_safe_sql("SELECT 'text' AS label")) is None
    assert not build_reloan_funnel_chart(reloan(NOV, DEC)).data
    assert not build_profit_bridge_waterfall(profit(OCT, NOV)).data


@pytest.mark.parametrize(
    "invalid", [{"include_acq_cost": "false"}, {"fpd7_shock_pct": True}, {"target_product": 1}]
)
def test_dispatch_rejects_wrong_types(invalid):
    args = {"base_month": SEP, "compare_month": OCT, **invalid}
    result = execute_tool("analyze_bad_debt_and_profit_bridge", args)
    assert strict_json(result)["status"] == "INVALID_ARGUMENT"
