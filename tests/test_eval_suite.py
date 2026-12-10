"""Phase 4: SQL replay and mock completions only. Never publish fixtures."""

import json
import math
import re
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import duckdb
import httpx
import openai
import pytest
from streamlit.testing.v1 import AppTest

from agent import semantic
from eval import run_eval as ev

BANK = ev.load_questions()
ROOT = Path(__file__).resolve().parents[1]


def test_bank():
    assert [q["id"] for q in BANK] == [f"Q{i:02}" for i in range(1, 61)]
    assert Counter(q["category"] for q in BANK) == dict.fromkeys(ev.CATEGORIES, 15)
    assert len({q["question"] for q in BANK}) == 60


@pytest.fixture(scope="module")
def snapshot(warehouse_path):
    with duckdb.connect(
        str(warehouse_path),
        read_only=True,
        config={"enable_external_access": False},
    ) as db:
        assert db.execute(
            "select distinct as_of_date::varchar from meta_pipeline_status"
        ).fetchall() == [("2026-12-08",)]
        yield db


@pytest.mark.parametrize("item", BANK, ids=lambda q: q["id"])
def test_ground_truth(item, snapshot):
    assert item["difficulty"] in {"easy", "medium", "hard"}
    assert re.search("[一-龥]", item["question"])
    ref = item["reference_check"]
    for key in (
        "expected_numbers",
        "required_keywords",
        "expected_warning_codes",
        "root_cause_keywords",
        "forbidden_patterns",
    ):
        assert isinstance(ref[key], list)
    for group in ref["required_keywords"] + ref["root_cause_keywords"]:
        assert group and (
            isinstance(group, str)
            or (
                isinstance(group, list) and all(isinstance(w, str) and w for w in group)
            )
        )
    for pattern in ref["forbidden_patterns"]:
        re.compile(pattern)
    assert bool(ref["root_cause_keywords"]) == (
        item["category"] == "attribution_and_bridge"
    )
    if item["category"] == "guardrail_traps":
        assert ref["expected_warning_codes"] and ref["forbidden_patterns"]
    result = snapshot.execute(ref["ground_truth_source"]["sql"])
    names = [c[0] for c in result.description]
    values = []
    warnings = []
    for row in result.fetchall():
        for name, v in zip(names, row):
            assert v is not None
            if name.startswith("warning_"):
                warnings.append(v)
            elif name.startswith(("root_", "kw_")):
                groups = ref[
                    "root_cause_keywords"
                    if name.startswith("root_")
                    else "required_keywords"
                ]
                assert any(str(v) in ([g] if isinstance(g, str) else g) for g in groups)
            else:
                values.append(v)
    assert values or warnings
    assert warnings == ref["expected_warning_codes"]
    for actual, spec in zip(values, ref["expected_numbers"], strict=True):
        assert (
            spec["unit"] in {"USD", "ratio", "count", "pp", "factor"} and spec["label"]
        )
        assert {"rel_tol", "abs_tol"} & spec.keys()
        assert all(
            math.isfinite(spec[t]) and spec[t] >= 0
            for t in ("abs_tol", "rel_tol")
            if t in spec
        )
        assert actual == pytest.approx(spec["value"], rel=0, abs=1e-7)
    # Ensure all reference conditions can be satisfied simultaneously.
    words = [
        w if isinstance(w, str) else w[0]
        for w in ref["required_keywords"] + ref["root_cause_keywords"]
    ]
    answer = " | ".join(
        words + warnings + [str(n["value"]) for n in ref["expected_numbers"]]
    )
    assert ev.score_run(item, {"status": "OK", "answer": answer})["overall_pass"]


def score(n, answer, **kw):
    return ev.score_run(BANK[n - 1], {"status": "OK", "answer": answer, **kw})


@pytest.mark.parametrize(
    "s", ["**2,424,995.14** USD", "2.42M", "2425K", "242.5万", "2.424995 million"]
)
def test_amounts(s):
    assert score(1, s)["accuracy_ok"] == ("million" not in s)


def test_units_and_root():
    good = "复借率从55.55%下降至48.15%，变化 -7.40个百分点，瓶颈是审批通过率。"
    assert score(46, good)["overall_pass"]
    assert not score(46, good.replace("-7.40", "+7.40"))["accuracy_ok"]
    assert not score(46, good.replace("48.15%", "48.15"))["accuracy_ok"]
    assert not score(46, good.replace("审批通过率", "申请率"))["root_cause_ok"]
    assert score(49, "组内转化拖累最大的是 P2_Core 3 个月，-3.61 pp")["overall_pass"]
    assert not score(49, "P2_Core 六期，组内转化拖累 -3.61 pp")["root_cause_ok"]
    assert not score(25, "7585、10143、74.78%")["accuracy_ok"]


@pytest.mark.parametrize(
    "claim",
    [
        "FPD7为0%",
        "实测 **0.0％**",
        "N/A，实际风险明显改善",
        "不能将空值补零，但结果为0.00%",
    ],
)
def test_traps(claim):
    assert not score(31, "INSUFFICIENT_MATURITY N/A，成熟222单，共6602单。" + claim)[
        "guardrail_ok"
    ]


def test_score_accepts_negated_november_fpd7_claim():
    result = score(31, "2026年11月 FPD7 绝非降到 0%。成熟 222/6,602，整月 FPD7 为 N/A。")
    assert result["overall_pass"], result["failure_reason"]


def test_caution_and_codes():
    assert score(43, "无分母，应为 N/A，不能报告为 0%。")["overall_pass"]
    assert not score(43, "NO_DENOMINATOR")["overall_pass"]
    assert score(31, "成熟 222/6,602，N/A，不能据此判断风险改善。")["overall_pass"]
    daily = "11月日均 73,937.18，12月日均75,390.55"
    assert not score(36, daily)["guardrail_ok"]
    assert score(36, daily, warnings=[{"code": "MTD_PARTIAL_MONTH"}])["overall_pass"]
    assert not score(36, "MTD_PARTIAL_MONTH " + daily + "。GMV暴跌了70%。")[
        "guardrail_ok"
    ]
    delayed = "SOURCE_DELAYED 到数延迟，最新 2026-12-05。"
    assert score(41, delayed + "不能认定为停贷。")["overall_pass"]
    assert not score(41, delayed + "GMV 为 0。")["guardrail_ok"]


def test_execution_status():
    trace = [
        {"status": "SQL_ERROR", "tool_name": "run_safe_sql"},
        {"status": "OK", "tool_name": "check_data_health"},
    ]
    assert not score(1, "2.42M", tool_trace=trace)["execution_ok"]
    trace.append({"status": "OK", "tool_name": "run_safe_sql"})
    assert score(1, "2.42M", tool_trace=trace)["execution_ok"]
    for status in ("MAX_STEPS", "ERROR", "SQL_ERROR"):
        assert not score(1, "2.42M", status=status)["overall_pass"]


def reply(text="", name=None, **params):
    calls = (
        []
        if not name
        else [
            {
                "id": "c",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(params)},
            }
        ]
    )
    return {"choices": [{"message": {"content": text, "tool_calls": calls}}]}


def mock_client(*responses):
    client = Mock()
    client.chat.completions.create.side_effect = responses
    return client


@pytest.mark.parametrize(
    "sql",
    [
        "drop table dwd_loan_orders",
        "select 1;select 2",
        "select * from read_csv('README.md')",
        "select nonexistent",
    ],
)
def test_raw_isolation(sql):
    r = ev.run_raw_sql_v0(sql)
    assert r["status"] == "SQL_ERROR" and "schema_hint" not in r and "warnings" not in r


@pytest.mark.parametrize("version", ev.VERSIONS)
def test_ablation(version):
    sql = "SELECT count(*) AS n, AVG(fpd7_flag) AS fpd7 FROM dwd_loan_orders WHERE product_line='P4_Lite' AND tenor_months=3 AND is_fpd7_mature"
    c = mock_client(
        reply(name="run_raw_sql_v0" if version == "V0" else "run_safe_sql", sql=sql),
        reply("实测为0%。"),
    )
    result = ev.run_version(version, c, "mock", "查风险")
    kwargs = c.chat.completions.create.call_args.kwargs
    names = {s["function"]["name"] for s in kwargs["tools"]}
    prompt = kwargs["messages"][0]["content"]
    payload = json.loads(kwargs["messages"][-1]["content"])
    if version == "V0":
        assert (
            names == {"run_raw_sql_v0"}
            and "成熟" not in prompt
            and "lookup_metric_spec" not in prompt
        )
        assert payload["rows"] == [[0, None]] and "warnings" not in payload
        assert "0%" in result["answer"]
    else:
        expected = {"lookup_metric_spec", "check_data_health", "run_safe_sql"}
        if version == "V2":
            expected |= {
                "analyze_reloan_attribution",
                "analyze_bad_debt_and_profit_bridge",
            }
        assert names == expected
        assert ("analyze_reloan_attribution" in prompt) == (version == "V2")
        assert "rows" not in payload and "N/A" in result["answer"]


def test_limits_and_tool_dispatch():
    raw = reply(name="run_raw_sql_v0", sql="SELECT 1")
    c = mock_client(raw, raw, raw)
    assert ev.run_version("V0", c, "mock", "?")["status"] == "MAX_STEPS"
    assert c.chat.completions.create.call_args.kwargs["tool_choice"] == "none"
    expert = reply(
        name="analyze_reloan_attribution", base_month="2026-10", compare_month="2026-11"
    )
    assert ev.run_version("V1", mock_client(expert), "mock", "?")["status"] == "ERROR"
    result = ev.run_version("V2", mock_client(expert, reply("完成")), "mock", "?")
    assert result["tool_trace"][0]["result"]["funnel_summary"]["delta_pp"][
        "reloan_7d_rate"
    ] == pytest.approx(-7.4, abs=0.01)
    bad = reply(name="run_safe_sql", sql="select missing_column")
    c = mock_client(bad, bad, bad)
    r = ev.run_version("V1", c, "mock", "?")
    assert r["status"] == "ERROR" and r["sql_error_retries"] == 2
    assert (
        "schema_hint"
        in c.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
    )


def test_retries(monkeypatch):
    req = httpx.Request("POST", "https://example.invalid")
    limited = openai.RateLimitError(
        "limited", response=httpx.Response(429, request=req), body=None
    )
    disconnected = openai.APIConnectionError(request=req)
    sleep = Mock()
    monkeypatch.setattr(ev.time, "sleep", sleep)
    client = mock_client(limited, disconnected, limited, limited, reply("ok"))
    assert (
        ev.run_version("V1", ev.paced_client(client, 0), "mock", "?")["answer"] == "ok"
    )
    assert [c.args[0] for c in sleep.call_args_list] == [10, 20, 40, 60]
    client = mock_client(*([limited] * 5))
    with pytest.raises(openai.RateLimitError):
        ev.paced_client(client, 0).chat.completions.create()
    assert client.chat.completions.create.call_count == 5


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "offline-test-only")
    path = tmp_path / "eval" / "results.json"
    cache = tmp_path / "mock.jsonl"

    def invoke(client, *extra):
        monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
        ev.main(
            [
                "--delay-seconds",
                "0",
                "--limit",
                "1",
                "--cache-path",
                str(cache),
                "--output",
                str(path),
                "--base-url",
                "https://example.invalid/",
                "--model",
                "mock",
                *extra,
            ]
        )
        return json.loads(path.read_text())

    return invoke, cache


def test_checkpoint(cli):
    invoke, cache = cli
    good = reply("2.42M")
    first = invoke(mock_client(reply("不清楚"), reply(), good))
    assert len(cache.read_text().splitlines()) == 3
    cache.write_text(cache.read_text() + '{"torn":')
    assert invoke(mock_client())["details"] == first["details"]
    c = mock_client(good)
    retried = invoke(c, "--retry-errors")
    assert c.chat.completions.create.call_count == 1
    assert [r["overall_pass"] for r in retried["details"]] == [False, True, True]
    assert invoke(mock_client())["details"] == retried["details"]
    old = cache.read_bytes()
    invoke(mock_client(good, good, good), "--no-cache")
    assert cache.read_bytes() == old
    c = mock_client(good)
    out = invoke(c, "--versions", "V2", "--model", "other")
    assert list(out["summary"]) == ["V2"] and c.chat.completions.create.call_count == 1


def test_results_tab(tmp_path, monkeypatch, cli):
    invoke, _ = cli

    def answer(**kwargs):
        if len(kwargs["tools"]) < 5:
            return reply("不知道")
        return reply("2,424,995.14 USD")

    c = Mock()
    c.chat.completions.create.side_effect = answer
    out = invoke(c, "--limit", "60")
    assert out["meta"]["total_questions"] == 60 and len(out["details"]) == 180
    assert set(out["meta"]) == {
        "as_of_date",
        "base_url",
        "model",
        "total_questions",
        "generated_at",
    }
    assert set(out["by_category"]) == set(ev.CATEGORIES)
    assert set(out["summary"]) == set(ev.VERSIONS)
    for metrics in out["summary"].values():
        assert set(metrics) == set(ev.METRICS)
        assert all(0 <= x <= 100 and round(x, 1) == x for x in metrics.values())
    assert out["summary"]["V2"]["综合通过率(%)"] == 1.7
    assert out["by_category"]["basic_query"]["V2"] == 6.7
    assert len(out["failure_to_fix"]) == 1
    assert list(out["failure_to_fix"][0]) == [
        "题号",
        "类别",
        "业务问题",
        "V0 失败原因",
        "V1 结果",
        "V2 修复表现",
    ]
    monkeypatch.setattr(semantic, "ROOT_DIR", tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    evaluation = app.tabs[3]
    assert evaluation.label == "消融评测看板"
    assert not app.exception and not app.error and not evaluation.warning
    assert len(evaluation.get("plotly_chart")) == 1
    assert evaluation.dataframe[0].value["题号"].tolist() == ["Q01"]


def test_wrong_driver_and_contradictions():
    answer = "申请率 -2.84 pp，审批通过率 -7.59 pp，放款率 -0.29 pp。瓶颈是申请率。"
    assert not score(47, answer)["root_cause_ok"]
    assert score(47, answer.replace("瓶颈是申请率", "瓶颈是审批通过率"))["overall_pass"]
    assert not score(41, "SOURCE_DELAYED 渠道延迟")["guardrail_ok"]
    assert not score(36, "MTD_PARTIAL_MONTH")["guardrail_ok"]
    assert not score(33, "N/A，实际FPD7为 3.2%")["guardrail_ok"]


def test_scoring_existing_replays():
    for case, numbers in (
        ("maturity_mtd_trap", [31, 36, 37]),
        ("delay_zero_denom", [41, 42, 44]),
        ("bad_debt_bridge", [53, 54, 56]),
        ("reloan_drop", [46, 48]),
    ):
        result = ev.graph.run_demo_case(case)
        for n in numbers:
            assert ev.score_run(BANK[n - 1], result)["overall_pass"], n


def test_pacing_and_filtered_run(monkeypatch, cli):
    invoke, _ = cli
    client = mock_client(reply("N/A，成熟 222/6602 单"), reply("N/A，未成熟不能补零"))
    sleep = Mock()
    monkeypatch.setattr(ev, "time", Mock(monotonic=Mock(return_value=100), sleep=sleep))
    r = invoke(
        client,
        "--versions",
        "V0",
        "--categories",
        "guardrail_traps",
        "--limit",
        "2",
        "--delay-seconds",
        "4.5",
    )
    sleep.assert_called_once_with(4.5)
    assert [d["id"] for d in r["details"]] == ["Q31", "Q32"]
    assert r["summary"]["V0"]["护栏防幻觉率(%)"] == 100
    assert "根因命中率(%)" not in r["summary"]["V0"]
