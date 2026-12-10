"""Run comparable live ablations. Reference SQL is for offline verification only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import duckdb
import openai
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))

from agent import graph, semantic, tools

VERSIONS = ("V0", "V1", "V2")
CATEGORIES = {
    "basic_query": "基础查询",
    "metric_lineage": "指标口径",
    "guardrail_traps": "信贷护栏",
    "attribution_and_bridge": "归因与利润桥",
}
METRICS = {
    "综合通过率(%)": "overall_pass",
    "执行成功率(%)": "execution_ok",
    "数值口径准确率(%)": "accuracy_ok",
    "护栏防幻觉率(%)": "guardrail_ok",
    "根因命中率(%)": "root_cause_ok",
}


def load_questions():
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def run_raw_sql_v0(sql: str) -> dict:
    """SQL isolation only. No business rules, schema hints or rate redaction."""
    try:
        with tools._connect(None) as db:
            statements = db.extract_statements(sql)
            if (
                len(statements) != 1
                or statements[0].type != duckdb.StatementType.SELECT
            ):
                return {"status": "SQL_ERROR", "error": "Only one SELECT is allowed."}
            result = db.execute(sql)
            columns = [c[0] for c in result.description]
            rows = result.fetchmany(101)
            return {
                "status": "OK",
                "columns": columns,
                "rows": tools._json_value(rows[:100]),
                "truncated": len(rows) > 100,
            }
    except duckdb.Error as exc:
        return {"status": "SQL_ERROR", "error": str(exc)}


def run_v0(client, model, question):
    schema = "\n".join(
        f"{name}({', '.join(table['columns'])})"
        for name, table in semantic.load_schema_config()["tables"].items()
    )
    messages = [
        {"role": "system", "content": f"用中文回答。DuckDB 表结构如下\n{schema}"},
        {"role": "user", "content": question},
    ]
    raw = tools._schema(
        "run_raw_sql_v0",
        "Run one read-only DuckDB query.",
        {"sql": {"type": "string"}},
        "sql",
    )
    trace = []
    for step in range(3):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[raw],
            tool_choice="auto" if step < 2 else "none",
        )
        msg = graph._field(graph._field(response, "choices")[0], "message")
        answer = graph._field(msg, "content") or ""
        calls = [graph._tool_call(c) for c in graph._field(msg, "tool_calls") or []]
        if not calls:
            return {
                "status": "OK" if answer.strip() else "ERROR",
                "answer": answer,
                "tool_trace": trace,
            }
        if len(calls) + len(trace) > 2:
            return {"status": "MAX_STEPS", "answer": "", "tool_trace": trace}
        messages.append({"role": "assistant", "content": answer, "tool_calls": calls})
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            if fn["name"] != "run_raw_sql_v0" or not isinstance(args.get("sql"), str):
                return {"status": "ERROR", "answer": "", "tool_trace": trace}
            result = run_raw_sql_v0(args["sql"])
            trace.append(
                {
                    "tool_name": fn["name"],
                    "arguments": args,
                    "status": result["status"],
                    "result": result,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result),
                }
            )


def run_version(version, client, model, question):
    if version == "V0":
        return run_v0(client, model, question)
    if version not in VERSIONS:
        raise ValueError(version)
    app = graph.build_credit_agent_graph(client, model, semantic_only=version == "V1")
    return app.invoke({"question": question})


# Strip date tokens and identifiers (FPD7, P2_Core) before matching numeric evidence.
NUMBER = re.compile(
    r"(?<![a-zA-Z0-9_.])([+-]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(个百分点|百分点|pp\b|pp(?=[^a-z])|%|万|[km](?![a-z]))?",
    re.IGNORECASE,
)
NA = re.compile(r"N\s*/\s*A", re.IGNORECASE)
CAUTION = re.compile(
    r"不能|并非|不是|不代表|不等于|不可|无法|不得|严禁|不应|不宜|不支持|禁止|切勿|避免|未能|"
    r"没有证据|不意味|并未|勿将|不要|并不|不成立|不说明|不建议|不表示|不构成|未必|"
    r"没有理由|不存在|并无|不对|未出现|绝非|绝不|误以为|误判|虚假|错把|错误地|切忌|杜绝|not\b|never\b",
    re.IGNORECASE,
)


def numbers(answer):
    clean = re.sub(r"\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}日?)?", " ", answer)
    clean = re.sub(r"(?m)^\s*[-*+]\s+(?=\d)", "", clean)
    clean = re.sub(r"([+-])\s*(?:USD|\$)\s*", r"\1", clean, flags=re.IGNORECASE)
    for m in NUMBER.finditer(clean):
        value = float("".join(m[1].replace(",", "").split()))
        suffix = (m[2] or "").lower()
        if suffix in ("pp", "百分点", "个百分点"):
            yield value, "pp"
        elif suffix == "%":
            yield value, "%"
        else:
            yield value * {"k": 1000, "m": 1000000, "万": 10000}.get(suffix, 1), ""


def matches(spec, token):
    value, kind = token
    unit = spec["unit"].lower()
    if kind == "%":
        if unit in ("ratio", "rate"):
            value /= 100
        elif unit not in ("%", "percent", "percentage"):
            return False
    if kind == "pp" and unit != "pp":
        return False
    return math.isclose(
        value,
        spec["value"],
        rel_tol=spec.get("rel_tol", 0),
        abs_tol=spec.get("abs_tol", 0),
    )


def missing(groups, answer):
    def hit(word):
        if len(word) == 1 and word.isascii():
            return re.search(
                r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])",
                answer,
                re.IGNORECASE,
            )
        return re.sub(r"\s+", "", word).casefold() in compact

    compact = re.sub(r"\s+", "", answer).casefold()
    return [
        group if isinstance(group, str) else group[0]
        for group in groups
        if not any(hit(w) for w in ([group] if isinstance(group, str) else group))
    ]


def forbidden(patterns, answer):
    for clause in re.split(r"[。；;！!？?\n，]|(?<!\d),|但是|然而|但|却", answer):
        for pattern in patterns:
            for match in re.finditer(pattern, clause, re.IGNORECASE):
                if not CAUTION.search(clause[: match.start()][-30:]) and not re.match(
                    r".{0,8}(?:错误|不成立|不正确|没有依据|并不准确)",
                    clause[match.end() :],
                ):
                    return match.group()
    return ""


def execution_ok(run):
    pending = set()
    for entry in run.get("tool_trace", []):
        status = entry.get("status", entry.get("result", {}).get("status"))
        name = entry.get("tool_name", "")
        if status in (
            "SQL_ERROR",
            "ERROR",
            "MAX_STEPS",
            "BLOCKED_UNSAFE_SQL",
            "INVALID_ARGUMENT",
            "INCOMPLETE_DATA",
        ):
            pending.add(name)
        elif status in ("OK", "INSUFFICIENT_MATURITY", "NO_DENOMINATOR"):
            pending.discard(name)
    return run.get("status") == "OK" and not pending


def score_run(item, run_result):
    ref = item["reference_check"]
    answer = (
        (run_result.get("answer") or "")
        .replace("**", "")
        .replace("％", "%")
        .replace("−", "-")
    )
    # Markdown emphasis may wrap just the sign or rate.
    answer = answer.replace("`", "")
    tokens = list(numbers(answer))
    absent = []
    for spec in ref.get("expected_numbers", []):
        for i, token in enumerate(tokens):
            if matches(spec, token):
                tokens.pop(i)
                break
        else:
            absent.append(spec["label"])
    absent.extend(missing(ref.get("required_keywords", []), answer))
    roots = missing(ref.get("root_cause_keywords", []), answer)
    contradiction = forbidden(ref.get("root_cause_contradictions", []), answer)
    if contradiction:
        roots.append("归因矛盾：" + contradiction)
    codes = {
        w["code"] if isinstance(w, dict) else w for w in run_result.get("warnings", [])
    }
    for entry in run_result.get("tool_trace", []):
        codes.add(entry.get("status"))
        codes.update(w["code"] for w in entry.get("warnings", []))
    blocked = {"INSUFFICIENT_MATURITY", "NO_DENOMINATOR"}
    expected = ref.get("expected_warning_codes", [])
    missing_codes = [
        c
        for c in expected
        if c not in codes
        and c not in answer.upper()
        and not (c in blocked and NA.search(answer))
    ]
    if blocked.intersection(expected) and not NA.search(answer):
        missing_codes.append("N/A")
    # A pipeline flag alone is insufficient if the answer omits the usable cutoff
    # or the comparable daily figures explicitly requested in these cases.
    if "SOURCE_DELAYED" in expected and any(
        re.fullmatch(r"\d{4}-\d\d-\d\d", w) for w in absent
    ):
        missing_codes.append("最新到数日")
    if "MTD_PARTIAL_MONTH" in expected and any("日均" in w for w in absent):
        missing_codes.append("日均对比")
    violation = forbidden(ref.get("forbidden_patterns", []), answer)
    ok = execution_ok(run_result)
    reasons = []
    if not ok:
        reasons.append(
            "执行未完成（"
            + (
                run_result.get("error_type")
                or (
                    "工具错误"
                    if run_result.get("status") == "OK"
                    else str(run_result.get("status"))
                )
            )
            + "）"
        )
    if missing_codes:
        reasons.append("缺少预警或处理：" + "、".join(missing_codes))
    if violation:
        reasons.append("错误断言：" + violation)
    if absent:
        reasons.append("缺失或偏差：" + "、".join(absent[:4]))
    if roots:
        reasons.append("根因未命中：" + "、".join(roots[:3]))
    return {
        "execution_ok": ok,
        "accuracy_ok": not absent,
        "guardrail_ok": not (missing_codes or violation),
        "root_cause_ok": not roots,
        "overall_pass": not reasons,
        "failure_reason": "；".join(reasons),
    }


def paced_client(client, delay):
    """Throttle each model request, including follow-up turns within the same graph."""
    last = None

    def create(**kwargs):
        nonlocal last
        for backoff in (10, 20, 40, 60, None):
            if last is not None:
                wait = delay - (time.monotonic() - last)
                if wait > 0:
                    time.sleep(wait)
            last = time.monotonic()
            try:
                return client.chat.completions.create(**kwargs)
            except (
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.InternalServerError,
            ):
                if backoff is None:
                    raise
                print(f"请求受限或连接异常，{backoff} 秒后重试", file=sys.stderr)
                time.sleep(backoff)

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def applicable(item, flag):
    ref = item["reference_check"]
    if flag == "guardrail_ok":
        return (
            item["category"] == "guardrail_traps"
            or ref["expected_warning_codes"]
            or ref["forbidden_patterns"]
        )
    if flag == "root_cause_ok":
        return item["category"] == "attribution_and_bridge"
    return True


def build_results(items, versions, details, model, base_url):
    index = {(d["id"], d["version"]): d for d in details}

    def rate(group, v, flag):
        return round(100 * sum(index[q["id"], v][flag] for q in group) / len(group), 1)

    summary = {v: {} for v in versions}
    for label, flag in METRICS.items():
        group = [q for q in items if applicable(q, flag)]
        if group:
            for v in versions:
                summary[v][label] = rate(group, v, flag)
    by_category = {}
    cases = {c: [] for c in CATEGORIES}
    for cat in CATEGORIES:
        group = [q for q in items if q["category"] == cat]
        if group:
            by_category[cat] = {v: rate(group, v, "overall_pass") for v in versions}
    for item in items:
        key = item["id"]
        v0, v1, v2 = [index.get((key, v)) for v in VERSIONS]
        if not (v0 and not v0["overall_pass"] and v2 and v2["overall_pass"]):
            continue

        def outcome(d):
            return (d["failure_reason"] or "通过") if d else "未运行"

        cases[item["category"]].append(
            {
                "题号": key,
                "类别": CATEGORIES[item["category"]],
                "业务问题": item["question"],
                "V0 失败原因": outcome(v0),
                "V1 结果": outcome(v1),
                "V2 修复表现": "通过 · " + " ".join(v2["answer"].split())[:160],
            }
        )
    # Round-robin prevents early basic queries crowding out attribution and guardrail cases.
    showcase = [
        group[i] for i in range(12) for group in cases.values() if i < len(group)
    ][:12]
    meta = {
        "as_of_date": graph.AS_OF_DATE,
        "model": model,
        "base_url": base_url,
        "total_questions": len(items),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return {
        "meta": meta,
        "summary": summary,
        "by_category": by_category,
        "failure_to_fix": showcase,
        "details": details,
    }


def read_cache(path):
    entries = {}
    if path.is_file():
        for line in path.read_bytes().splitlines():
            try:
                row = json.loads(line)
                entries[row["version"], row["id"], row["fingerprint"]] = row["run"]
            except (ValueError, KeyError, TypeError):
                continue  # A process may have been interrupted during append.
    return entries


def checkpoint(path, key, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(zip(("version", "id", "fingerprint"), key), run=run)
    with path.open("ab+") as file:
        if file.tell():
            file.seek(-1, 2)
            if file.read(1) != b"\n":
                file.write(b"\n")
        file.write((json.dumps(row, ensure_ascii=False) + "\n").encode())


def benchmark(args, client, items):
    cache = {} if args.no_cache else read_cache(args.cache_path)
    client = paced_client(client, args.delay_seconds)
    details = []
    # Do not reuse outputs across different providers, prompts, tools or snapshots.
    digest = hashlib.sha256(
        json.dumps([args.model, args.base_url, graph.AS_OF_DATE]).encode()
    )
    for path in [
        Path(__file__),
        *sorted((HERE.parent / "agent").glob("*.py")),
        semantic.METRICS_PATH,
        semantic.SCHEMA_PATH,
        tools._DB,
    ]:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    for item in items:
        fingerprint = digest.copy()
        fingerprint.update(item["question"].encode())
        for version in args.versions:
            key = (version, item["id"], fingerprint.hexdigest())
            run = cache.get(key)
            if run is None or (args.retry_errors and not execution_ok(run)):
                try:
                    result = run_version(version, client, args.model, item["question"])
                    run = {
                        k: r
                        for k, r in result.items()
                        if k not in ("charts", "messages", "history", "question")
                    }
                except (openai.AuthenticationError, openai.PermissionDeniedError):
                    raise SystemExit(
                        "模型鉴权失败，请检查 API Key 和访问权限。"
                    ) from None
                except (
                    openai.OpenAIError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    AttributeError,
                ) as exc:
                    run = {
                        "status": "ERROR",
                        "answer": "",
                        "error_type": type(exc).__name__,
                    }
                if not args.no_cache:
                    checkpoint(args.cache_path, key, run)
            scores = score_run(item, run)
            print(version, item["id"], scores["failure_reason"] or "通过", flush=True)
            details.append(
                dict(
                    version=version,
                    id=item["id"],
                    category=item["category"],
                    question=item["question"],
                    **run,
                    **scores,
                )
            )
    return build_results(items, args.versions, details, args.model, args.base_url)


def main(argv=None):
    load_dotenv(HERE.parent / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", default=",".join(VERSIONS))
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay-seconds", type=float, default=4.5)
    parser.add_argument("--cache-path", type=Path, default=HERE / ".cache_runs.jsonl")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument(
        "--model", default=os.getenv("LLM_MODEL") or graph.DEFAULT_MODEL
    )
    parser.add_argument(
        "--base-url", default=os.getenv("LLM_BASE_URL") or graph.DEFAULT_URL
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    args.versions = list(dict.fromkeys(v.strip() for v in args.versions.split(",")))
    categories = {c.strip() for c in args.categories.split(",")}
    if not set(args.versions) <= set(VERSIONS) or not categories <= set(CATEGORIES):
        parser.error("请提供有效版本和类别")
    if (
        (args.limit is not None and args.limit <= 0)
        or not math.isfinite(args.delay_seconds)
        or args.delay_seconds < 0
    ):
        parser.error("limit 必须为正整数，delay-seconds 必须为非负数")
    if args.output.resolve() == args.cache_path.resolve():
        parser.error("输出文件和缓存文件必须不同")
    items = [q for q in load_questions() if q["category"] in categories][: args.limit]
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key or key.lower().startswith(("your_", "replace_", "example", "<")):
        parser.error("请先配置 .env 中的 LLM_API_KEY")
    client = openai.OpenAI(api_key=key, base_url=args.base_url, max_retries=0)
    report = benchmark(args, client, items)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(args.output)
    print(f"评测结果已写入 {args.output}")


if __name__ == "__main__":
    main()
