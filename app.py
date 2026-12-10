"""NovaCredit workbench. Start with uv run streamlit run app.py."""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agent import semantic, tools
from agent.graph import (
    AS_OF_DATE,
    DEFAULT_MODEL,
    DEFAULT_URL,
    DEMO_CASES,
    export_markdown_report,
    run_agent_live,
    run_demo_case,
)
from data import generate_data

TITLE = "NovaCredit 信贷数据分析与异动归因 Agent"
OFFLINE = "离线演示模式（0 成本 · 真实数仓计算）"
LIVE = "实时 Agent 模式（Google AI Studio / OpenAI 兼容）"
COLORS = ["#94A3B8", "#3056A0", "#00877A"]
WARNING_LABELS = {
    "INSUFFICIENT_MATURITY": "成熟样本不足，暂不报告整月指标。",
    "MTD_PARTIAL_MONTH": "当月尚未结束，跨月比较请使用日均或相同天数。",
    "NO_DENOMINATOR": "没有可用分母，相关比率显示为 N/A。",
    "NULL_VALUES_PRESENT": "结果包含空值，已保留缺失状态。",
    "NULL_COERCED_TO_ZERO": "查询将缺失值转成了零，相关比率不可用。",
    "MISSING_MATURITY_FILTER": "查询缺少成熟期筛选，需修正后再比较。",
}
PAGE_STYLE = """<style>
.block-container {max-width: 1480px; padding-top: 3.25rem;}
[data-testid="stMetricValue"] {font-size:clamp(1rem, 1.55vw, 1.6rem);font-variant-numeric:tabular-nums}
[data-testid="stSidebar"] h2 {letter-spacing:-.05em}
[data-testid="stChatMessage"] {padding:1.2rem;border-radius:1rem}
[data-testid="stTabs"] button[role="tab"] {padding-inline:.6rem}
@media(min-width: 850px) {
  .st-key-reloan_drop button, .st-key-bad_debt_bridge button,
  .st-key-maturity_mtd_trap button, .st-key-delay_zero_denom button {
    min-height: 4.5rem;
    padding: .75rem 1rem;
    text-align: left;
    line-height: 1.45;
    justify-content: flex-start;
    & > div {justify-content: inherit;}
  }
}
</style>"""


@st.cache_resource(show_spinner="正在准备合成数仓…", validate=Path.is_file)
def ensure_warehouse_ready(db_path: Path | None = None) -> Path:
    """Return the warehouse path, generating the snapshot on first use."""
    path = generate_data.DB_PATH if db_path is None else db_path
    if not path.is_file():
        generate_data.main(path)
    return path


def _get_setting(name: str, default: str = "") -> str:
    if value := os.getenv(name):
        return value
    try:
        value = st.secrets.get(name)
    except Exception:
        # Even .get() can raise when Streamlit has no secrets store.
        return default
    return value if isinstance(value, str) and value else default


def sidebar():
    with st.sidebar:
        st.header("NovaCredit")
        st.caption("信贷数据分析与异动归因 Agent")
        st.markdown(":blue-badge[LangGraph] :green-badge[DuckDB] :violet-badge[Credit Guardrails]")
        st.divider()
        st.caption(f"数仓快照　AS_OF_DATE = {AS_OF_DATE}")
        live = st.radio("运行模式", [OFFLINE, LIVE]) == LIVE
        config = {}
        if live:
            server_key = _get_setting("LLM_API_KEY").strip()
            if server_key.lower().startswith(("your_", "replace_", "example", "<")):
                server_key = ""
            user_key = st.text_input(
                "API Key", type="password", placeholder="留空使用已配置的密钥" if server_key else None
            ).strip()
            config["api_key"] = user_key or server_key
            base_url = _get_setting("LLM_BASE_URL", DEFAULT_URL)
            if server_key and not user_key:
                st.text_input("Base URL", base_url, disabled=True, key="server_base_url")
                config["base_url"] = base_url
            else:
                config["base_url"] = st.text_input("Base URL", base_url)
            config["model"] = st.text_input("Model", _get_setting("LLM_MODEL", DEFAULT_MODEL))
            st.caption("实时模式会将问题、当前实时对话和工具结果发送至所选模型服务。")
        if st.button("清空对话", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.pop("runs", None)
        st.divider()
        st.caption("所有金额以 USD 计。风险与转化指标仅使用已满足观察期的样本。")
        return live, config


def render_run(run, index):
    with st.chat_message("user"):
        st.write(run["question"])
    with st.chat_message("assistant"):
        if run["status"] != "OK":
            st.error(run["answer"])
        else:
            st.markdown(
                f":green-badge[诊断完成]　{run['as_of_date']} · {len(run['tool_trace'])} 次工具调用"
            )
        for w in run["warnings"]:
            show = st.info if w["code"] == "MTD_PARTIAL_MONTH" else st.warning
            show(f"**{w['code']}**　{WARNING_LABELS.get(w['code'], w['message'])}")
        if not run["tool_trace"]:
            if run["status"] == "OK":
                st.markdown(run["answer"])
        else:
            with st.expander("🔍 排查步骤与工具调用链路"):
                for step in run["tool_trace"]:
                    st.markdown(f"**{step['step']:02}**　`{step['tool_name']}`　**{step['status']}**")
                    st.json(step["arguments"])
                    if step["result"].get("error"):
                        st.code(step["result"]["error"], language="text")
                    for w in step["warnings"]:
                        st.caption(f"{w['code']} · {w['message']}")
            for i, chart in enumerate(run["charts"]):
                fig = go.Figure(chart["figure"])
                fig.update_layout(title_text=chart["title"], height=400)
                st.plotly_chart(fig, width="stretch", key=f"chart_{index}_{i}", theme=None)
            if run["status"] == "OK":
                st.markdown(run["answer"])
            with st.expander("🧾 可审计证据链（SQL & 观察期口径）"):
                st.caption(f"AS_OF_DATE = {run['as_of_date']}")
                for note in run["cutoff_notes"]:
                    st.write(note)
                for i, item in enumerate(run["sql_evidence"], 1):
                    st.markdown(f"**SQL {i}**　步骤 {item['step']} · {item['status']}")
                    st.code(item["sql"], language="sql")
                    if item["parameters"]:
                        st.caption("绑定参数")
                        st.json(item["parameters"])
                if not run["sql_evidence"]:
                    st.caption("本轮未执行 SQL。")
        st.download_button(
            "下载诊断报告",
            export_markdown_report(run),
            file_name=f"NovaCredit-{AS_OF_DATE}-{index + 1}.md",
            mime="text/markdown",
            key=f"report_{index}",
            icon=":material/download:",
            on_click="ignore",
        )


def workbench(live, config):
    # Keep offline replays out of the context sent to an external model.
    runs = st.session_state.setdefault("runs", {}).setdefault(live, [])
    st.subheader("选择一个业务问题")
    selected = None
    icons = ["filter_alt", "waterfall_chart", "calendar_month", "sync_problem"]
    case_columns = st.columns(2) + st.columns(2)
    for i, (case, column) in enumerate(zip(DEMO_CASES, case_columns)):
        with column.container(border=True):
            st.caption(f"0{i + 1}　/　{case['title']}")
            if st.button(
                case["question"], key=case["id"], icon=f":material/{icons[i]}:", width="stretch"
            ):
                selected = case
    if not live:
        st.info(
            "四个预设案例 100% 离线运行，直接查询本地 DuckDB，不调用模型。"
            "自由提问请切换至实时 Agent 模式，填写 Google AI Studio 免费 API Key。"
        )
    conversation = st.container()
    prompt = st.chat_input(
        "输入业务问题，或追问上次诊断…" if live else "自由提问需切换至实时 Agent 模式", disabled=not live
    )
    if selected or (live and prompt):
        question = selected["question"] if selected else prompt
        with st.spinner("正在检查口径并查询数仓…"):
            if live:
                history = []
                for prior in runs:
                    if prior["status"] == "OK":
                        history.extend(
                            [
                                {"role": "user", "content": prior["question"]},
                                {"role": "assistant", "content": prior["answer"]},
                            ]
                        )
                result = run_agent_live(question, history=history, **config)
            else:
                result = run_demo_case(selected["id"])
            runs.append(result)
    with conversation:
        for index, run in enumerate(runs):
            render_run(run, index)


def registry(metrics):
    st.subheader("信贷指标字典")
    search = (
        st.text_input("搜索指标", placeholder="输入指标名、别名或字段，如 FPD7、复借率、GMV")
        .strip()
        .casefold()
    )
    found = False
    for key, spec in metrics.items():
        if (
            search
            not in " ".join(
                [key, spec["display_name"], *spec["aliases"], spec["sql_formula"]]
            ).casefold()
        ):
            continue
        found = True
        with st.expander(f"{spec['display_name']}　·　{key}", expanded=bool(search)):
            st.caption(f"{spec['table']}　·　{spec['unit']}　·　别名 {' / '.join(spec['aliases'])}")
            st.code(spec["sql_formula"], language="sql")
            window = f"{spec['maturity_window_days']} 天" if spec.get("maturity_required") else "不限"
            st.write(f"观察期　{window}　｜　必要筛选　{spec.get('required_filter', '未单独指定')}")
            for tip in spec.get("pitfalls", []):
                st.markdown(f"- {tip}")
            if spec.get("mtd_rule"):
                st.info(spec["mtd_rule"])
    if not found:
        st.caption("未找到匹配指标，请尝试其他名称或别名。")


def health_panel():
    health = tools.check_data_health()
    cfg = semantic.load_metrics_config()
    threshold = cfg["global_rules"]["maturity_coverage_threshold"]
    cutoffs, mtd = health["maturity_cutoffs"], health["mtd_info"]
    cards = [
        ("AS_OF_DATE", health["as_of_date"]),
        ("延迟渠道数", len(health["delayed_channels"])),
        ("FPD7 成熟截止日", cutoffs["fpd7_mature_grant_cutoff"]),
        ("复借 7 日成熟截止日", cutoffs["reloan_7d_mature_cutoff"]),
        (f"{mtd['month'][-2:]} 月 MTD 进度", f"{mtd['elapsed_days']} / {mtd['calendar_days']} 天"),
    ]
    for col, (label, value) in zip(st.columns(len(cards)), cards):
        col.metric(label, value, border=True)
    st.subheader("渠道到数情况")
    st.caption("meta_pipeline_status · 缺失日期保留为空，待渠道补数后复核。")
    pipeline = pd.DataFrame(health["pipeline_status"])
    styled = pipeline.style.map(
        lambda status: (
            "background-color:#FCE7CD;color:#88420B;font-weight:bold" if status == "DELAYED" else ""
        ),
        subset=["status"],
    )
    st.dataframe(styled, hide_index=True, width="stretch")
    st.subheader("月度 FPD7 成熟覆盖率")
    coverage = pd.DataFrame(health["monthly_fpd7_coverage"])
    values = coverage["fpd7_maturity_coverage"]
    fig = go.Figure(
        go.Bar(
            x=coverage["grant_month"].tolist(),
            y=values.tolist(),
            marker_color=["#D48839" if v < threshold else COLORS[2] for v in values],
            texttemplate="%{y:.1%}",
            textposition="outside",
            hovertemplate="%{x} · %{y:.2%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#B44F40",
        annotation_text=f"最低覆盖率 {threshold:.0%}",
    )
    fig.update_layout(
        height=315,
        margin={"t": 16, "b": 24},
        xaxis_type="category",
        yaxis={"range": [0, 1.16], "tickformat": ".0%"},
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        coverage,
        hide_index=True,
        width="stretch",
        column_config={
            "grant_month": "放款月",
            "order_cnt": "放款订单",
            "fpd7_mature_cnt": "成熟订单",
            "fpd7_maturity_coverage": st.column_config.NumberColumn("成熟覆盖率", format="percent"),
        },
    )
    st.subheader("零分母产品与期限")
    st.caption("这些组合没有订单，风险指标应显示为 N/A。")
    st.dataframe(health["zero_denominator_combinations"], hide_index=True, width="stretch")
    st.divider()
    registry(cfg["metrics"])


def benchmark():
    st.subheader("V0 / V1 / V2 消融评测")
    path = semantic.ROOT_DIR / "eval" / "results.json"
    if not path.is_file():
        st.info("尚未生成评测结果。运行评测后，这里将展示各版本的实测表现及修复案例。")
        for col, topics in zip(
            st.columns(2),
            [
                [
                    ("01　指标口径", "首贷与复借拆分、单位和分母"),
                    ("02　异动归因", "漏斗拆解、结构效应与利润桥"),
                ],
                [
                    ("03　信贷护栏", "成熟度、月中进度、延迟与空样本"),
                    ("04　查询可靠性", "SQL 安全、错误自修正与证据追溯"),
                ],
            ],
        ):
            for label, detail in topics:
                with col.container(border=True):
                    st.markdown(f"**{label}**")
                    st.caption(detail)
        st.caption(
            "配置模型密钥后，在项目根目录运行以下命令。生成 eval/results.json 后刷新此页。"
        )
        st.code("uv run python eval/run_eval.py", language="bash")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = data.get("summary", data.get("versions", data))
        versions = [v for v in ("V0", "V1", "V2") if v in summary]
        scores = pd.DataFrame({v: summary[v] for v in versions}).dropna().select_dtypes("number")
        if scores.empty or set(scores.columns) != set(versions):
            raise ValueError
        fig = go.Figure()
        for v in versions:
            color = COLORS[int(v[1])]
            fig.add_bar(
                name=v,
                x=scores.index.tolist(),
                y=scores[v].tolist(),
                marker_color=color,
                texttemplate="%{y:.4g}",
                textposition="outside",
            )
        fig.update_layout(barmode="group", legend_orientation="h")
        st.plotly_chart(fig, width="stretch")
        st.subheader("失败与修复案例")
        cases = data.get("failure_to_fix", data.get("cases", []))
        if cases:
            st.dataframe(cases, hide_index=True, width="stretch")
        else:
            st.caption("结果文件未提供案例明细。")
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        st.warning(
            "无法解析 eval/results.json。请检查 summary 下 V0、V1、V2 的同名数值指标及 failure_to_fix 案例列表。"
        )


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title=TITLE, page_icon=":material/analytics:", layout="wide")
    st.html(PAGE_STYLE)
    ensure_warehouse_ready()
    live, config = sidebar()
    st.title(TITLE)
    diagnosis, health, evaluation = st.tabs(
        ["智能问数 & 异动诊断", "信贷指标字典 & 数据健康监测", "消融评测看板"]
    )
    with diagnosis:
        workbench(live, config)
    with health:
        health_panel()
    with evaluation:
        benchmark()


if __name__ == "__main__":
    main()
