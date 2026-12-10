"""NovaCredit workbench. Start with uv run streamlit run app.py."""

import json
import os
import re
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agent import semantic, tools
from agent.charts import (
    CHANNEL_LABELS,
    COLUMN_LABELS,
    PRODUCT_LABELS,
    STATUS_LABELS,
    executive_figure,
)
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

TITLE = "NovaCredit · 消费信贷智能分析与归因工作台"
OFFLINE = "离线演示模式（零成本 · 实时查数）"
LIVE = "实时对话模式（接入大模型 API）"
WARNING_LABELS = {
    "INSUFFICIENT_MATURITY": ("观察期未满拦截", "成熟样本覆盖不足，受限切片的比率暂记为 N/A。"),
    "MTD_PARTIAL_MONTH": ("月中进度提醒", "本月数据仍在累积，请按日均放款额或相同天数比较。"),
    "SOURCE_DELAYED": ("渠道数据延迟", "渠道到数存在延迟，缺失日期需等回传后复核。"),
    "NO_DENOMINATOR": ("无有效分母（N/A）", "该切片缺少有效分母，比率记为 N/A。"),
    "NULL_VALUES_PRESENT": ("缺失值保护", "结果中的空值已保留，相关观察值暂不可用。"),
    "NULL_COERCED_TO_ZERO": (
        "禁止空值补零",
        "查询将未成熟或缺失的观察值补为零，请修正后重新计算。",
    ),
    "MISSING_MATURITY_FILTER": (
        "缺少成熟期过滤",
        "请先按指标的观察期筛选成熟样本，再计算和比较比率。",
    ),
}
TOOL_LABELS = {
    "lookup_metric_spec": "指标口径查询",
    "check_data_health": "数据健康与成熟度检查",
    "run_safe_sql": "安全只读 SQL 查数",
    "analyze_reloan_attribution": "复借漏斗与结构归因",
    "analyze_bad_debt_and_profit_bridge": "坏账预估与利润桥分析",
}
ARGUMENT_LABELS = {
    "metric_query": "指标名称或别名",
    "base_month": "基准月份",
    "compare_month": "比较月份",
    "dimensions": "归因维度",
    "include_acq_cost": "计入获客成本",
    "fpd7_shock_pct": "首逾率相对变动",
    "target_product": "指定产品线",
    "purpose": "查询用途",
    "max_rows": "最多返回行数",
    "month": "统计月份",
    "channel": "获客渠道",
}
CASE_CARDS = {
    "reloan_drop": ("filter_alt", "拆解 11 月复借漏斗，区分客群结构变化与组内转化下滑的影响。"),
    "bad_debt_bridge": ("waterfall_chart", "用利润桥瀑布图拆解 10 月利润变化，定位预估坏账额增量最大的客群。"),
    "maturity_mtd_trap": ("calendar_month", "核对 11 月首逾观察期，按日均放款额比较 12 月与上月进度。"),
    "delay_zero_denom": ("sync_problem", "检查渠道回传延迟，核验零分母产品的首逾率是否标为 N/A。"),
}
PAGE_STYLE = """<style>
.stMainBlockContainer {max-width:1120px; padding:clamp(3rem,5vh,4rem) clamp(1rem,3.6vw,4rem) 3rem}
.stApp {font-variant-numeric:tabular-nums}
[data-testid="stHeadingWithActionElements"] h3 {font-size:1.18rem; letter-spacing:.01em}
.nc-hero {position:relative; isolation:isolate; overflow:hidden; border-radius:16px;
  border:1px solid #DBEAFE; padding:clamp(1.35rem,3vw,2.6rem);
  background:linear-gradient(108deg,#FFFFFF 12%,#F7FAFF 56%,#EEF2FF 100%)}
.nc-hero::after {content:""; position:absolute; z-index:-1; inset:0 0 0 55%; opacity:.6;
  background:repeating-linear-gradient(120deg,transparent 0 17px,#DBE5FA 17px 18px);
  mask-image:linear-gradient(90deg,transparent,#000)}
.nc-hero h1 {font-size:clamp(1.45rem,2.4vw,2.45rem); letter-spacing:-.035em;
  line-height:1.34; font-weight:730; color:#0F172A; padding:0; margin:0; text-wrap:balance}
.nc-hero h1 span {color:#1E3A8A}
.nc-hero p {color:#475569; line-height:1.7; font-size:.94rem; margin:.55rem 0 1rem}
.nc-pills {display:flex; gap:.5rem; flex-wrap:wrap}
.nc-pills span,.nc-snapshot,.nc-badge,.benchmark-kpi-delta {display:inline-flex; align-items:center;
  border-radius:999px; line-height:1.45; font-weight:600}
.nc-pills span {font-size:.76rem; padding:.25rem .7rem; color:#1E3A8A; background:#E8EEFC}
.nc-pills span:last-child {color:#0F766E; background:#DCF3ED}
.nc-brand {display:flex; gap:.75rem; align-items:center; color:#0F172A}
.nc-brand b {display:block; font-size:1.4rem; letter-spacing:-.045em; line-height:1.2}
.nc-brand small {display:block; font-size:.8rem; color:#475569; margin-top:.15rem}
.nc-brand-mark {position:relative; width:2.6rem; height:2.6rem; flex:none; border-radius:.8rem;
  background:linear-gradient(145deg,#1E3A8A,#132954)}
.nc-brand-mark::before,.nc-brand-mark::after {content:""; position:absolute; top:24%; height:52%;
  width:19%; transform:skew(-20deg); border-radius:1px}
.nc-brand-mark::before {left:29%; background:white}
.nc-brand-mark::after {left:54%; background:#70DDCA}
.nc-snapshot {margin-top:1.2rem; padding:.35rem .7rem; font-size:.78rem; gap:.45rem;
  color:#115E59; background:#ECF8F6; border:1px solid #CBE8E4}
.nc-snapshot::before {content:""; width:.42rem; height:.42rem; border-radius:50%; background:#0F766E}
[data-testid="stSidebar"] hr {margin:.4rem 0; border-color:#E2E8F0}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.7rem}
[data-testid="stSidebar"] [role="radiogroup"] label {align-items:center}
[data-testid="stSidebar"] [role="radiogroup"] p {font-size:.88rem; line-height:1.5}
[data-testid="stTabs"] [role="tablist"] {gap:.3rem; width:100%; background:transparent; border-bottom:1px solid #E2E8F0}
[data-testid="stTabs"] [role="tab"] {height:auto; min-height:2.85rem; padding:.55rem clamp(.55rem,1.6vw,1.4rem);
  color:#475569; border-radius:.6rem .6rem 0 0}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background:#EDF2FF; color:#1E3A8A}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {font-weight:680}
[data-testid="stTabs"] [role="tab"]:focus-visible {outline:2px solid #1E3A8A; outline-offset:-2px}
[data-testid="stTabPanel"] {padding-top:1.15rem}
.st-key-case_grid [data-testid="stHorizontalBlock"] {display:grid;
  grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr))}
.st-key-case_grid [data-testid="stColumn"] {width:100%; min-width:0}
.st-key-case_grid [data-testid="stButton"] button,
.st-key-case_grid [data-testid="stBaseButton-secondary"] {position:relative; width:100%; min-height:6.6rem;
  justify-content:flex-start; text-align:left; padding:1.15rem 2.75rem 1.15rem 1.4rem !important; gap:.95rem;
  border:1px solid #E2E8F0; border-radius:12px; background:#FFF; color:#475569;
  transition:box-shadow .16s,border-color .16s,transform .16s}
.st-key-case_grid button:hover,.st-key-case_grid button:focus-visible {border-color:#1E3A8A;
  box-shadow:0 6px 16px rgba(30,58,138,.08); transform:translateY(-1px)}
.st-key-case_grid button:focus-visible {outline:2px solid #1E3A8A; outline-offset:2px}
.st-key-case_grid button::after {content:""; position:absolute; right:1.35rem; top:50%; width:.45rem;
  height:.45rem; border:solid #94A3B8; border-width:1.5px 1.5px 0 0; transform:translateY(-50%) rotate(45deg)}
.st-key-case_grid button:hover::after {border-color:#1E3A8A}
.st-key-case_grid button > div,.st-key-case_grid button > div > span[data-has-shortcut] {justify-content:flex-start; gap:.95rem}
.st-key-case_grid button span:has(> [data-testid="stIconMaterial"]) {flex:none; width:2.5rem; height:2.5rem}
.st-key-case_grid button [data-testid="stIconMaterial"] {box-sizing:border-box; flex:none;
  display:inline-flex; justify-content:center; align-items:center; width:2.5rem; height:2.5rem;
  margin:0; color:#1E3A8A; background:#EEF2FF; border-radius:11px; font-size:1.45rem}
.st-key-bad_debt_bridge button [data-testid="stIconMaterial"],
.st-key-delay_zero_denom button [data-testid="stIconMaterial"] {color:#0F766E; background:#E7F6F2}
.st-key-case_grid button [data-testid="stMarkdownContainer"] {text-align:left; white-space:normal}
.st-key-case_grid button p {font-size:.86rem; color:#475569; line-height:1.55; text-align:left}
.st-key-case_grid button strong {display:block; font-size:1.04rem; font-weight:670; color:#0F172A; margin-bottom:.25rem}
[data-testid="stChatInput"] {margin-top:1.1rem}
[data-testid="stChatInput"] > div {border:1.5px solid #CBD5E1; border-radius:14px;
  box-shadow:0 4px 14px rgba(15,23,42,.06)}
[data-testid="stChatInput"] > div:focus-within {border-color:#1E3A8A; outline:2px solid #1E3A8A; outline-offset:2px}
[data-testid="stChatMessage"] {background:#FFF; padding:clamp(.85rem,2vw,1.5rem); border:1px solid #E2E8F0;
  border-radius:14px; box-shadow:0 2px 6px rgba(15,23,42,.035); min-width:0}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:#F0F4FE; box-shadow:none}
[data-testid="stChatMessageAvatarUser"] {background:#1E3A8A; color:#FFF}
[data-testid="stChatMessageAvatarAssistant"] {background:#0F766E; color:#FFF}
[data-testid="stChatMessageContent"] {min-width:0}
[data-testid="stMetric"],.benchmark-kpi {background:#FFF; border:1px solid #E2E8F0;
  border-radius:12px; padding:1rem; height:100%}
[data-testid="stMetricValue"] {color:#1E3A8A; font-weight:680; font-size:clamp(1rem,1.55vw,1.6rem)}
[data-testid="stMetricLabel"] p {color:#475569; white-space:normal; font-size:.85rem}
.st-key-health_kpis [data-testid="stMetric"] {min-height:6.5rem; padding:.9rem}
[data-testid="stExpander"] details,[data-testid="stPlotlyChart"] {background:#FFF; border-radius:12px}
[data-testid="stPlotlyChart"] {border:1px solid #E2E8F0; overflow:hidden}
.nc-status {display:flex; align-items:center; gap:.65rem; flex-wrap:wrap; color:#475569; font-size:.84rem}
.nc-badge {font-size:.78rem; padding:.22rem .64rem; background:#E6F5F1; color:#0F766E}
.nc-badge.warn {background:#FEF3C7; color:#92400E}
.nc-badge.stop,.benchmark-kpi-delta.down {background:#FFF1F2; color:#BE123C}
.nc-guard {padding:.7rem .9rem; border-left:3px solid #D9A244; background:#FFFBF0; border-radius:4px 9px 9px 4px}
.nc-guard code,.nc-trace code {font-size:.76rem; color:#475569; overflow-wrap:anywhere; background:transparent}
.nc-guard p {margin:.35rem 0 0; font-size:.88rem; color:#475569; line-height:1.55}
.nc-trace {display:flex; gap:.5rem; flex-wrap:wrap; align-items:center}
.nc-trace strong {font-size:.94rem}
.benchmark-kpis {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.75rem}
.benchmark-kpi {display:flex; align-items:flex-start; flex-direction:column; gap:.35rem}
.benchmark-kpi h3,.benchmark-kpi h4,.benchmark-kpi-label {font-size:.83rem; color:#475569; margin:0; padding:0; font-weight:600}
.benchmark-kpi-value {color:#1E3A8A; font-size:clamp(1.4rem,2.1vw,2.1rem); font-weight:700; letter-spacing:-.035em}
.benchmark-kpi-delta {font-size:.75rem; padding:.22rem .58rem; background:#E6F5F1; color:#0F766E}
.st-key-benchmark_plots,.st-key-coverage_plot {max-width:100%; overflow-x:auto}
.st-key-health_kpis [data-testid="stHorizontalBlock"] {display:grid; gap:.7rem;
  grid-template-columns:repeat(auto-fit,minmax(min(100%,9.5rem),1fr))}
.st-key-health_kpis [data-testid="stColumn"] {min-width:0; width:100%}
@media (max-width:850px) {
  .benchmark-kpis {grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media (max-width:650px) {
  .st-key-benchmark_plots [data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]),
  .st-key-coverage_plot [data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]) {min-width:540px}
  .stMainBlockContainer {padding:4.25rem .9rem 3rem}
  .nc-hero {padding:1.15rem}
  .nc-hero p {font-size:.85rem}
  .nc-pills {gap:.3rem}
  .nc-pills span {font-size:.7rem; padding:.22rem .48rem}
  [data-testid="stTabs"] [role="tablist"] {display:grid; grid-template-columns:9fr 9fr 6fr; gap:0}
  [data-testid="stTabs"] [role="tab"] {flex:1 1 0%; min-width:0; justify-content:center; padding:.5rem .1rem}
  [data-testid="stTabs"] [role="tab"] p {white-space:normal; font-size:clamp(.73rem,3.25vw,.83rem);
    text-align:center; text-wrap:balance; line-height:1.45}
  .st-key-case_grid [data-testid="stButton"] button {min-height:5rem}
  .st-key-health_kpis [data-testid="stColumn"]:last-child {grid-column:1/-1}
}
@media (prefers-reduced-motion:reduce) {
  .st-key-case_grid [data-testid="stButton"] button {transition:none; transform:none}
}
</style>"""


# Streamlit ships its native widget menus and accessible control names in English.
# This static script only translates chrome; it never reads form values or changes table data.
CONTROL_LOCALE = """<script>
(() => {
  const root = document.documentElement;
  if (root.dataset.novacreditLocale) return;
  root.dataset.novacreditLocale = "zh-CN";
  root.lang = "zh-CN";
  const labels = {
    "Show/hide columns":"选择显示列", "Download as CSV":"下载 CSV 表格", "Search":"搜索",
    "Search...":"搜索…", "Previous Result":"上一个结果", "Next Result":"下一个结果",
    "Close Search":"关闭搜索", "No results":"未找到结果", "No options":"没有可选项",
    "Select all":"全选", "Clear selection":"清除选择", "Choose an option":"请选择",
    "Dataframe column menu":"数据列选项", "Copy column name":"复制列名",
    "Sort ascending":"升序排列", "Sort descending":"降序排列", "Autosize":"自适应列宽",
    "Pin column":"固定此列", "Unpin column":"取消固定", "Hide column":"隐藏此列",
    "Format":"显示格式", "Statistics":"统计摘要", "Automatic":"自动", "Localized":"本地格式",
    "Plain":"常规", "Compact":"简写", "Dollar":"美元", "Euro":"欧元", "Yen":"日元",
    "Percent":"百分比", "Scientific":"科学计数", "Accounting":"会计格式",
    "Range":"范围", "Count":"数量", "Values":"数值", "Empty":"空值", "Distinct":"不同值",
    "Average":"平均值", "Standard deviation":"标准差", "Minimum":"最小值", "Median":"中位数",
    "Maximum":"最大值", "Sum":"合计", "Minimum length":"最短长度", "Maximum length":"最长长度",
    "Average length":"平均长度", "No data":"暂无数据", "Based on sample":"基于抽样数据",
    "Top values frequency chart":"高频值分布", "Fullscreen":"全屏", "Enter fullscreen":"进入全屏",
    "Exit fullscreen":"退出全屏", "Close fullscreen":"退出全屏", "Close":"关闭",
    "Copy to clipboard":"复制到剪贴板", "Copied":"已复制", "Copied!":"已复制",
    "Link to heading":"此标题的链接", "Show password":"显示密钥", "Hide password":"隐藏密钥",
    "Clear entry":"清空输入", "Send message":"发送消息", "Chat message from user":"用户提问",
    "Chat message from assistant":"诊断答复", "Sidebar":"侧栏", "Expand sidebar":"展开侧栏",
    "Collapse sidebar":"收起侧栏", "Scroll tabs left":"向左查看页签", "Scroll tabs right":"向右查看页签",
    "Main menu":"主菜单", "Running...":"运行中…", "Stop":"停止"
  };
  const menus = '[role="tooltip"],[role="menu"],[data-baseweb="tooltip"],'
    + '[data-testid="stTooltipContent"],[data-testid="stDataFrameColumnMenu"],'
    + '[data-testid="stDataFrameColumnFormattingMenu"],[data-testid="stDataFrameStatisticsMenu"]';
  const attrs = ["aria-label", "title", "placeholder"];
  const controls = attrs.map(name => "[" + name + "]").join(",");
  function translateAttributes(el) {
    for (const name of attrs) {
      const original = el.getAttribute(name);
      if (Object.hasOwn(labels, original)) el.setAttribute(name, labels[original]);
    }
  }
  function translateMenu(menu) {
    const walker = document.createTreeWalker(menu, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const node = walker.currentNode, original = node.data.trim();
      if (Object.hasOwn(labels, original)) node.data = node.data.replace(original, labels[original]);
    }
  }
  function added(node) {
    if (node.nodeType !== Node.ELEMENT_NODE) {
      const menu = node.parentElement?.closest(menus);
      if (menu) translateMenu(menu);
      return;
    }
    if (node.closest(".js-plotly-plot,pre")) return;
    translateAttributes(node);
    node.querySelectorAll(controls).forEach(translateAttributes);
    if (node.closest(menus)) translateMenu(node);
    else node.querySelectorAll(menus).forEach(translateMenu);
  }
  added(document.body);
  new MutationObserver(records => {
    for (const change of records) {
      if (change.type === "attributes") translateAttributes(change.target);
      else if (change.type === "characterData") added(change.target);
      else change.addedNodes.forEach(added);
    }
  }).observe(document.body, {subtree:true, childList:true, characterData:true,
                             attributes:true, attributeFilter:attrs});
})();
</script>"""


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
        st.html(
            '<div class="nc-brand"><span class="nc-brand-mark" aria-hidden="true"></span>'
            "<div><b>NovaCredit</b><small>信贷数据分析工作台</small></div></div>"
            f'<div class="nc-snapshot">数据截至日期：{AS_OF_DATE}</div>'
        )
        st.divider()
        live = st.radio("运行模式", [OFFLINE, LIVE]) == LIVE
        config = {}
        if live:
            server_key = _get_setting("LLM_API_KEY").strip()
            if server_key.lower().startswith(("your_", "replace_", "example", "<")):
                server_key = ""
            user_key = st.text_input(
                "API 密钥",
                type="password",
                placeholder="留空使用已配置的密钥" if server_key else None,
            ).strip()
            config["api_key"] = user_key or server_key
            base_url = _get_setting("LLM_BASE_URL", DEFAULT_URL)
            if server_key and not user_key:
                st.text_input(
                    "接口地址（Base URL）", base_url, disabled=True, key="server_base_url"
                )
                config["base_url"] = base_url
            else:
                config["base_url"] = st.text_input("接口地址（Base URL）", base_url)
            config["model"] = st.text_input("模型名称", _get_setting("LLM_MODEL", DEFAULT_MODEL))
            st.caption("实时模式会将问题、当前实时对话和工具结果发送至所选模型服务。")
        st.divider()
        if st.button("清空当前对话", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.get("runs", {}).pop(live, None)
        st.caption("金额单位为美元。风险与转化指标按已满足观察期的样本计算。")
        return live, config


def _display_text(text):
    """Localize business terms outside Markdown code and link destinations."""
    terms = {
        "USD": "美元",
        "GMV": "放款额",
        "MTD": "月中累计",
        "API Key": "API 密钥",
        "Base URL": "接口地址",
        "AS_OF_DATE": "数据截至日期",
        **PRODUCT_LABELS,
        **CHANNEL_LABELS,
        **{code: f"{label}（{code}）" for code, (label, _) in WARNING_LABELS.items()},
        **{name: f"{label}（{name}）" for name, label in TOOL_LABELS.items()},
    }
    pattern = r"(?<![A-Za-z0-9_])(?:" + "|".join(map(re.escape, terms)) + r")(?![A-Za-z0-9_])"

    def translate(match):
        token = match.group()
        label = terms[token]
        # Preserve an analyst's or a model's already bilingual label.
        chinese = label.split(token)[0].rstrip(" （(")
        if match.string[: match.start()].rstrip(" （(").endswith(chinese):
            return token
        return label

    parts = re.split(r"(```[\s\S]*?(?:```|\Z)|`[^`\n]*`|(?<=\])\([^\n)]*\))", text)
    return "".join(
        re.sub(pattern, translate, part) if i % 2 == 0 else part for i, part in enumerate(parts)
    )


def _cutoff_text(note):
    # Tool results keep their canonical English audit notes; dates come from the result.
    for prefix, label in (
        (
            "Only mature cohorts eligible through ",
            "7 日复借仅纳入已成熟客群，取得复借资格的截止日为 ",
        ),
        ("Only FPD7-mature grants through ", "首期 7 天逾期率仅纳入已成熟订单，放款截止日为 "),
    ):
        if note.startswith(prefix):
            return label + note.removeprefix(prefix).rstrip(".") + "。"
    return note


def _warning_text(warning, trace):
    code = warning["code"]
    label, explanation = WARNING_LABELS.get(code, ("数据提示", warning["message"]))
    if code == "MTD_PARTIAL_MONTH":
        for step in trace:
            if mtd := step["result"].get("mtd_info"):
                explanation = (
                    f"{mtd['month']} 已过 {mtd['elapsed_days']} / {mtd['calendar_days']} 天。"
                    "跨月比较请使用日均放款额或相同天数的累计额。"
                )
                break
    if code == "SOURCE_DELAYED":
        delayed = {
            r["channel"]: r for step in trace for r in step["result"].get("delayed_channels", [])
        }
        if delayed:
            dates = "、".join(
                f"{CHANNEL_LABELS.get(channel, channel)} 最近到数日为 {row['latest_data_date']}"
                for channel, row in delayed.items()
            )
            explanation = f"{dates}。缺失日期需等待回传，不能计为零放款。"
    return label, explanation


def _show_arguments(arguments):
    if not isinstance(arguments, dict):
        st.caption("原始调用参数")
        st.code(str(arguments), language="text")
        return
    for key, value in arguments.items():
        if key == "sql":
            st.code(str(value), language="sql")
            continue
        if value is None:
            display = "空值（NULL）"
        elif isinstance(value, bool):
            display = "是" if value else "否"
        elif key == "dimensions" and isinstance(value, list):
            display = "、".join(COLUMN_LABELS.get(str(v), str(v)) for v in value)
        elif key == "fpd7_shock_pct" and isinstance(value, (int, float)):
            display = f"{value:+.2%}"
        else:
            display = _display_text(str(value))
        st.caption(f"{ARGUMENT_LABELS.get(key, key)}　{display}")


def render_run(run, index):
    trace = run["tool_trace"]
    answer = _display_text(run["answer"])
    warnings = []
    for warning in run["warnings"]:
        label, explanation = _warning_text(warning, trace)
        warnings.append({"code": f"{label}（{warning['code']}）", "message": explanation})
    notes = [_cutoff_text(note) for note in run["cutoff_notes"]]
    with st.chat_message("user"):
        st.write(run["question"])
    with st.chat_message("assistant"):
        success = run["status"] == "OK"
        label = "诊断完成" if success else STATUS_LABELS.get(run["status"], "诊断未完成")
        st.html(
            f'<div class="nc-status"><span class="nc-badge{"" if success else " stop"}">{escape(label)}</span>'
            f"<span>数据截至 {escape(run['as_of_date'])} · {len(trace)} 次工具调用</span></div>"
        )
        if success:
            st.markdown(answer)
        else:
            st.error(answer)
        for warning, translated in zip(run["warnings"], warnings):
            code = warning["code"]
            label = WARNING_LABELS.get(code, ("数据提示", ""))[0]
            st.html(
                '<div class="nc-guard"><span class="nc-badge warn">'
                f"{escape(label)}</span> <code>（{escape(code)}）</code>"
                f"<p>{escape(translated['message'])}</p></div>"
            )
        for i, chart in enumerate(run["charts"]):
            fig = go.Figure(chart["figure"])
            fig.update_layout(height=420)
            st.plotly_chart(
                fig,
                width="stretch",
                key=f"chart_{index}_{i}",
                theme=None,
                config={"displayModeBar": False},
                alt=fig.layout.title.text,
            )
        if trace:
            with st.expander("排查步骤与工具调用", icon=":material/account_tree:"):
                for step in trace:
                    name, status = step["tool_name"], step["status"]
                    label = TOOL_LABELS.get(name, "分析工具")
                    badge = "" if status == "OK" else " warn"
                    st.html(
                        f'<div class="nc-trace"><strong>步骤 {step["step"]} · {escape(label)}</strong>'
                        f'<code>{escape(name)}</code><span class="nc-badge{badge}">'
                        f"{escape(STATUS_LABELS.get(status, status))}</span></div>"
                    )
                    _show_arguments(step["arguments"])
                    if step["result"].get("error"):
                        st.caption("工具返回的原始错误")
                        st.code(step["result"]["error"], language="text")
                    for warning in step["warnings"]:
                        label, explanation = _warning_text(warning, [step])
                        st.caption(f"{label}（{warning['code']}）　{explanation}")
            with st.expander("可审计证据链（SQL 与观察期）", icon=":material/receipt_long:"):
                st.markdown(f"**数据截至日期**　{run['as_of_date']}")
                for note in notes:
                    st.write(note)
                for i, item in enumerate(run["sql_evidence"], 1):
                    status = STATUS_LABELS.get(item["status"], item["status"])
                    st.markdown(f"**SQL {i}**　步骤 {item['step']} · {status}")
                    st.code(item["sql"], language="sql")
                    if item["parameters"]:
                        st.caption("绑定参数")
                        st.code(json.dumps(item["parameters"], ensure_ascii=False), language="json")
                if not run["sql_evidence"]:
                    st.caption("本轮未执行 SQL。")
        # Reuse the audit exporter with display-only fields; original SQL, parameters and history stay intact.
        report_run = dict(
            run,
            answer=answer,
            cutoff_notes=notes,
            warnings=warnings,
            status=STATUS_LABELS.get(run["status"], run["status"]),
            tool_trace=[
                dict(
                    step,
                    tool_name=f"{TOOL_LABELS.get(step['tool_name'], '分析工具')}（{step['tool_name']}）",
                    status=STATUS_LABELS.get(step["status"], step["status"]),
                )
                for step in trace
            ],
            sql_evidence=[
                dict(item, status=STATUS_LABELS.get(item["status"], item["status"]))
                for item in run["sql_evidence"]
            ],
        )
        report = export_markdown_report(report_run).replace(
            f" · AS_OF_DATE {run['as_of_date']} · 状态",
            f" · 数据截至日期 {run['as_of_date']} · 状态",
            1,
        )
        st.download_button(
            "下载诊断报告",
            report,
            file_name=f"NovaCredit-{run['as_of_date']}-{index + 1}.md",
            mime="text/markdown",
            key=f"report_{index}",
            icon=":material/download:",
            on_click="ignore",
        )


def workbench(live, config):
    # Keep offline replays out of the context sent to an external model.
    runs = st.session_state.setdefault("runs", {}).setdefault(live, [])
    st.subheader("选择诊断案例")
    selected = None
    with st.container(key="case_grid"):
        for case, column in zip(DEMO_CASES, st.columns(2) + st.columns(2)):
            icon, description = CASE_CARDS[case["id"]]
            if column.button(
                f"**{case['title']}** {description}",
                key=case["id"],
                icon=f":material/{icon}:",
                width="stretch",
                wrap=True,
            ):
                selected = case
    if not live:
        st.caption(
            "选择案例即可查询本地合成数仓并查看诊断证据。自由提问请在侧栏切换至实时对话模式。"
        )
    conversation = st.container()
    prompt = st.chat_input(
        "输入业务问题，或追问上次诊断…" if live else "切换至实时对话模式后可输入问题",
        disabled=not live,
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


_TABLE_NAMES = {
    "dwd_loan_orders": "放款订单明细",
    "dws_reloan_funnel": "复借转化漏斗",
    "cfg_bad_debt_params": "坏账预估参数",
    "dim_channel_cost": "渠道投放成本",
}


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
        name = spec["display_name"].partition(" (")[0]
        unit = {"ratio": "比例（%）", "USD": "美元（USD）"}.get(spec["unit"], spec["unit"])
        with st.expander(f"{name}　·　{unit}", expanded=bool(search)):
            sources = "、".join(
                _TABLE_NAMES.get(table, table)
                for table in spec["table"].split()
                if table not in {"JOIN", "LEFT"}
            )
            window = (
                f"{spec['maturity_window_days']} 天"
                if spec.get("maturity_required")
                else "无需等待"
            )
            st.caption(f"数据来源　{sources}　｜　观察期　{window}")
            st.write(f"常用别名　{'、'.join(spec['aliases'])}")
            if spec.get("loan_type_scope"):
                st.write(f"贷款范围　{spec['loan_type_scope']}")
            st.markdown(f"**计算公式**　`{key}`")
            st.code(spec["sql_formula"], language="sql")
            st.caption(f"底表　`{spec['table']}`")
            if spec.get("required_filter"):
                st.markdown(f"必要筛选　`{spec['required_filter']}`")
            for tip in spec.get("pitfalls", []):
                st.markdown(f"- {tip}")
            if spec.get("mtd_rule"):
                st.info(spec["mtd_rule"])
    if not found:
        st.caption("未找到匹配指标，请尝试其他名称或别名。")


def _pipeline_table(rows):
    records = []
    for row in rows:
        status = row["status"]
        if status == "DELAYED":
            first_missing = (pd.Timestamp(row["latest_data_date"]) + pd.Timedelta(days=1)).date()
            source = "合作方 API 通道" if row["channel"] == "C5_PartnerAPI" else "渠道"
            note = f"{source}自 {first_missing} 起回传延迟，缺失日期不可计为零放款"
        elif status == "HEALTHY":
            note = "已正常更新至最新统计截止日"
        else:
            note = row["note"]
        records.append(
            {
                "底表名称": _TABLE_NAMES.get(row["table_name"], row["table_name"]),
                "获客渠道": CHANNEL_LABELS.get(row["channel"], row["channel"]),
                "统计截止日": row["as_of_date"],
                "最新到数日": row["latest_data_date"],
                "滞后天数": row["lag_days"],
                "管道状态": STATUS_LABELS.get(status, status),
                "说明": note,
            }
        )
    return pd.DataFrame(records)


def health_panel():
    health = tools.check_data_health()
    cfg = semantic.load_metrics_config()
    threshold = cfg["global_rules"]["maturity_coverage_threshold"]
    cutoffs, mtd = health["maturity_cutoffs"], health["mtd_info"]
    cards = [
        ("数据截至日期", health["as_of_date"]),
        ("延迟渠道数", len({r["channel"] for r in health["delayed_channels"]})),
        ("FPD7 成熟放款截止日", cutoffs["fpd7_mature_grant_cutoff"]),
        ("复借 7 日成熟截止日", cutoffs["reloan_7d_mature_cutoff"]),
        (
            f"{int(mtd['month'][-2:])} 月月中进度",
            f"{mtd['elapsed_days']} / {mtd['calendar_days']} 天",
        ),
    ]
    with st.container(key="health_kpis"):
        for col, (label, value) in zip(st.columns(len(cards)), cards):
            col.metric(label, value)
    st.subheader("渠道到数情况")
    pipeline = _pipeline_table(health["pipeline_status"])
    if pipeline.empty:
        st.caption("暂无渠道到数记录。")
    else:
        palette = {
            "正常": "background-color:#F0FDFA;color:#0F766E",
            "延迟待补": "background-color:#FFF7ED;color:#B45309;font-weight:bold",
        }
        st.dataframe(
            pipeline.style.map(lambda s: palette.get(s, ""), subset=["管道状态"]),
            hide_index=True,
            width="stretch",
            column_config={
                "获客渠道": st.column_config.TextColumn(width=190),
                "说明": st.column_config.TextColumn(width=402),
            },
        )

    coverage = pd.DataFrame(health["monthly_fpd7_coverage"]).rename(
        columns={
            "grant_month": "放款月份",
            "order_cnt": "放款订单数",
            "fpd7_mature_cnt": "成熟订单数",
            "fpd7_maturity_coverage": "成熟样本覆盖率",
        }
    )
    if not coverage.empty:
        values = coverage["成熟样本覆盖率"]
        fig = executive_figure("月度 FPD7 成熟样本覆盖率")
        fig.add_bar(
            x=coverage["放款月份"].tolist(),
            y=values.tolist(),
            customdata=coverage[["成熟订单数", "放款订单数"]].values.tolist(),
            marker_color=["#D97706" if v < threshold else "#0F766E" for v in values],
            texttemplate="%{y:.1%}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "放款月份　%{x}<br>成熟样本覆盖率　%{y:.1%}<br>"
                "成熟订单数　%{customdata[0]:,} / %{customdata[1]:,}<extra></extra>"
            ),
        )
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="#B45309",
            line_width=1,
            annotation_text=f"成熟门槛 {threshold:.0%}",
            annotation_position="top right",
            annotation_font_color="#92400E",
            annotation_bgcolor="#FFFBEB",
        )
        fig.update_layout(
            height=360,
            bargap=0.4,
            showlegend=False,
            xaxis={"type": "category", "title": "放款月份"},
            yaxis={"title": "成熟样本覆盖率", "range": [0, 1.18], "tickformat": ".0%"},
        )
        with st.container(key="coverage_plot"):
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
                alt="各放款月份的首期 7 天逾期成熟样本覆盖率，明细见下表",
            )
        with st.expander("查看月度成熟样本明细"):
            st.dataframe(
                coverage.assign(成熟样本覆盖率=values * 100),
                hide_index=True,
                width="stretch",
                column_config={"成熟样本覆盖率": st.column_config.NumberColumn(format="%.1f%%")},
            )
    else:
        st.caption("暂无可核对的月度成熟样本。")

    st.subheader("无有效分母的产品与期限")
    missing = pd.DataFrame(health["zero_denominator_combinations"]).rename(
        columns={"product_line": "产品线", "tenor_months": "期数（月）", "order_cnt": "订单数"}
    )
    if missing.empty:
        st.caption("本次快照中，各产品与期限组合均有订单。")
    else:
        st.caption("以下组合的放款订单数为零，风险率无有效分母，显示为 N/A。")
        missing["产品线"] = missing["产品线"].replace(PRODUCT_LABELS)
        st.dataframe(missing, hide_index=True, width="stretch")
    st.divider()
    registry(cfg["metrics"])


_BENCHMARK_VERSIONS = {
    "V0": ("V0 基础对照（裸模型+SQL）", "#64748B"),
    "V1": ("V1 +语义层与护栏", "#1E3A8A"),
    "V2": ("V2 完整信贷分析 Agent", "#0F766E"),
}
_BENCHMARK_CATEGORIES = {
    "basic_query": "基础多维查询",
    "metric_lineage": "信贷指标口径",
    "guardrail_traps": "信贷护栏陷阱",
    "attribution_and_bridge": "异动归因与利润桥",
}


def _benchmark_kpis(scores):
    if "V2" not in scores:
        return
    cards = []
    for label in ("综合通过率", "执行成功率", "数值口径准确率", "根因命中率"):
        key = label + "(%)"
        if key not in scores.index:
            continue
        value = scores.at[key, "V2"]
        badge = ""
        if "V0" in scores:
            change = value - scores.at[key, "V0"]
            direction = " down" if change < 0 else ""
            badge = (
                f'<span class="benchmark-kpi-delta{direction}">较 V0 {change:+.1f} 个百分点</span>'
            )
        cards.append(
            f'<article class="benchmark-kpi"><span class="benchmark-kpi-label">{label}</span>'
            f'<strong class="benchmark-kpi-value">{value:.1f}%</strong>{badge}</article>'
        )
    if cards:
        st.subheader("V2 完整版评测表现")
        st.html('<div class="benchmark-kpis">' + "".join(cards) + "</div>")


def _benchmark_chart(scores, categories):
    fig = executive_figure()
    # Two vertically stacked panels keep both comparisons visible and link their version colours.
    legend = {
        "orientation": "h",
        "x": 0.5,
        "xanchor": "center",
        "y": 1.08,
        "yanchor": "bottom",
        "font_size": 12,
        "title_text": "",
    }
    fig.update_layout(
        barmode="group",
        bargap=0.16,
        bargroupgap=0.12,
        legend=legend,
        height=360,
        margin={"l": 55, "r": 18, "t": 76, "b": 60},
    )
    percent_axis = {"range": [0, 114], "tickvals": [0, 25, 50, 75, 100], "ticksuffix": "%"}
    fig.update_xaxes(type="category", tickangle=0, showgrid=False, automargin=True)
    core_percent = all(str(key).endswith("(%)") for key in scores.index)
    if core_percent:
        fig.update_yaxes(**percent_axis)
    panels = [(scores.rename(index=lambda key: str(key).removesuffix("(%)")), "", core_percent)]
    if not categories.empty:
        category_axis = fig.layout.yaxis.to_plotly_json() | percent_axis
        fig.update_layout(
            height=745,
            yaxis_domain=[0.6, 1],
            xaxis2=fig.layout.xaxis.to_plotly_json() | {"anchor": "y2"},
            yaxis2=category_axis | {"domain": [0, 0.355], "anchor": "x2"},
            legend2=legend | {"y": 0.385},
        )
        fig.add_annotation(
            text="<b>四大题型分类通过率对比</b>"
            if len(categories) == 4
            else "<b>分题型通过率对比</b>",
            x=0,
            y=0.485,
            xref="paper",
            yref="paper",
            xanchor="left",
            showarrow=False,
            font={"size": 17, "color": "#0F172A"},
        )
        panels.append((categories.rename(index=_BENCHMARK_CATEGORIES), "2", True))
    for frame, axis, is_percent in panels:
        number = "%{y:.1f}%" if is_percent else "%{y:,.2~f}"
        for version in frame:
            name, color = _BENCHMARK_VERSIONS[version]
            fig.add_bar(
                name=name,
                marker_color=color,
                marker_cornerradius=4,
                x=frame.index.tolist(),
                y=frame[version].tolist(),
                xaxis="x" + axis,
                yaxis="y" + axis,
                legend="legend" + axis,
                legendgroup=version,
                texttemplate=number,
                textposition="outside",
                textangle=0,
                textfont={"size": 12, "color": "#334155"},
                cliponaxis=False,
                hovertemplate="%{x} · " + number + "<extra>%{fullData.name}</extra>",
            )
    with st.container(key="benchmark_plots"):
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            alt="各评测版本的核心指标" + ("与分题型通过率" if not categories.empty else ""),
        )


def _benchmark_cases(data):
    st.subheader("典型失败 → 修复案例对比")
    cases = data.get("failure_to_fix", data.get("cases", []))
    if not cases:
        st.caption("本次评测未记录典型修复案例。")
        return
    table = pd.DataFrame(cases)
    columns = {
        "题号": ("题号", 60),
        "业务问题": ("业务问题", 235),
        "question": ("业务问题", 235),
        "V0 失败原因": ("V0 失败原因", 218),
        "V0": ("V0 失败原因", 218),
        "V2 修复表现": ("V2 修复表现", 254),
        "V2": ("V2 修复表现", 254),
        "类别": ("题型", 100),
        "V1 结果": ("V1 结果", 120),
        "V1": ("V1 结果", 120),
    }
    for col in ("V0 失败原因", "V1 结果", "V0", "V1"):
        if col in table:
            table[col] = table[col].replace(
                {r"\b" + code + r"\b": label for code, label in STATUS_LABELS.items()}, regex=True
            )
    full_answers = {
        row["id"]: row["answer"]
        for row in data.get("details", [])
        if row.get("version") == "V2" and row.get("answer")
    }
    # The published showcase contains 160-character previews; details holds the full answers.
    for i, case in enumerate(cases):
        answer = full_answers.get(case.get("题号", case.get("id")))
        if answer and "V2 修复表现" in table:
            first_line = next(
                (
                    s.strip()
                    for s in answer.splitlines()
                    if s.strip() and not s.lstrip().startswith("#")
                ),
                "",
            )
            if first_line:
                table.at[i, "V2 修复表现"] = first_line.replace("**", "").replace("`", "")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        row_height=58,
        height=min(350, 38 + 58 * len(table)),
        column_order=[c for c in columns if c in table] + [c for c in table if c not in columns],
        column_config={
            key: st.column_config.TextColumn(label, width=width)
            for key, (label, width) in columns.items()
            if key in table
        },
    )
    with st.expander("阅读完整案例"):
        selected = st.selectbox(
            "选择业务问题",
            range(len(cases)),
            key="benchmark_case",
            format_func=lambda i: " · ".join(
                filter(
                    None,
                    (
                        cases[i].get("题号"),
                        cases[i].get("业务问题", cases[i].get("question", "")),
                    ),
                )
            ),
        )
        case = cases[selected]
        st.write(case.get("业务问题", case.get("question", "")))
        st.markdown("**V0 失败原因**")
        st.write(
            table.iloc[selected].get(
                "V0 失败原因", table.iloc[selected].get("V0", "本次评测未记录")
            )
        )
        if "V1 结果" in case or "V1" in case:
            st.markdown("**V1 结果**")
            st.write(table.iloc[selected].get("V1 结果", table.iloc[selected].get("V1")))
        st.markdown("**V2 修复表现**")
        answer = full_answers.get(case.get("题号", case.get("id")))
        st.markdown(answer or case.get("V2 修复表现", case.get("V2", "本次评测未记录")))


def benchmark():
    path = semantic.ROOT_DIR / "eval" / "results.json"
    if not path.is_file():
        st.info("尚未生成评测结果。运行评测后，这里将展示各版本的实测表现及修复案例。")
        st.caption("配置模型密钥后，在项目根目录运行以下命令。生成 eval/results.json 后刷新此页。")
        st.code("uv run python eval/run_eval.py", language="bash")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = data.get("summary", data.get("versions", data))
        versions = [v for v in _BENCHMARK_VERSIONS if v in summary]
        scores = pd.DataFrame({v: summary[v] for v in versions}).dropna().select_dtypes("number")
        if scores.empty or set(scores.columns) != set(versions):
            raise ValueError
        _benchmark_kpis(scores)
        meta = data.get("meta", {})
        metadata = []
        if meta.get("model"):
            metadata.append(f"评测模型 {meta['model']}")
        if meta.get("total_questions") is not None:
            metadata.append(f"题库总量 {meta['total_questions']} 题")
        if meta.get("generated_at"):
            metadata.append("生成时间 " + meta["generated_at"].replace("T", " ", 1))
        if metadata:
            st.caption("　·　".join(metadata))
        st.subheader(f"{' / '.join(versions)} 核心指标对比")
        categories = pd.DataFrame.from_dict(data.get("by_category", {}), orient="index")
        categories = categories.reindex(index=_BENCHMARK_CATEGORIES, columns=versions).dropna(
            how="all"
        )
        _benchmark_chart(scores, categories)
        _benchmark_cases(data)
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        st.warning("无法解析评测结果。请检查各版本的同名数值指标和修复案例明细。")


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title=TITLE, page_icon=":material/analytics:", layout="wide")
    st.html(PAGE_STYLE)
    ensure_warehouse_ready()
    live, config = sidebar()
    st.html(
        '<header class="nc-hero"><h1><span>NovaCredit</span> · 消费信贷智能分析与归因工作台</h1>'
        "<p>面向消费信贷场景的可审计数据分析 Agent —— 语义层口径对齐 · 观察期与空值护栏 · 复借归因与利润桥</p>"
        '<div class="nc-pills"><span>LangGraph 多步编排</span><span>DuckDB 合成信贷数仓</span>'
        "<span>确定性计算防幻觉</span></div></header>" + CONTROL_LOCALE,
        unsafe_allow_javascript=True,
    )
    diagnosis, health, evaluation = st.tabs(
        ["智能问数与异动诊断", "指标字典与数据健康", "消融评测看板"]
    )
    with diagnosis:
        workbench(live, config)
    with health:
        health_panel()
    with evaluation:
        benchmark()


if __name__ == "__main__":
    main()
