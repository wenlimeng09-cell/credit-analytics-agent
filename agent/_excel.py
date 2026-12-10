"""In-memory Excel deliveries for the reporting tab. Numeric cells retain full precision."""

from __future__ import annotations

import math
from datetime import datetime
from io import BytesIO
from unicodedata import east_asian_width
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.writer.excel import ExcelWriter

from .charts import PRODUCT_LABELS

_INT = "#,##0"
_MONEY = "#,##0.00"
_PCT = "0.00%"
_FORMATS = {"integer": _INT, "money": _MONEY, "percent": _PCT}


def _table(book, title, columns, rows):
    sheet = book.create_sheet(title)
    sheet.append([name for name, _ in columns])
    for values in rows:
        sheet.append(["-" if value is None else value for value in values])
        for cell, (_, fmt) in zip(sheet[sheet.max_row], columns, strict=True):
            if fmt and cell.data_type == "n":
                cell.number_format = fmt
    return sheet


def _width(value):
    return sum(2 if east_asian_width(char) in ("F", "W") else 1 for char in str(value))


def _save(book, as_of_date):
    navy = PatternFill("solid", fgColor="FF1E3A8A")
    amber = PatternFill("solid", fgColor="FFFEF3C7")
    edge = Side(style="thin", color="FFE2E8F0")
    border = Border(left=edge, right=edge, top=edge, bottom=edge)
    header = Font(name="Microsoft YaHei", color="FFFFFFFF", bold=True)
    for sheet in book:
        sheet.freeze_panes = "A2"
        sheet.sheet_view.showGridLines = False
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            widths = []
            for cell in column:
                cell.border = border
                if cell.row == 1:
                    cell.fill, cell.font = navy, header
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                elif cell.value in ("WARN", "-", "延迟待补"):
                    cell.fill = amber
                if cell.data_type == "n":
                    widths.append(_width(f"{cell.value:,.2f}"))
                else:
                    widths.append(_width(cell.value))
            width = min(86, max(12, max(widths) + 4))
            sheet.column_dimensions[get_column_letter(column[0].column)].width = width
            for cell, content_width in zip(column, widths, strict=True):
                if cell.row > 1 and content_width + 2 > width:
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                    row = sheet.row_dimensions[cell.row]
                    row.height = max(
                        row.height or 16, 18 * math.ceil(content_width / (width - 3))
                    )
        sheet.row_dimensions[1].height = 30
    # Both the workbook properties and the XLSX member timestamps normally use
    # the wall clock. Anchor them to the observation date for repeatable exports.
    stamp = datetime.fromisoformat(as_of_date)
    book.properties.created = book.properties.modified = stamp
    raw, output = BytesIO(), BytesIO()
    with ZipFile(raw, "w", compression=ZIP_DEFLATED) as archive:
        ExcelWriter(book, archive).write_data()
    with ZipFile(raw) as archive, ZipFile(output, "w") as normalized:
        for name in archive.namelist():
            member = ZipInfo(name, stamp.timetuple()[:6])
            normalized.writestr(member, archive.read(name), compress_type=ZIP_DEFLATED)
    return output.getvalue()


def _record_rows(records, keys):
    return [tuple(row[key] for key in keys) for row in records]


def export_periodic_report_excel(report_data: dict) -> bytes:
    """Export the selected report, keeping unavailable observations as literal dashes."""
    if any(row["status"] == "BLOCK" for row in report_data["qa_checks"]):
        raise ValueError("请先处理报表质检中被拦截的项目。")
    book = Workbook()
    book.remove(book.active)
    rows = report_data["executive_summary"]
    sheet = _table(
        book,
        "整体达成汇总",
        [
            ("经营指标", None),
            (report_data["period_month"], None),
            (report_data["previous_month"], None),
        ],
        _record_rows(rows, ("metric", "current", "previous")),
    )
    for cells, row in zip(sheet.iter_rows(min_row=2, min_col=2), rows, strict=True):
        for cell in cells:
            if cell.data_type == "n":
                cell.number_format = _FORMATS[row["format"]]
    _table(
        book,
        "产品线KPI矩阵",
        [
            ("产品线", None),
            ("期限（月）", _INT),
            ("放款订单数", _INT),
            ("放款额（美元）", _MONEY),
            ("7日复借率", _PCT),
            ("成熟 FPD7", _PCT),
            ("预估终损率", _PCT),
        ],
        _record_rows(
            report_data["product_kpi_matrix"],
            (
                "product_label",
                "tenor_months",
                "orders",
                "gmv_usd",
                "reloan_7d_rate",
                "fpd7_rate",
                "est_loss_rate",
            ),
        ),
    )
    _table(
        book,
        "渠道获客与CPA",
        [
            ("获客渠道", None),
            ("放款订单数", _INT),
            ("首贷订单数", _INT),
            ("放款额（美元）", _MONEY),
            ("投放花费（美元）", _MONEY),
            ("首贷 CPA（美元）", _MONEY),
            ("最新到数日", None),
            ("管道状态", None),
        ],
        _record_rows(
            report_data["channel_acquisition"],
            (
                "channel_label",
                "orders",
                "new_orders",
                "gmv_usd",
                "ad_spend_usd",
                "cpa_usd",
                "latest_data_date",
                "pipeline_status",
            ),
        ),
    )
    _table(
        book,
        "周报质检与口径说明",
        [
            ("检查项", None),
            ("状态", None),
            ("核验结果与口径", None),
        ],
        _record_rows(report_data["qa_checks"], ("check_name", "status", "detail")),
    )
    return _save(book, report_data["as_of_date"])


def export_bad_debt_excel(sandbox_data: dict) -> bytes:
    """Export a completed simulation with its controls and calculation assumptions."""
    if sandbox_data["status"] != "OK":
        raise ValueError("仅可导出通过观察期及数据完整性校验的测算。")
    book = Workbook()
    book.remove(book.active)
    base, sim = sandbox_data["baseline_summary"], sandbox_data["scenario_summary"]
    metrics = (
        ("预估终损率", "est_loss_rate", "loss_rate_delta_pp", "百分点", _PCT),
        (
            "预估坏账额（美元）",
            "est_bad_debt_usd",
            "bad_debt_delta_usd",
            "美元",
            _MONEY,
        ),
        (
            "预估净利润（美元）",
            "net_profit_usd",
            "net_profit_delta_usd",
            "美元",
            _MONEY,
        ),
        ("预估净收益率（UE）", "ue_rate", "ue_rate_delta_pp", "百分点", _PCT),
    )
    sheet = _table(
        book,
        "情景汇总对比",
        [
            ("指标", None),
            ("基准（无压力）", None),
            (f"当前情景（{sandbox_data['scenario_label']}）", None),
            ("较基准变化", _MONEY),
            ("变化单位", None),
        ],
        [
            (label, base[key], sim[key], sandbox_data["deltas"][delta], unit)
            for label, key, delta, unit, _ in metrics
        ],
    )
    for row_index, (*_, fmt) in enumerate(metrics, 2):
        sheet.cell(row_index, 2).number_format = sheet.cell(
            row_index, 3
        ).number_format = fmt
    slice_columns = [
        ("成熟订单数", "orders", _INT),
        ("放款额（美元）", "gmv_usd", _MONEY),
        ("基准逾期本金（美元）", "base_overdue_principal_usd", _MONEY),
        ("基准 FPD7", "base_fpd7", _PCT),
        ("情景 FPD7", "sim_fpd7", _PCT),
        ("成长倍数（基准）", "base_growth_multiplier", "0.0000"),
        ("成长倍数（情景）", "sim_growth_multiplier", "0.0000"),
        ("回退系数（基准）", "base_rollback_factor", "0.0000"),
        ("回退系数（情景）", "sim_rollback_factor", "0.0000"),
        ("基准终损率", "base_loss_rate", _PCT),
        ("情景终损率", "sim_loss_rate", _PCT),
        ("基准坏账额（美元）", "base_bad_debt_usd", _MONEY),
        ("情景坏账额（美元）", "sim_bad_debt_usd", _MONEY),
        ("息费收入（美元）", "gross_income_usd", _MONEY),
        ("资金成本（美元）", "funding_cost_usd", _MONEY),
        ("获客成本（美元）", "acq_cost_usd", _MONEY),
        ("情景净利润（美元）", "sim_net_profit_usd", _MONEY),
        ("情景 UE", "sim_ue_rate", _PCT),
    ]
    _table(
        book,
        "分产品期限测算明细",
        [
            ("产品线", None),
            ("贷款类型", None),
            ("期限（月）", _INT),
            *((label, fmt) for label, _, fmt in slice_columns),
        ],
        [
            (
                PRODUCT_LABELS[r["product_line"]],
                {"new": "首贷", "repeat": "续贷"}[r["loan_type"]],
                r["tenor_months"],
                *(r[key] for _, key, _ in slice_columns),
            )
            for r in sandbox_data["slices"]
        ],
    )
    maturity = sandbox_data["maturity_coverage"]
    assumptions = _table(
        book,
        "参数与假设说明",
        [("参数或口径", None), ("取值及说明", None)],
        [
            ("放款月份", sandbox_data["month"]),
            ("参数情景", sandbox_data["scenario_label"]),
            ("产品线", PRODUCT_LABELS.get(sandbox_data["product_line"], "全部产品线")),
            ("成长倍数调整系数", sandbox_data["growth_scale"]),
            ("回退系数调整系数", sandbox_data["rollback_scale"]),
            ("FPD7 相对压力", sandbox_data["fpd7_shock_pct"]),
            ("计入获客成本", "是" if sandbox_data["include_acq_cost"] else "否"),
            ("快照日期", sandbox_data["as_of_date"]),
            ("FPD7 成熟放款截止日", sandbox_data["cutoff_date"]),
            (
                "FPD7 成熟覆盖",
                f"{maturity['mature']:,} / {maturity['total']:,} 单（{maturity['coverage']:.2%}）",
            ),
            *(("计算口径", item) for item in sandbox_data["assumptions"]),
        ],
    )
    assumptions["B7"].number_format = _PCT
    return _save(book, sandbox_data["as_of_date"])
