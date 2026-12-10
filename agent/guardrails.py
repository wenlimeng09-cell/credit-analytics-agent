"""Credit-domain SQL safety and anti-hallucination guardrails.

Enforces:
  1. Read-only SQL execution (blocks DDL/DML/COPY/ATTACH and multi-statement injection).
  2. Maturity cutoff protection (FPD7 37-day window, 7-day reloan window).
  3. NULL vs 0% semantic protection (flags COALESCE(risk_or_funnel_col, 0)).
  4. MTD partial-month comparison protection (2026-12 = 8 elapsed days).
  5. Delayed channel protection (C5_PartnerAPI delayed since 2026-12-06).
  6. Zero-denominator / empty-slice protection (NO_DENOMINATOR status).
"""

from __future__ import annotations

import re

import pandas as pd

# November 1 is the last mature grant date at the warehouse snapshot.
IMMATURE_NOVEMBER_DATE = re.compile(r"\b2026-11-(?:0[2-9]|[12]\d|30)(?!\d)")

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL)\b",
    re.IGNORECASE,
)

COALESCE_ZERO_RISK_PATTERN = re.compile(
    r"(COALESCE|IFNULL)\s*\(\s*[\w.]*(fpd7_flag|mob1_d7_flag|mob3_d7_flag|apply_7d_cnt|approved_7d_cnt|granted_7d_cnt)\s*,\s*0\s*\)",
    re.IGNORECASE,
)


def validate_sql_safety(sql: str) -> tuple[bool, str | None]:
    """Ensure SQL is a single read-only SELECT / WITH query."""
    cleaned = sql.strip()
    if not cleaned:
        return False, "SQL query is empty."

    # Strip trailing semicolon; reject embedded semicolons (multi-statement)
    body = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in body:
        return False, "Multiple SQL statements are not allowed; submit one SELECT/WITH statement."

    if not re.match(r"^(SELECT|WITH)\b", body, re.IGNORECASE):
        return False, "Only read-only SELECT / WITH queries are allowed."

    bad = FORBIDDEN_SQL_KEYWORDS.search(body)
    if bad:
        return False, f"Forbidden SQL keyword detected: '{bad.group(1).upper()}'. Read-only queries only."

    return True, None


def inspect_sql_semantic_warnings(sql: str) -> list[dict[str, str]]:
    """Run static credit-domain checks on SQL before/alongside execution."""
    warnings: list[dict[str, str]] = []
    sql_lower = sql.lower()

    # 1. Illegal COALESCE(..., 0) on immature risk/funnel columns
    if COALESCE_ZERO_RISK_PATTERN.search(sql):
        warnings.append(
            {
                "code": "NULL_COERCED_TO_ZERO",
                "severity": "high",
                "message": (
                    "Detected COALESCE/IFNULL(..., 0) on a maturity-sensitive risk or funnel column. "
                    "Never convert immature NULL observations to 0; filter by is_fpd7_mature / is_7d_mature instead."
                ),
            }
        )

    # 2. FPD7 queried without maturity filter
    if "fpd7_flag" in sql_lower and "is_fpd7_mature" not in sql_lower and "fpd7_mature_date" not in sql_lower:
        warnings.append(
            {
                "code": "MISSING_MATURITY_FILTER",
                "severity": "high",
                "message": (
                    "Query references fpd7_flag without filtering `is_fpd7_mature = TRUE`. "
                    "FPD7 requires a 37-day observation window (grant_date <= 2026-11-01 as of 2026-12-08)."
                ),
            }
        )

    # 3. 7-day reloan funnel queried without maturity filter
    if (
        "dws_reloan_funnel" in sql_lower
        and any(c in sql_lower for c in ["granted_7d_cnt", "apply_7d_cnt", "approved_7d_cnt"])
        and "is_7d_mature" not in sql_lower
    ):
        warnings.append(
            {
                "code": "MISSING_MATURITY_FILTER",
                "severity": "high",
                "message": (
                    "Query aggregates 7-day reloan funnel columns without filtering `is_7d_mature = TRUE`. "
                    "Eligible cohorts on 2026-12-02..08 are immature and have NULL conversion counts."
                ),
            }
        )

    # 4. 2026-11 FPD7 immaturity trap
    if "fpd7" in sql_lower and (
        "'2026-11'" in sql_lower or IMMATURE_NOVEMBER_DATE.search(sql_lower)
    ):
        warnings.append(
            {
                "code": "INSUFFICIENT_MATURITY",
                "severity": "high",
                "message": (
                    "As of 2026-12-08, only 2026-11-01 grants are mature for FPD7 (3.36% coverage < 50% threshold). "
                    "Do not report 2026-11 FPD7 as a valid monthly risk metric."
                ),
            }
        )

    # 5. MTD comparison trap for 2026-12
    if (
        "2026-12" in sql_lower
        and any(k in sql_lower for k in ["principal_amt", "gmv", "order_id", "count("])
        and "count(distinct" not in sql_lower
        and "daily_avg" not in sql_lower
    ):
        warnings.append(
            {
                "code": "MTD_PARTIAL_MONTH",
                "severity": "medium",
                "message": (
                    "2026-12 is an 8-day MTD period (2026-12-01..08, 8/31 calendar days). "
                    "Compare daily average GMV or annualized projection rather than raw cumulative volume against full months."
                ),
            }
        )

    # 6. C5_PartnerAPI delayed channel trap
    if "c5_partnerapi" in sql_lower or "2026-12-06" in sql_lower or "2026-12-07" in sql_lower or "2026-12-08" in sql_lower:
        warnings.append(
            {
                "code": "SOURCE_DELAYED",
                "severity": "medium",
                "message": (
                    "Channel C5_PartnerAPI ingestion is DELAYED (latest_data_date = 2026-12-05, 3 days lag). "
                    "Missing rows on 2026-12-06..08 are pipeline delays, NOT zero business volume."
                ),
            }
        )

    return warnings


def inspect_result_guardrails(df: pd.DataFrame, sql: str) -> tuple[str, list[dict[str, str]]]:
    """Inspect executed query results for zero-denominator / empty / NULL-heavy outputs."""
    warnings: list[dict[str, str]] = []
    status = "OK"

    if df.empty:
        status = "NO_DENOMINATOR"
        warnings.append(
            {
                "code": "NO_DENOMINATOR",
                "severity": "high",
                "message": (
                    "Query returned 0 rows (no matching records / empty denominator). "
                    "Report this slice as NO_DENOMINATOR / N/A — NEVER substitute 0.0%."
                ),
            }
        )
        return status, warnings

    # Check single-row aggregate where all metric values are NULL or count=0
    if len(df) == 1:
        row = df.iloc[0]
        non_null = row.notna().sum()
        if non_null == 0:
            # AVG over immature grants is NULL even when there are orders.
            if "fpd7" in sql.lower() and IMMATURE_NOVEMBER_DATE.search(sql):
                return "INSUFFICIENT_MATURITY", warnings
            status = "NO_DENOMINATOR"
            warnings.append(
                {
                    "code": "NO_DENOMINATOR",
                    "severity": "high",
                    "message": (
                        "All returned aggregate values are NULL (likely zero denominator or immature cohort). "
                        "Report as NO_DENOMINATOR / INSUFFICIENT_MATURITY, never 0.0%."
                    ),
                }
            )
            return status, warnings

        # Check if an explicit count/denominator column is 0
        count_aliases = {
            alias.lower() for alias in re.findall(
                r'\bcount\s*\(\s*\*\s*\)\s+(?:as\s+)?"?(\w+)"?', sql, re.IGNORECASE
            )
        }
        for col in df.columns:
            col_l = col.lower()
            is_count = col_l in count_aliases or any(
                k in col_l for k in ["cnt", "count", "denom", "eligible"]
            )
            if is_count and pd.api.types.is_scalar(row[col]) and pd.notna(row[col]):
                try:
                    if float(row[col]) == 0.0:
                        status = "NO_DENOMINATOR"
                        warnings.append(
                            {
                                "code": "NO_DENOMINATOR",
                                "severity": "high",
                                "message": (
                                    f"Denominator/count column `{col}` is 0. "
                                    "Do not report derived ratios as 0.0%; report NO_DENOMINATOR."
                                ),
                            }
                        )
                        break
                except (TypeError, ValueError):
                    pass

    # Check NULL ratio in rate/flag columns
    for col in df.columns:
        col_l = col.lower()
        if any(k in col_l for k in ["fpd7", "mob", "reloan", "rate", "loss", "ue", "granted_7d"]):
            null_ratio = float(df[col].isna().mean())
            if null_ratio > 0:
                if null_ratio == 1.0 and status == "OK":
                    status = "INSUFFICIENT_MATURITY"
                warnings.append(
                    {
                        "code": "NULL_VALUES_PRESENT",
                        "severity": "medium",
                        "message": (
                            f"Column `{col}` contains {null_ratio:.0%} NULL values "
                            "(e.g., immature observation window or zero denominator). Preserve NULL as N/A."
                        ),
                    }
                )

    return status, warnings
