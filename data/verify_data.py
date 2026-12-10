"""Verify all 4 embedded ground-truth credit storylines in data/credit_dw.duckdb."""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "credit_dw.duckdb"


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)

    print("=== 0. Monthly Credit Summary (check Oct FPD7 spike, Nov immaturity, Dec MTD) ===")
    print(con.execute("SELECT * FROM vw_monthly_credit_summary WHERE grant_month >= '2026-08'").df().to_string(index=False))

    print("\n=== 1. Storyline 1: Reloan Drop Attribution (2026-11 vs 2026-10) ===")
    reloan_mom = con.execute(
        """
        SELECT
            eligible_month,
            SUM(eligible_user_cnt) AS eligible_cnt,
            SUM(apply_7d_cnt) AS apply_cnt,
            SUM(approved_7d_cnt) AS approved_cnt,
            SUM(granted_7d_cnt) AS granted_cnt,
            ROUND(1.0 * SUM(apply_7d_cnt) / SUM(eligible_user_cnt), 4) AS apply_rate,
            ROUND(1.0 * SUM(approved_7d_cnt) / SUM(apply_7d_cnt), 4) AS approval_rate,
            ROUND(1.0 * SUM(granted_7d_cnt) / SUM(approved_7d_cnt), 4) AS grant_rate,
            ROUND(1.0 * SUM(granted_7d_cnt) / SUM(eligible_user_cnt), 4) AS reloan_7d_rate
        FROM dws_reloan_funnel
        WHERE eligible_month IN ('2026-09', '2026-10', '2026-11') AND is_7d_mature = TRUE
        GROUP BY eligible_month
        ORDER BY eligible_month
        """
    ).df()
    print(reloan_mom.to_string(index=False))

    print("\n-- Storyline 1 Mix & Rate Decomposition (by product_line x tenor_months) --")
    slice_df = con.execute(
        """
        SELECT
            eligible_month,
            product_line,
            tenor_months,
            SUM(eligible_user_cnt) AS elig,
            SUM(apply_7d_cnt) AS app,
            SUM(approved_7d_cnt) AS appr,
            SUM(granted_7d_cnt) AS grt
        FROM dws_reloan_funnel
        WHERE eligible_month IN ('2026-10', '2026-11') AND is_7d_mature = TRUE
        GROUP BY 1, 2, 3
        """
    ).df()
    piv = slice_df.pivot(index=["product_line", "tenor_months"], columns="eligible_month", values=["elig", "app", "appr", "grt"]).fillna(0)
    tot_oct = piv[("elig", "2026-10")].sum()
    tot_nov = piv[("elig", "2026-11")].sum()
    out = pd.DataFrame(index=piv.index)
    out["share_oct"] = piv[("elig", "2026-10")] / tot_oct
    out["share_nov"] = piv[("elig", "2026-11")] / tot_nov
    out["rate_oct"] = piv[("grt", "2026-10")] / piv[("elig", "2026-10")]
    out["rate_nov"] = piv[("grt", "2026-11")] / piv[("elig", "2026-11")]
    out["appr_oct"] = piv[("appr", "2026-10")] / piv[("app", "2026-10")]
    out["appr_nov"] = piv[("appr", "2026-11")] / piv[("app", "2026-11")]
    # Shapley / midpoint Mix-Rate decomposition:
    # delta_total = sum( (share_nov - share_oct)*(rate_oct + rate_nov)/2 + (rate_nov - rate_oct)*(share_oct + share_nov)/2 )
    overall_oct = piv[("grt", "2026-10")].sum() / tot_oct
    overall_nov = piv[("grt", "2026-11")].sum() / tot_nov
    # Center mix effect around baseline overall rate for interpretable slice contribution
    out["mix_effect_pp"] = (out["share_nov"] - out["share_oct"]) * ((out["rate_oct"] + out["rate_nov"]) / 2 - overall_oct) * 100
    out["rate_effect_pp"] = (out["rate_nov"] - out["rate_oct"]) * ((out["share_oct"] + out["share_nov"]) / 2) * 100
    out["total_pp"] = out["mix_effect_pp"] + out["rate_effect_pp"]
    print(f"Overall Reloan 7d Rate: Oct={overall_oct:.2%} -> Nov={overall_nov:.2%} (Delta={(overall_nov - overall_oct)*100:+.2f}pp)")
    print(f"Sum Mix Effect = {out['mix_effect_pp'].sum():+.2f}pp, Sum Rate Effect = {out['rate_effect_pp'].sum():+.2f}pp")
    print(out.sort_values("total_pp").round(4).to_string())

    print("\n=== 2. Storyline 2: FPD7 Deterioration & Estimated Profit Bridge (2026-10 vs 2026-09) ===")
    fpd_df = con.execute(
        """
        WITH base AS (
            SELECT
                o.grant_month,
                o.product_line,
                o.channel,
                o.loan_type,
                o.tenor_months,
                SUM(o.principal_amt) AS gmv,
                SUM(o.interest_fee_amt) AS gross_income,
                SUM(o.funding_cost_amt) AS funding_cost,
                AVG(o.fpd7_flag) AS fpd7_rate,
                AVG(p.growth_multiplier) AS gm,
                AVG(p.rollback_factor) AS rb
            FROM dwd_loan_orders o
            JOIN cfg_bad_debt_params p
              ON o.product_line = p.product_line
             AND o.loan_type = p.loan_type
             AND o.tenor_months = p.tenor_months
            WHERE o.grant_month IN ('2026-09', '2026-10') AND o.is_fpd7_mature = TRUE
            GROUP BY 1, 2, 3, 4, 5
        )
        SELECT
            grant_month,
            ROUND(SUM(gmv), 2) AS gmv,
            ROUND(SUM(gross_income), 2) AS gross_income,
            ROUND(SUM(funding_cost), 2) AS funding_cost,
            ROUND(SUM(gmv * fpd7_rate * gm * rb), 2) AS est_bad_debt,
            ROUND(SUM(gmv * fpd7_rate * gm * rb) / SUM(gmv), 4) AS est_final_loss_rate,
            ROUND(SUM(gross_income - funding_cost - gmv * fpd7_rate * gm * rb), 2) AS est_gross_profit_before_acq,
            ROUND(SUM(gross_income - funding_cost - gmv * fpd7_rate * gm * rb) / SUM(gmv), 4) AS est_ue_before_acq
        FROM base
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    print(fpd_df.to_string(index=False))

    print("\n-- Top C4_Affiliate new 3-month FPD7 spike check --")
    print(
        con.execute(
            """
            SELECT grant_month, channel, loan_type, tenor_months,
                   COUNT(*) AS cnt, ROUND(SUM(principal_amt), 0) AS gmv,
                   ROUND(AVG(fpd7_flag), 4) AS fpd7_rate
            FROM dwd_loan_orders
            WHERE grant_month IN ('2026-09', '2026-10')
              AND channel = 'C4_Affiliate' AND loan_type = 'new' AND tenor_months = 3
            GROUP BY 1, 2, 3, 4
            ORDER BY 1
            """
        ).df().to_string(index=False)
    )

    print("\n=== 3 & 4. Storyline 3 & 4: Immaturity, C5 Delay, P4_Lite Zero-Denom ===")
    print(con.execute("SELECT * FROM meta_pipeline_status").df().to_string(index=False))
    print(
        con.execute(
            """
            SELECT
                'Dec reloan immature rows' AS check_name,
                COUNT(*) AS cnt,
                SUM(CASE WHEN granted_7d_cnt IS NULL THEN 1 ELSE 0 END) AS null_cnt
            FROM dws_reloan_funnel
            WHERE eligible_date >= DATE '2026-12-02'
            UNION ALL
            SELECT
                'P4_Lite tenor 3 or 6 orders',
                COUNT(*),
                0
            FROM dwd_loan_orders
            WHERE product_line = 'P4_Lite' AND tenor_months IN (3, 6)
            UNION ALL
            SELECT
                'C5_PartnerAPI orders >= 2026-12-06',
                COUNT(*),
                0
            FROM dwd_loan_orders
            WHERE channel = 'C5_PartnerAPI' AND grant_date >= DATE '2026-12-06'
            """
        ).df().to_string(index=False)
    )
    con.close()


if __name__ == "__main__":
    main()
