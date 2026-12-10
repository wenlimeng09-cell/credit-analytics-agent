"""Generate a 100% synthetic, desensitized consumer-credit data warehouse in DuckDB.

Domain: NovaCredit (fictional consumer lending platform).
Date range: 2026-01-01 to 2026-12-08 (AS_OF_DATE = 2026-12-08; Dec is 8-day MTD).

Embedded Ground-Truth Business Storylines / Traps:
  1. Reloan Drop Attribution (2026-11 vs 2026-10):
     - Overall 7-day reloan rate drops ~4.0-4.5pp MoM (both months 100% 7d-mature).
     - Mix Effect (~ -2.3pp): P3_Growth eligible share expands from ~16% to ~30%.
     - Rate Effect (~ -1.8pp): P2_Core x tenor=3 approval rate drops ~78% -> ~63%
       while apply rate remains stable (~78%).
  2. FPD7 Deterioration & Profit Bridge (2026-10 vs 2026-09 mature cohorts):
     - C4_Affiliate scales up ~2.4x on new (first-loan) 3-month orders across P2_Core/P3_Growth,
       with FPD7 spiking from ~14% to ~28%.
     - Oct GMV and Gross Income grow MoM, but estimated final bad debt surges enough to
       pull Net Profit and UE down.
  3. Maturity Cutoff & MTD Traps (2026-11 FPD7 & 2026-12 MTD):
     - 2026-11 grants are only 3.3% mature for FPD7 (only Nov 1 reached grant_date + 37d).
       Nov 2-30 have fpd7_flag IS NULL.
     - 2026-12 is 8-day MTD (Dec 1-8): daily average GMV is slightly up vs Nov, so raw
       MTD GMV vs Nov full-month must NOT be misinterpreted as a business collapse.
     - 2026-12-02..08 reloan funnel rows are immature for 7-day conversion (NULL, not 0).
  4. Source Delay & Zero-Denominator Slices:
     - C5_PartnerAPI has no data for 2026-12-06..08 (ETL ingestion delay, status='DELAYED').
     - P4_Lite only offers tenor_months = 1 (zero rows for tenor 3 or 6 -> NO_DENOMINATOR).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

SEED = 20261209
AS_OF_DATE = date(2026, 12, 8)
START_DATE = date(2026, 1, 1)
C5_DELAY_START = date(2026, 12, 6)

DB_PATH = Path(__file__).resolve().parent / "credit_dw.duckdb"

PRODUCTS = ["P1_Prime", "P2_Core", "P3_Growth", "P4_Lite"]
CHANNELS = ["C1_Organic", "C2_SocialAds", "C3_Search", "C4_Affiliate", "C5_PartnerAPI"]
TENORS = [1, 3, 6]
RISK_TIERS = ["A", "B", "C", "D"]


def build_bad_debt_params() -> pd.DataFrame:
    """Create bad-debt forecast & unit-economics parameter table."""
    rows = []
    # (product_line, interest_fee_rate_by_tenor, funding_cost_rate, base_growth_mult, rollback_factor)
    product_cfg = {
        "P1_Prime": {
            "interest": {1: 0.085, 3: 0.165, 6: 0.255},
            "funding": {1: 0.012, 3: 0.028, 6: 0.048},
            "growth": {1: 1.05, 3: 1.25, 6: 1.45},
            "rollback": 0.90,
        },
        "P2_Core": {
            "interest": {1: 0.125, 3: 0.235, 6: 0.345},
            "funding": {1: 0.014, 3: 0.032, 6: 0.055},
            "growth": {1: 1.10, 3: 1.38, 6: 1.62},
            "rollback": 0.88,
        },
        "P3_Growth": {
            "interest": {1: 0.165, 3: 0.305, 6: 0.430},
            "funding": {1: 0.016, 3: 0.036, 6: 0.062},
            "growth": {1: 1.15, 3: 1.48, 6: 1.75},
            "rollback": 0.86,
        },
        "P4_Lite": {
            "interest": {1: 0.110},
            "funding": {1: 0.013},
            "growth": {1: 1.08},
            "rollback": 0.90,
        },
    }

    for product, cfg in product_cfg.items():
        for tenor in cfg["interest"]:
            for loan_type in ["new", "repeat"]:
                # Repeat loans have slightly lower growth multiplier (better roll-rate stability)
                gm = round(cfg["growth"][tenor] * (1.0 if loan_type == "new" else 0.92), 4)
                rb = round(cfg["rollback"] * (1.0 if loan_type == "new" else 0.96), 4)
                rows.append(
                    {
                        "product_line": product,
                        "loan_type": loan_type,
                        "tenor_months": tenor,
                        "interest_fee_rate": cfg["interest"][tenor],
                        "funding_cost_rate": cfg["funding"][tenor],
                        "growth_multiplier": gm,
                        "rollback_factor": rb,
                        "param_version": "v2026.12_conservative",
                    }
                )
    return pd.DataFrame(rows)


def generate_loan_orders(rng: np.random.Generator, params_df: pd.DataFrame) -> pd.DataFrame:
    """Generate ~70k synthetic loan orders with realistic credit & anomaly dynamics."""
    param_map = {
        (r.product_line, r.loan_type, r.tenor_months): (
            r.interest_fee_rate,
            r.funding_cost_rate,
            r.growth_multiplier,
            r.rollback_factor,
        )
        for r in params_df.itertuples(index=False)
    }

    all_dates = [START_DATE + timedelta(days=i) for i in range((AS_OF_DATE - START_DATE).days + 1)]
    chunks = []
    order_seq = 1

    # Base daily orders per product
    base_daily = {
        "P1_Prime": 42,
        "P2_Core": 92,
        "P3_Growth": 40,
        "P4_Lite": 16,
    }
    base_ticket = {
        ("P1_Prime", "new"): 420.0,
        ("P1_Prime", "repeat"): 620.0,
        ("P2_Core", "new"): 260.0,
        ("P2_Core", "repeat"): 390.0,
        ("P3_Growth", "new"): 150.0,
        ("P3_Growth", "repeat"): 220.0,
        ("P4_Lite", "new"): 95.0,
        ("P4_Lite", "repeat"): 130.0,
    }
    base_fpd7 = {
        ("P1_Prime", "new"): 0.072,
        ("P1_Prime", "repeat"): 0.042,
        ("P2_Core", "new"): 0.135,
        ("P2_Core", "repeat"): 0.078,
        ("P3_Growth", "new"): 0.235,
        ("P3_Growth", "repeat"): 0.145,
        ("P4_Lite", "new"): 0.115,
        ("P4_Lite", "repeat"): 0.068,
    }

    for dt in all_dates:
        m = dt.month
        # Gentle organic growth over the year (+1.2% per month), slight Dec lift
        season_factor = 1.0 + 0.012 * (m - 1) + (0.025 if m == 12 else 0.0)
        # Weekend slight dip
        dow_factor = 0.92 if dt.weekday() >= 5 else 1.03

        for prod in PRODUCTS:
            expected_n = base_daily[prod] * season_factor * dow_factor
            # Storyline 2: Oct scale-up on P2_Core & P3_Growth via C4_Affiliate
            if m == 10 and prod == "P3_Growth":
                expected_n *= 1.38
            elif m == 10 and prod == "P2_Core":
                expected_n *= 1.15
            # Storyline 1 consistency: Nov P3_Growth remains elevated
            elif m >= 11 and prod == "P3_Growth":
                expected_n *= 1.25

            n = int(rng.poisson(expected_n))
            if n == 0:
                continue

            # Channel probabilities
            if prod == "P1_Prime":
                ch_probs = np.array([0.36, 0.28, 0.22, 0.06, 0.08])
            elif prod == "P2_Core":
                ch_probs = np.array([0.22, 0.34, 0.20, 0.14, 0.10])
                if m == 10:
                    ch_probs = np.array([0.18, 0.27, 0.16, 0.30, 0.09])
            elif prod == "P3_Growth":
                ch_probs = np.array([0.14, 0.32, 0.16, 0.26, 0.12])
                if m == 10:
                    ch_probs = np.array([0.09, 0.22, 0.11, 0.49, 0.09])
            else:  # P4_Lite
                ch_probs = np.array([0.30, 0.35, 0.15, 0.10, 0.10])

            # Storyline 4: C5_PartnerAPI delayed starting 2026-12-06 -> missing records
            if dt >= C5_DELAY_START:
                c5_drop_share = ch_probs[4]
                n = max(1, int(round(n * (1.0 - c5_drop_share))))
                ch_probs = ch_probs[:4] / ch_probs[:4].sum()
                ch_choices = CHANNELS[:4]
            else:
                ch_choices = CHANNELS

            channels = rng.choice(ch_choices, size=n, p=ch_probs)

            # Loan type (new vs repeat)
            repeat_share = {"P1_Prime": 0.64, "P2_Core": 0.56, "P3_Growth": 0.42, "P4_Lite": 0.48}[prod]
            is_c4 = channels == "C4_Affiliate"
            p_repeat = np.where(is_c4 & (m == 10), repeat_share * 0.45, repeat_share)
            loan_types = np.where(rng.random(n) < p_repeat, "repeat", "new")

            # Tenor distribution (P4_Lite is strictly tenor=1 -> Storyline 4 zero-denom slice)
            if prod == "P4_Lite":
                tenors = np.ones(n, dtype=int)
            else:
                base_t = {
                    "P1_Prime": [0.22, 0.48, 0.30],
                    "P2_Core": [0.28, 0.52, 0.20],
                    "P3_Growth": [0.35, 0.50, 0.15],
                }[prod]
                tenors = rng.choice(TENORS, size=n, p=base_t)
                # In Oct, C4_Affiliate new loans heavily skewed to tenor=3
                if m == 10:
                    mask_c4_new = is_c4 & (loan_types == "new")
                    if mask_c4_new.any():
                        tenors[mask_c4_new] = rng.choice(
                            TENORS, size=int(mask_c4_new.sum()), p=[0.12, 0.78, 0.10]
                        )

            # Risk tier
            tier_probs = {
                "P1_Prime": [0.48, 0.36, 0.13, 0.03],
                "P2_Core": [0.18, 0.42, 0.29, 0.11],
                "P3_Growth": [0.05, 0.20, 0.42, 0.33],
                "P4_Lite": [0.22, 0.44, 0.26, 0.08],
            }[prod]
            tiers = rng.choice(RISK_TIERS, size=n, p=tier_probs)

            # Principal amount (USD)
            mean_ticket = np.array([base_ticket[(prod, lt)] for lt in loan_types])
            tenor_ticket_mult = np.where(tenors == 1, 0.78, np.where(tenors == 3, 1.05, 1.35))
            principals = np.round(
                np.clip(rng.normal(mean_ticket * tenor_ticket_mult, mean_ticket * 0.15), 40.0, 2000.0),
                2,
            )

            # Interest & funding cost from parameter map
            int_rates = np.array([param_map[(prod, lt, int(t))][0] for lt, t in zip(loan_types, tenors)])
            fund_rates = np.array([param_map[(prod, lt, int(t))][1] for lt, t in zip(loan_types, tenors)])
            growth_mults = np.array([param_map[(prod, lt, int(t))][2] for lt, t in zip(loan_types, tenors)])
            rollbacks = np.array([param_map[(prod, lt, int(t))][3] for lt, t in zip(loan_types, tenors)])

            interest_fee_amt = np.round(principals * int_rates, 2)
            funding_cost_amt = np.round(principals * fund_rates, 2)

            # FPD7 probability
            p_fpd7 = np.array([base_fpd7[(prod, lt)] for lt in loan_types])
            ch_risk_mult = np.where(
                channels == "C1_Organic",
                0.82,
                np.where(
                    channels == "C3_Search",
                    0.94,
                    np.where(channels == "C4_Affiliate", 1.15, 1.0),
                ),
            )
            tenor_risk_mult = np.where(tenors == 1, 0.88, np.where(tenors == 3, 1.04, 1.14))
            p_fpd7 = p_fpd7 * ch_risk_mult * tenor_risk_mult

            # Storyline 2: Oct C4_Affiliate new 3-month loans experience sharp FPD7 spike (~28-38%)
            if m == 10:
                spike_mask = (channels == "C4_Affiliate") & (loan_types == "new") & (tenors == 3)
                p_fpd7 = np.where(spike_mask, np.minimum(0.45, p_fpd7 * 2.15), p_fpd7)
                # Slight spillover on C4_Affiliate new 1m/6m in Oct
                spill_mask = (channels == "C4_Affiliate") & (loan_types == "new") & (tenors != 3)
                p_fpd7 = np.where(spill_mask, np.minimum(0.40, p_fpd7 * 1.35), p_fpd7)

            p_fpd7 = np.clip(p_fpd7, 0.01, 0.60)

            # Maturity flags (first_due = grant_date + 30d; FPD7 matures at +37d)
            first_due = dt + timedelta(days=30)
            fpd7_mature_dt = dt + timedelta(days=37)
            is_fpd7_mature = fpd7_mature_dt <= AS_OF_DATE
            is_mob1_mature = (dt + timedelta(days=60)) <= AS_OF_DATE
            is_mob3_mature = (dt + timedelta(days=120)) <= AS_OF_DATE

            if is_fpd7_mature:
                fpd7_raw = (rng.random(n) < p_fpd7).astype(int)
                fpd7_col = pd.Series(fpd7_raw, dtype="Int64")
            else:
                fpd7_raw = np.zeros(n, dtype=int)
                fpd7_col = pd.Series([pd.NA] * n, dtype="Int64")

            if is_mob1_mature:
                # MOB1 D7 correlates with FPD7 + additional cure/roll dynamics
                p_mob1 = np.clip(p_fpd7 * growth_mults * 0.86, 0.01, 0.65)
                mob1_col = pd.Series((rng.random(n) < p_mob1).astype(int), dtype="Int64")
            else:
                mob1_col = pd.Series([pd.NA] * n, dtype="Int64")

            if is_mob3_mature:
                p_mob3 = np.clip(p_fpd7 * growth_mults * rollbacks, 0.01, 0.65)
                mob3_raw = (rng.random(n) < p_mob3).astype(int)
                mob3_col = pd.Series(mob3_raw, dtype="Int64")
                actual_bad_col = np.round(principals * mob3_raw * rng.uniform(0.85, 1.0, size=n), 2)
            else:
                mob3_col = pd.Series([pd.NA] * n, dtype="Int64")
                actual_bad_col = np.full(n, np.nan)

            order_ids = [f"ORD{dt.strftime('%Y%m%d')}{order_seq + i:06d}" for i in range(n)]
            user_ids = [f"U{rng.integers(100000, 999999)}" for _ in range(n)]
            order_seq += n

            chunks.append(
                pd.DataFrame(
                    {
                        "order_id": order_ids,
                        "user_id": user_ids,
                        "grant_date": dt,
                        "grant_month": dt.strftime("%Y-%m"),
                        "product_line": prod,
                        "channel": channels,
                        "loan_type": loan_types,
                        "tenor_months": tenors,
                        "risk_tier": tiers,
                        "principal_amt": principals,
                        "interest_fee_amt": interest_fee_amt,
                        "funding_cost_amt": funding_cost_amt,
                        "first_due_date": first_due,
                        "fpd7_mature_date": fpd7_mature_dt,
                        "is_fpd7_mature": is_fpd7_mature,
                        "fpd7_flag": fpd7_col,
                        "is_mob1_mature": is_mob1_mature,
                        "mob1_d7_flag": mob1_col,
                        "is_mob3_mature": is_mob3_mature,
                        "mob3_d7_flag": mob3_col,
                        "actual_bad_principal_amt": actual_bad_col,
                    }
                )
            )

    return pd.concat(chunks, ignore_index=True)


def generate_reloan_funnel(rng: np.random.Generator) -> pd.DataFrame:
    """Generate daily reloan cohort funnel with embedded Storyline 1, 3, 4."""
    all_dates = [START_DATE + timedelta(days=i) for i in range((AS_OF_DATE - START_DATE).days + 1)]
    rows = []

    # Base eligible users per day by product_line
    prod_base_elig = {
        "P1_Prime": 75,
        "P2_Core": 140,
        "P3_Growth": 45,
        "P4_Lite": 22,
    }
    # Base funnel conversion rates: (apply_rate, approval_rate, grant_given_approved_rate, avg_ticket)
    prod_funnel = {
        "P1_Prime": (0.83, 0.88, 0.93, 620.0),  # ~67.9% overall reloan rate
        "P2_Core": (0.78, 0.78, 0.92, 390.0),   # ~56.0% overall reloan rate
        "P3_Growth": (0.68, 0.56, 0.87, 220.0), # ~33.1% overall reloan rate
        "P4_Lite": (0.74, 0.74, 0.91, 130.0),   # ~49.8% overall reloan rate
    }
    ch_weights = {
        "C1_Organic": 0.25,
        "C2_SocialAds": 0.30,
        "C3_Search": 0.18,
        "C4_Affiliate": 0.17,
        "C5_PartnerAPI": 0.10,
    }

    for dt in all_dates:
        m = dt.month
        is_7d_mature = (dt + timedelta(days=7)) <= AS_OF_DATE

        for prod in PRODUCTS:
            tenors_for_prod = [1] if prod == "P4_Lite" else TENORS
            tenor_weights = {1: 1.0} if prod == "P4_Lite" else {1: 0.25, 3: 0.55, 6: 0.20}

            # Storyline 1 (Mix Effect): In Nov 2026 (and Dec MTD), P3_Growth eligible volume jumps ~2.2x
            elig_scale = 1.0
            if prod == "P3_Growth" and m >= 11:
                elig_scale = 2.25

            for ch in CHANNELS:
                # Storyline 4: C5_PartnerAPI delayed starting 2026-12-06
                if ch == "C5_PartnerAPI" and dt >= C5_DELAY_START:
                    continue

                for tenor in tenors_for_prod:
                    mean_elig = prod_base_elig[prod] * elig_scale * ch_weights[ch] * tenor_weights[tenor]
                    elig_cnt = int(rng.poisson(max(1.0, mean_elig)))
                    if elig_cnt == 0:
                        continue

                    apply_r, appr_r, grant_r, ticket = prod_funnel[prod]

                    # Channel mild quality adjustments
                    if ch == "C1_Organic":
                        appr_r = min(0.95, appr_r + 0.03)
                    elif ch == "C4_Affiliate":
                        appr_r = max(0.35, appr_r - 0.04)

                    # Storyline 1 (Rate Effect): In Nov 2026, P2_Core x tenor=3 approval rate drops sharply
                    # while apply_rate & grant_given_approved_rate stay flat!
                    if prod == "P2_Core" and tenor == 3 and m >= 11:
                        appr_r = appr_r - 0.155  # ~78% -> ~62.5%

                    if is_7d_mature:
                        apply_cnt = int(rng.binomial(elig_cnt, np.clip(apply_r, 0.05, 0.99)))
                        appr_cnt = int(rng.binomial(apply_cnt, np.clip(appr_r, 0.05, 0.99)))
                        grant_cnt = int(rng.binomial(appr_cnt, np.clip(grant_r, 0.05, 0.99)))
                        gmv = round(grant_cnt * ticket * float(rng.uniform(0.95, 1.05)), 2)
                    else:
                        # Storyline 3: immature 7-day window -> NULL (never 0!)
                        apply_cnt = None
                        appr_cnt = None
                        grant_cnt = None
                        gmv = None

                    rows.append(
                        {
                            "eligible_date": dt,
                            "eligible_month": dt.strftime("%Y-%m"),
                            "product_line": prod,
                            "channel": ch,
                            "tenor_months": tenor,
                            "eligible_user_cnt": elig_cnt,
                            "is_7d_mature": is_7d_mature,
                            "apply_7d_cnt": apply_cnt,
                            "approved_7d_cnt": appr_cnt,
                            "granted_7d_cnt": grant_cnt,
                            "granted_7d_gmv_usd": gmv,
                        }
                    )

    df = pd.DataFrame(rows)
    for col in ["apply_7d_cnt", "approved_7d_cnt", "granted_7d_cnt"]:
        df[col] = df[col].astype("Int64")
    return df


def generate_channel_cost(rng: np.random.Generator, orders_df: pd.DataFrame) -> pd.DataFrame:
    """Generate daily channel acquisition cost aligned with new-loan volume."""
    new_orders = (
        orders_df[orders_df["loan_type"] == "new"]
        .groupby(["grant_date", "grant_month", "channel", "product_line"], as_index=False)
        .agg(new_granted_cnt=("order_id", "count"))
        .rename(columns={"grant_date": "stat_date", "grant_month": "stat_month"})
    )

    cpa_base = {
        "C1_Organic": 1.2,
        "C2_SocialAds": 14.5,
        "C3_Search": 12.0,
        "C4_Affiliate": 16.5,
        "C5_PartnerAPI": 13.0,
    }
    prod_mult = {"P1_Prime": 1.15, "P2_Core": 1.0, "P3_Growth": 0.82, "P4_Lite": 0.65}

    cpa_vals = []
    spend_vals = []
    for r in new_orders.itertuples(index=False):
        base = cpa_base[r.channel] * prod_mult[r.product_line]
        # Slight CPA inflation on C4_Affiliate in Oct during aggressive scale-up
        if r.channel == "C4_Affiliate" and r.stat_month == "2026-10":
            base *= 1.18
        cpa = round(float(max(0.5, rng.normal(base, base * 0.08))), 2)
        cpa_vals.append(cpa)
        spend_vals.append(round(cpa * r.new_granted_cnt, 2))

    new_orders["cpa_usd"] = cpa_vals
    new_orders["ad_spend_usd"] = spend_vals
    return new_orders


def build_pipeline_status() -> pd.DataFrame:
    """Create pipeline freshness & metadata table for Guardrails and Data Health dashboard."""
    rows = []
    for ch in CHANNELS:
        if ch == "C5_PartnerAPI":
            rows.append(
                {
                    "table_name": "dwd_loan_orders",
                    "channel": ch,
                    "as_of_date": AS_OF_DATE,
                    "latest_data_date": date(2026, 12, 5),
                    "lag_days": 3,
                    "status": "DELAYED",
                    "note": "Partner API SFTP drop delayed since 2026-12-06; do not treat missing dates as 0 GMV.",
                }
            )
        else:
            rows.append(
                {
                    "table_name": "dwd_loan_orders",
                    "channel": ch,
                    "as_of_date": AS_OF_DATE,
                    "latest_data_date": AS_OF_DATE,
                    "lag_days": 0,
                    "status": "HEALTHY",
                    "note": "Up to date through AS_OF_DATE.",
                }
            )
    return pd.DataFrame(rows)


def main(db_path: Path | None = None) -> None:
    """Build the seeded warehouse and atomically publish it at the requested path."""
    db_path = DB_PATH if db_path is None else db_path
    rng = np.random.default_rng(SEED)
    print(f"Generating synthetic credit data warehouse (AS_OF_DATE={AS_OF_DATE})...")

    params_df = build_bad_debt_params()
    orders_df = generate_loan_orders(rng, params_df)
    reloan_df = generate_reloan_funnel(rng)
    cost_df = generate_channel_cost(rng, orders_df)
    status_df = build_pipeline_status()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db_path.parent) as staging_dir:
        staged = Path(staging_dir) / db_path.name
        with duckdb.connect(str(staged)) as con:
            con.execute("CREATE TABLE cfg_bad_debt_params AS SELECT * FROM params_df")
            con.execute("CREATE TABLE dwd_loan_orders AS SELECT * FROM orders_df")
            con.execute("CREATE TABLE dws_reloan_funnel AS SELECT * FROM reloan_df")
            con.execute("CREATE TABLE dim_channel_cost AS SELECT * FROM cost_df")
            con.execute("CREATE TABLE meta_pipeline_status AS SELECT * FROM status_df")

            con.execute(
                """
                CREATE VIEW vw_monthly_credit_summary AS
                SELECT
                    o.grant_month,
                    COUNT(*) AS order_cnt,
                    COUNT(DISTINCT o.grant_date) AS elapsed_days,
                    ROUND(SUM(o.principal_amt), 2) AS gmv_usd,
                    ROUND(SUM(o.principal_amt) / COUNT(DISTINCT o.grant_date), 2) AS daily_avg_gmv_usd,
                    ROUND(SUM(CASE WHEN o.loan_type = 'new' THEN o.principal_amt ELSE 0 END), 2) AS new_gmv_usd,
                    ROUND(SUM(CASE WHEN o.loan_type = 'repeat' THEN o.principal_amt ELSE 0 END), 2) AS repeat_gmv_usd,
                    SUM(CASE WHEN o.is_fpd7_mature THEN 1 ELSE 0 END) AS fpd7_mature_cnt,
                    ROUND(1.0 * SUM(CASE WHEN o.is_fpd7_mature THEN 1 ELSE 0 END) / COUNT(*), 4) AS fpd7_maturity_coverage,
                    CASE
                        WHEN 1.0 * SUM(CASE WHEN o.is_fpd7_mature THEN 1 ELSE 0 END) / COUNT(*) >= 0.5
                        THEN ROUND(AVG(CASE WHEN o.is_fpd7_mature THEN o.fpd7_flag END), 4)
                        ELSE NULL
                    END AS mature_fpd7_rate
                FROM dwd_loan_orders o
                GROUP BY o.grant_month
                ORDER BY o.grant_month;
                """
            )
        # Publish only after DuckDB has checkpointed and closed the staged file.
        staged.replace(db_path)

    print(f"Saved DuckDB database to: {db_path}")
    print(f"  cfg_bad_debt_params : {len(params_df):,} rows")
    print(f"  dwd_loan_orders     : {len(orders_df):,} rows")
    print(f"  dws_reloan_funnel   : {len(reloan_df):,} rows")
    print(f"  dim_channel_cost    : {len(cost_df):,} rows")
    print(f"  meta_pipeline_status: {len(status_df):,} rows")


if __name__ == "__main__":
    main()
