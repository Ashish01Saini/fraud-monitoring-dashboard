"""
Fraud / Anomaly Monitoring Capstone Project 

This ETL pipeline performs:
1. Data cleaning and validation
2. Feature engineering (transaction, user, network level)
3. Fraud risk scoring (0-100 scale)
4. Risk categorization
5. Generation of curated analytical tables

Environment : fraud_env
"""
#===============================
# 1. Import Required Libraries
#===============================

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
import logging

#===============================
# 2. Configure Project Paths
#===============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw")
CURATED_DATA_PATH = os.path.join(BASE_DIR, "data", "curated")

#==============================
# 3. Logging configuration 
#==============================

LOG_PATH = os.path.join(BASE_DIR, "etl_pipeline.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

logger.info("ETL Pipeline Started Successfully")
logger.info(f"Base Directory: {BASE_DIR}")
logger.info(f"Raw Data Path: {RAW_DATA_PATH}")
logger.info(f"Curated Path: {CURATED_DATA_PATH}")

#===============================
# 4. Validate Raw Files Exist
#===============================

required_files = [
    "users.csv",
    "sessions.csv",
    "orders.csv",
    "order_items.csv",
    "payments.csv",
    "shipments.csv",
    "refunds.csv",
    "coupons.csv",
    "products.json",
    "meta.json"
]

for file in required_files:
    full_path = os.path.join(RAW_DATA_PATH, file)
    if os.path.exists(full_path):
        logger.info(f"{file} Found.")
    else:
        logger.error(f"{file} NOT Found.")
        raise FileNotFoundError(f"{file} missing in raw data folder")

#===============================
# 5. Load Raw Data Function
#===============================

def load_raw_data():
    """
    Loads all raw input datasets into pandas DataFrames.

    Returns:
       dict:  dictionary containing all raw tables.
    """
    data = {}

    data["users"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "users.csv"))
    data["sessions"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "sessions.csv"))
    data["orders"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "orders.csv"))
    data["order_items"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "order_items.csv"))
    data["payments"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "payments.csv"))
    data["shipments"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "shipments.csv"))
    data["refunds"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "refunds.csv"))
    data["coupons"] = pd.read_csv(os.path.join(RAW_DATA_PATH, "coupons.csv"))

    with open(os.path.join(RAW_DATA_PATH, "products.json"), "r") as f:
        data["products"] = pd.DataFrame(json.load(f))

    with open(os.path.join(RAW_DATA_PATH, "meta.json"), "r") as f:
        data["meta"] = json.load(f)
    logger.info("All raw datasets loaded successfully")

    return data  

#===============================
# 6. Data Quality Audit Function 
#===============================

def audit_dataframe(name, df):
    """
    Performs basic data quality checks:
    - Shape
    - Data types
    - Missing values
    - Duplicate rows
    """
    logger.info("\n" + "="*60)
    logger.info(f"DATA AUDIT REPORT: {name}")
    logger.info("="*60)

    # Basic Info
    logger.info("\nShape:")
    logger.info(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    logger.info("\nColumns:")
    logger.info(list(df.columns))

    logger.info("\nData Types:")
    logger.info(df.dtypes)

    logger.info("\nMissing Values (per column):")
    logger.info(df.isnull().sum())

    logger.info("\nTotal Duplicate Rows:")
    logger.info(df.duplicated().sum())

#===============================
# 7. Remove Exact Duplicates
#===============================

def remove_exact_duplicates(name, df):

    before = df.shape[0]
    df_cleaned = df.drop_duplicates()
    after = df_cleaned.shape[0]

    logger.info(f"\n{name}: Removed {before - after} exact duplicate rows.")

    return df_cleaned    

#=================================
# 8. Business Key Duplicate Check
#=================================

def check_business_key_duplicates(name, df, key_column):

    if key_column not in df.columns:
        logger.warning(f"{name}: Key column '{key_column}' not found.")
        return
    
    duplicate_count = df.duplicated(subset=[key_column]).sum()

    logger.info(f"{name}: {duplicate_count} business-key duplicate rows found on '{key_column}'.")

#===============================
# 9. Missing Value Summary
#===============================

def missing_value_report(name, df):

    logger.info("\n" + "-"*50)
    logger.info(f"MISSING VALUE REPORT: {name}")
    logger.info("-"*50)

    total_rows = df.shape[0]

    missing_count = df.isnull().sum()
    missing_percent = (missing_count / total_rows) * 100

    report = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percent": missing_percent
    })

    report = report[report["Missing_Count"] > 0]

    if report.empty:
        logger.info("No Missing values Found.")
    else:
        logger.info(report.sort_values(by="Missing_Percent", ascending=False))

#===============================
# 10. Date Column Parsing
#===============================

def parse_datetime_columns(name, df):

    logger.info(f"\nParsing Datetime Columns For {name}...")

    for col in df.columns:
        if "ts" in col or "date" in col:
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
                logger.info(f"Converted Column '{col}' to datetime.")
            except Exception as e:
                logger.error(f"Failed to convert '{col}': {e}")
    return df 


#=====================================
# 11. Resolve Business-Key Duplicates
#=====================================

def resolve_business_key_duplicates(name, df, key_column, timestamp_column=None):
    if key_column not in df.columns:
        logger.warning(f"{name}: Key column '{key_column}' not found. Skipping resolution.")
        return df
    
    before = df.shape[0]

    if timestamp_column and timestamp_column in df.columns:
        df = df.sort_values(by=timestamp_column)
        df = df.drop_duplicates(subset=[key_column], keep="last")
    else:
        df = df.drop_duplicates(subset=[key_column], keep="first")

    after = df.shape[0]

    logger.info(f"{name}: Removed {before - after} business-key duplicate rows based on '{key_column}'.")

    return df        


#=================================
# 12. Categorical Standardization
#=================================

def standardize_categorical_columns(name, df):
    
    logger.info(f"\nStandardizing categorical columns for {name}...")

    exclude_cols = ["user_id", "order_id", "session_id",
                    "payment_id", "refund_id", "coupon_id", "product_id"]

    for col in df.columns:

        if df[col].dtype == "object" and col not in exclude_cols:
            #Preserve nulls
            df[col] = df[col].where(df[col].isna(), df[col].str.strip().str.lower())

    return df

#=================================
# 13. Foreign Key Integrity Check
#=================================

def check_foreign_key(child_name, child_df, child_key,
                      parent_name, parent_df, parent_key):
    
    logger.info(f"\nChecking FK: {child_name}.{child_key} {parent_name}.{parent_key}")

    if child_key not in child_df.columns:
        logger.warning(f"{child_key} not found in {child_name}")
        return
    
    if parent_key not in parent_df.columns:
        logger.info(f"{parent_key} not found in {parent_name}")
        return
    
    # Ignore null keys
    valid_rows = child_df[child_key].notna()

    invalid_mask = valid_rows & ~child_df[child_key].isin(parent_df[parent_key])

    missing_rows = invalid_mask.sum()

    if missing_rows > 0:
        logger.warning(f"Invalid Foreign key rows (excluding NULLS): {missing_rows}")
    else:
        logger.info("Foreign key integrity valid.")

#===============================
# 14. Missing Value Handling
#===============================

def handle_missing_values(data):

    logger.info("Applying Missing Value Handling Strategy.")

    #------ Orders -------
    if "coupon_id" in data["orders"].columns:
        data["orders"]["coupon_id"] = data["orders"]["coupon_id"].fillna("no_coupon")

    #------ Coupons ------
    if "allowed_category" in data["coupons"].columns:
        data["coupons"]["allowed_category"] = data["coupons"]["allowed_category"].fillna("all")

    return data

#==============================
# 15. Feature Engineering
#==============================
""" 
Creates transaction-level fraud signals such as:
- Guest flag
- COD flag
- High value order
- Late night transaction
- Payment failure indicators
"""

def create_features(data):

    logger.info("Creating Fraud Detection Features...")

    #----------------------------
    # 1. Guest Order Flag
    #----------------------------

    if "user_id" in data ["orders"].columns:
        data["orders"]["guest_order_flag"] = (
            data["orders"]["user_id"].isna()
        ).astype(int)

    #----------------------------
    # 2. Guest Session Flag
    #----------------------------

    if "user_id" in data ["sessions"].columns:
        data["sessions"]["guest_session_flag"] = (
            data["sessions"]["user_id"].isna()
        ).astype(int)

    #-----------------------------
    # 3. Payment Failed Flag
    #-----------------------------

    if "payment_status" in data ["payments"].columns:
        data["payments"]["payment_failed_flag"] = (
            data["payments"]["payment_status"] == "failed"
        ).astype(int)

    #-----------------------------
    # 4. RTO Flag 
    #-----------------------------

    if "rto_ts" in data["shipments"].columns:
        data["shipments"]["rto_flag"] = (
            data["shipments"]["rto_ts"].notna()
        ).astype(int)

    logger.info("Basic fraud flags created successfully.")    

    #------------------------------
    # 5. COD Flag
    #------------------------------

    if "payment_method" in data["orders"].columns:
        data["orders"]["cod_flag"] = (
            data["orders"]["payment_method"] =="cod"
        ).astype(int)

    #-------------------------------
    # 6. High Value Order Flag
    #-------------------------------

    if "net_amount" in data["orders"].columns:
        high_value_threshold = data["orders"]["net_amount"].quantile(0.95)
        data["orders"]["high_value_order_flag"] = (
            data["orders"]["net_amount"] > high_value_threshold
        ).astype(int)

        logger.info(f"High value threshold calculated:{high_value_threshold}")

    #--------------------------------
    # 7. High Discount Behavior Flag
    #--------------------------------

    if "gross_amount" in data["orders"].columns and "discount_amount" in data["orders"].columns:

        data["orders"]["coupon_discount_pct"] = (
            data["orders"]["discount_amount"] /
            data["orders"]["gross_amount"].replace(0, np.nan)
        )

        data["orders"]["coupon_discount_pct"] = \
        data["orders"]["coupon_discount_pct"].fillna(0)
        
        high_discount_threshold = data["orders"]["coupon_discount_pct"].quantile(0.90)

        data["orders"]["high_discount_flag"] = (
            data["orders"]["coupon_discount_pct"] > high_discount_threshold
        ).astype(int)

        logger.info(f"High discount threshold calculated: {high_discount_threshold}")

    #--------------------------------
    # 8. Refund Ratio Behavior Flag
    #--------------------------------

    refund_data = data["refunds"][["order_id", "refund_amount"]]

    data["orders"] = data["orders"].merge(
        refund_data,
        on="order_id",
        how="left"
    )

    data["orders"]["refund_amount"] = \
        data["orders"]["refund_amount"].fillna(0)

    data["orders"]["refund_ratio"] = np.where(
        data["orders"]["net_amount"] > 0,
        data["orders"]["refund_amount"] / 
        data["orders"]["net_amount"],
        0
    )

    data["orders"]["high_refund_ratio_flag"] = (
        data["orders"]["refund_ratio"] > 0.8
    ).astype(int)    


    #--------------------------------
    # 9. New User Order Flag 
    #--------------------------------

    user_first_order = (
        data["orders"]
        .groupby("user_id")["order_ts"]
        .min()
        .reset_index()
        .rename(columns={"order_ts": "first_order_ts"})
    )

    data["orders"] = data["orders"].merge(
        user_first_order,
        on="user_id",
        how="left"
    )

    data["orders"]["new_user_flag"] = (
        data["orders"]["order_ts"] ==
        data["orders"]["first_order_ts"]
    ).astype(int)

    #--------------------------------
    # 10. Very New User Flag (<=1 day)
    #--------------------------------

    data["orders"]["very_new_user_flag"] = (
        (data["orders"]["order_ts"] - data["orders"]["first_order_ts"])
        .dt.days <= 1
    ).astype(int)        

    #--------------------------------
    # 11. Late Night Order Flag
    #--------------------------------

    if "order_ts" in data["orders"].columns:
        data["orders"]["order_hour"] = data["orders"]["order_ts"].dt.hour

        data["orders"]["late_night_order_flag"] =(
            data["orders"]["order_hour"].between(0, 5)
        ).astype(int)

    #----------------------------------
    # 12. Multiple Payment Attempt Flag
    #----------------------------------

    if "attempt_no" in data ["payments"].columns:
        data["payments"]["multi_attempt_payment_flag"] = (
            data["payments"]["attempt_no"] > 1
        ).astype(int)

    logger.info("Transaction-level fraud features created successfully.")                

    return data


#====================================
# 16. User-Level Feature Engineering
#====================================
"""
Creates user-level behavioral risk metrics.

Captures:
- Total orders
- Spending behavior
- RTO rate
- Payment failure rate
"""

def create_user_aggregates(data):

    logger.info("Creating User-Level Aggregated Features...")

    #--------------------------------
    # 1. Total Orders Per User 
    #--------------------------------

    user_orders = (
        data["orders"]
        .groupby("user_id")
        .agg(
            user_total_orders=("order_id", "count"),
            user_total_spend=("net_amount", "sum"),
            user_avg_order_value=("net_amount", "mean"),
            user_high_value_orders=("high_value_order_flag", "sum"),
        )
        .reset_index()
    )

    # Ratio calculation 

    user_orders["user_high_value_order_ratio"] = (
        user_orders["user_high_value_orders"] /
        user_orders["user_total_orders"]
    )

    #---------------------------
    # 2. RTO Rate Per User
    #---------------------------
    shipment_user = data["shipments"].merge(
        data["orders"][["order_id", "user_id"]],
        on="order_id",
        how="left"
    )

    user_rto = (
        shipment_user
        .groupby("user_id")
        .agg(
            total_shipments=("order_id", "count"),
            total_rto=("rto_flag", "sum")
        )
        .reset_index()
    )

    user_rto["user_rto_rate"] = (
        user_rto["total_rto"] / 
        user_rto["total_shipments"]
    )

    #---------------------------
    # 3. Failed Payment Rate
    #---------------------------

    payment_user = data["payments"].merge(
        data["orders"][["order_id", "user_id"]],
        on="order_id",
        how="left"
    )

    user_pay = (
        payment_user
        .groupby("user_id")
        .agg(
            total_payments=("payment_id", "count"),
            failed_payments = ("payment_failed_flag", "sum")
        )
        .reset_index()
    )

    user_pay["user_failed_payment_rate"] = (
        user_pay["failed_payments"] /
        user_pay["total_payments"]
    )

    #---------------------------
    # Merge All User Aggregates
    #---------------------------

    user_features = (
        user_orders
        .merge(user_rto[["user_id", "user_rto_rate"]], on="user_id", how="left")
        .merge(user_pay[["user_id", "user_failed_payment_rate"]], on="user_id", how="left")
    )

    logger.info("User-level aggregated features created successfully.")

    data["user_features"] = user_features

    return data


#======================================
# 17. Multi-Coupon Abuse Detection
#======================================
"""
Identifies users who use unusually high number of distinct coupons.

Signal:
- unique_coupon_count
- multi_coupon_user_flag

Helps detect coupon abuse behavior.
"""

def create_multi_coupon_feature(data):

    logger.info("Creating Multi-Coupon Abuse Features...")

    orders = data["orders"].copy()

    # Count distinct coupons per user
    coupon_usage = (
        orders[orders["coupon_id"].notna()]
        .groupby("user_id")
        .agg(
            unique_coupon_count=("coupon_id", "nunique")
        )
        .reset_index()
    )

    # Merge back 
    orders = orders.merge(
        coupon_usage,
        on="user_id",
        how="left"
    )

    orders["unique_coupon_count"] = \
        orders["unique_coupon_count"].fillna(0)
    
    # Flag abusive users (threshold >= 4 distinct coupons)
    orders["multi_coupon_user_flag"] = (
        orders["unique_coupon_count"] >= 4
    ).astype(int)

    data["orders"] = orders

    logger.info("Multi-Coupon abuse features created successfully.")

    return data

#======================================
# 18. Payment Failure Depth Feature
#======================================
"""
Calculates number of failed payment attempts before first success
at order level.

High failure depth indicates possible card testing behavior.
"""

def create_payment_failure_features(data):

    logger.info("Creating Payment Failure Depth Features...")

    payments = data["payments"].copy()

    # Sort attempts
    payments = payments.sort_values(by=["order_id", "attempt_no"])

    # Create failed flag
    payments["failed_flag"] = (
        payments["payment_status"] == "failed"
    ).astype(int)

    # --------------------------------------
    # Helper: Failures before first success
    # --------------------------------------
    def calculate_failure_before_success(group):

        group = group.sort_values("attempt_no")

        success_rows = group[group["payment_status"] == "success"]

        if success_rows.empty:
            return group["failed_flag"].sum()

        first_success_attempt = success_rows["attempt_no"].min()

        return group[
            (group["attempt_no"] < first_success_attempt) &
            (group["failed_flag"] == 1)
        ].shape[0]

    # --------------------------------------
    # Aggregate at Order Level
    # --------------------------------------
    failure_agg = (
        payments
        .groupby("order_id")
        .apply(lambda x: pd.Series({
            "total_attempts": x["attempt_no"].max(),
            "failed_attempts": x["failed_flag"].sum(),
            "fail_before_success": calculate_failure_before_success(x)
        }))
        .reset_index()
    )

    # Merge into orders
    data["orders"] = data["orders"].merge(
        failure_agg,
        on="order_id",
        how="left"
    )

    # Replace NA with 0
    data["orders"][[
        "total_attempts",
        "failed_attempts",
        "fail_before_success"
    ]] = data["orders"][[
        "total_attempts",
        "failed_attempts",
        "fail_before_success"
    ]].fillna(0)

    # Behavioral Flags
    data["orders"]["multi_payment_attempt_flag"] = (
        data["orders"]["total_attempts"] > 1
    ).astype(int)

    data["orders"]["high_payment_failure_flag"] = (
        data["orders"]["fail_before_success"] >= 2
    ).astype(int)

    logger.info("Payment failure depth features created successfully.")

    return data

#====================================
# 19. Network / Device Intelligence
#====================================
"""
Creates network intelligence signals.

Detects:
- Shared device usage
- Shared pincode clusters
- Shared IP activity
"""

def create_network_features(data):

    logger.info("Creating Network-Level Intelligence Features...")

    # Ensure session timestamp is datetime
    data["sessions"]["session_ts"] = pd.to_datetime(
        data["sessions"]["session_ts"],
        errors="coerce"
    )

    #---------------------------
    # 1. Device Reuse Count
    #---------------------------

    device_usage = (
        data["sessions"]
        .groupby("device_id")
        .agg(device_user_count=("user_id", "nunique"))
        .reset_index()
    )

    device_usage["shared_device_flag"] = (
        device_usage["device_user_count"] > 1
    ).astype(int)

    #---------------------------
    # 2. Pincode Reuse Count
    #---------------------------

    pincode_usage = (
        data["sessions"]
        .groupby("pincode")
        .agg(pincode_user_count=("user_id", "nunique"))
        .reset_index()
    )

    pincode_usage["shared_pincode_flag"] = (
        pincode_usage["pincode_user_count"] > 5
    ).astype(int)


    #---------------------------
    # 3. IP Hash Reuse Count
    #---------------------------

    ip_usage = (
        data["sessions"]
        .groupby("ip_hash")
        .agg(ip_user_count=("user_id", "nunique"))
        .reset_index()
    )

    ip_usage["shared_ip_flag"] = (
        ip_usage["ip_user_count"] > 3
    ).astype(int)


    #----------------------------
    # Merge Device Signals Back
    #----------------------------

    data["sessions"] = data["sessions"].merge(
        device_usage,
        on="device_id",
        how="left"
    )

    data["sessions"] = data["sessions"].merge(
        pincode_usage,
        on="pincode",
        how="left"
    )

    data["sessions"] = data["sessions"].merge(
        ip_usage,
        on="ip_hash",
        how="left"
    )

    #--------------------------------
    # High Session Burst Detection
    #--------------------------------

    data["sessions"]["session_date"] = data["sessions"]["session_ts"].dt.date

    session_burst = (
        data["sessions"]
        .groupby(["user_id", "session_date"])
        .size()
        .reset_index(name="daily_session_count")
    )

    burst_users = session_burst[
        session_burst["daily_session_count"] > 10
    ][["user_id"]].drop_duplicates()

    data["orders"] = data["orders"].merge(
        burst_users.assign(high_session_burst_flag=1),
        on="user_id",
        how="left"
    )

    data["orders"]["high_session_burst_flag"] = \
        data["orders"]["high_session_burst_flag"].fillna(0)
    

    logger.info("Network-level features created successfully.")

    return data


#=============================================
# 20. Order-Level Item Feature Engineering 
#=============================================

"""
Aggregate order_items to order level features

Generated Features:
- item_count
- total_qty
- avg_unit_price
- top_category
"""

def create_order_item_features(data):

    logger.info("Starting Order-Level Item Feature Engineering...")

    #-------------------------------------
    # 1. Enrich Order Items with Products
    #-------------------------------------
    order_items_enriched = data["order_items"].merge(
        data["products"],
        on="product_id",
        how="left"
    )

    #---------------------------------------
    # 2. Aggregate Item Data at Order Level
    #---------------------------------------

    order_agg = (
        order_items_enriched
        .groupby("order_id")
        .agg(
            item_count=("product_id", "count"),
            total_qty=("quantity", "sum"),
            avg_unit_price=("unit_price", "mean"),
            top_category=(
                "category",
                lambda x: x.mode()[0] if not x.mode().empty else "unknown"
            )
        )
        .reset_index()
    )

    #------------------------------------------
    # 3. Merge Aggregated Features into Orders
    #------------------------------------------

    data["orders"] = data["orders"].merge(
        order_agg,
        on="order_id",
        how="left"
    )

    logger.info("Order-level item features created successfully.")

    #---------------------------------------------
    # 4. Category-Level Order Value Normalization
    #---------------------------------------------

    order_category_value = data["orders"][["order_id", "top_category", "net_amount"]].copy()

    category_stats = (
        order_category_value
        .groupby("top_category")
        .agg(
            category_mean_value=("net_amount", "mean"),
            category_std_value=("net_amount", "std")
        )
        .reset_index()
    )

    data["orders"] = data["orders"].merge(
        category_stats,
        on="top_category",
        how="left"
    )

    data["orders"]["order_value_zscore_by_category"] = (
        (data["orders"]["net_amount"] - data["orders"]["category_mean_value"]) / 
        data["orders"]["category_std_value"].replace(0, np.nan)
    )

    data["orders"]["category_value_outlier_flag"] = (
        data["orders"]["order_value_zscore_by_category"].abs() > 3
    ).astype(int)

    #------------------------------
    # 5. Quantity Outlier Flag
    #------------------------------

    qty_threshold = data["orders"]["total_qty"].quantile(0.95)

    data["orders"]["qty_outlier_flag"] = (
        data["orders"]["total_qty"] > qty_threshold
    ).astype(int)

    #------------------------------------------
    # 6. Dynamic High Order Value (IQR Based)
    #------------------------------------------

    q1 = data["orders"]["net_amount"].quantile(0.25)
    q3 = data["orders"]["net_amount"].quantile(0.75)
    iqr = q3 - q1

    value_threshold = q3 + 1.5 * iqr

    data["orders"]["iqr_high_value_flag"] = (
        data["orders"]["net_amount"] > value_threshold
    ).astype(int)

    logger.info("Category-level anomaly features created successfully.")

    return data


#==============================
# 21. City Tier derivation 
#==============================
"""
Creates shipping city tier classification
based on shipping_pincode.

why:
- shipping_city column not available
- pincode-based segmentation is realistic
"""

def create_city_tier_feature(data):

    logger.info("Creating City Tier Feature...")

    # Ensure shipping_pincode exists
    if "shipping_pincode" not in data["orders"].columns:
        logger.warning("shipping_pincode column not found. Skipping city tier feature.")
        return data 
    
    # Convert to numeric safely
    data["orders"]["shipping_pincode"] = pd.to_numeric(
        data["orders"]["shipping_pincode"],
        errors="coerce"
    )
    
    # Example heuristic:
    # Metro-Like pincodes (dummy realistic split)
    data["orders"]["shipping_city_tier"] = np.where(
        data["orders"]["shipping_pincode"] < 400000,
        "Tier1",
        "Tier2_3"
    )

    # Shipping vs Home Pincode Mismatch

    orders_home = data["users"][["user_id", "home_pincode"]]

    data["orders"] = data["orders"].merge(
        orders_home,
        on="user_id",
        how="left"
    )

    data["orders"]["pincode_mismatch_flag"] = (
        data["orders"]["shipping_pincode"].astype(str) !=
        data["orders"]["home_pincode"].astype(str)
    ).astype(int)

    logger.info("City tier feature created successfully.")

    return data


#==============================
# 22. Fraud Risk Scoring
#==============================
"""
Calculates composite fraud risk score (0-100 scale)

Uses weighted combination of:
- Transaction signals
- User historical risk
- Network/device intelligence
"""

def calculate_risk_score(data):

    logger.info("Calculating Risk Score...")

    # Merge user features into orders
    orders = data["orders"].merge(
        data["user_features"],
        on="user_id",
        how="left"
    )

    # Merge network features from sessions
    session_network = data["sessions"][
        [
            "session_id",
            "device_user_count",
            "pincode_user_count",
            "ip_user_count",
            "shared_device_flag",
            "shared_pincode_flag",
            "shared_ip_flag"
        ]
    ]

    orders = orders.merge(
        session_network,
        on="session_id",
        how="left"
    )

    # Fill NA with 0
    numeric_cols = orders.select_dtypes(include=[np.number]).columns
    orders[numeric_cols] = orders[numeric_cols].fillna(0)

    #-----------------------------
    # Raw Weighted Risk Score
    #-----------------------------

    risk_raw_score = (
        # Coupon Abuse
        8 * orders["multi_coupon_user_flag"] +
        
        # Payment Depth Risk
        10 * (orders["fail_before_success"] >= 2).astype(int) +
        6 * orders["multi_payment_attempt_flag"] +

        # High Value/Discount Risk
        10 * orders["iqr_high_value_flag"] +
        8 * orders["high_value_order_flag"] +
        6 * orders["high_discount_flag"] +

        # Category/Quantity Outlier Risk
        6 * orders["category_value_outlier_flag"] +
        6 * orders["qty_outlier_flag"] +

        # Behavioral Risk 
        5 * orders["late_night_order_flag"] + 
        5 * orders["cod_flag"] +

        # Historical User Risk
        12 * (orders["user_rto_rate"] > 0.3).astype(int) +
        10 * (orders["user_failed_payment_rate"] > 0.3).astype(int) +

        # Very new user (order within 1 day of signup)
        10 * orders["very_new_user_flag"] + 

        # High session Burts / High refund ration
        12 * orders["high_session_burst_flag"] + 
        15 * orders["high_refund_ratio_flag"] + 

        # Network Intelligence 
        12 * orders["shared_device_flag"] + 
        8 * orders["shared_ip_flag"] + 
        5 * orders["shared_pincode_flag"] +
        15 * orders["pincode_mismatch_flag"]
    )

    orders["risk_raw_score"] = risk_raw_score

    #------------------------------
    # Deterministic Scaling
    #-------------------------------

    MAX_POSSIBLE_SCORE = (
    8  +  # multi_coupon_user_flag
    10 +  # fail_before_success >=2
    6  +  # multi_payment_attempt_flag

    10 +  # iqr_high_value_flag
    8  +  # high_value_order_flag
    6  +  # high_discount_flag

    6  +  # category_value_outlier_flag
    6  +  # qty_outlier_flag

    5  +  # late_night_order_flag
    5  +  # cod_flag

    12 +  # user_rto_rate > 0.3
    10 +  # user_failed_payment_rate > 0.3

    10 +  # very_new_user_flag
    12 +  # high_session_burst_flag
    15 +  # high_refund_ratio_flag

    12 +  # shared_device_flag
    8  +  # shared_ip_flag
    5  +  # shared_pincode_flag
    15    # pincode_mismatch_flag
)

    # --------------------------------------------
    # Min-Max Scaling for Dynamic 0–100 Risk Score
    # --------------------------------------------

    min_score = orders["risk_raw_score"].min()
    max_score = orders["risk_raw_score"].max()

    # Avoid division by zero
    if max_score != min_score:
        orders["risk_score"] = (
            (orders["risk_raw_score"] - min_score) /
            (max_score - min_score)
        ) * 100
    else:
        orders["risk_score"] = 0

    orders["risk_score"] = orders["risk_score"].round(2)


    data["final_orders"] = orders.copy()

    logger.info("Fraud Score Distribution:")
    logger.info(orders["risk_score"].describe())

    logger.info("Risk scoring completed successfully.")

    return data


#==============================
# 23. Risk Categorization 
#==============================
"""
Assigns qualitative risk band:
- Low 
- Medium
- High

Based on normalized fraud score.
 """

def assign_risk_band(data):

    logger.info("Assigning Risk Categories using Percentile Banding...")

    df = data["final_orders"].copy()

    # ------------------------------------------
    # Percentile-Based Dynamic Risk Thresholds
    # ------------------------------------------
    high_threshold = df["risk_score"].quantile(0.90)
    medium_threshold = df["risk_score"].quantile(0.70)

    # Initialize default category
    df["risk_band"] = "Low"

    # High Risk (Top 10%)
    df.loc[
        df["risk_score"] >= high_threshold,
        "risk_band"
    ] = "High"

    # Medium Risk (70th–90th percentile)
    df.loc[
        (df["risk_score"] >= medium_threshold) &
        (df["risk_score"] < high_threshold),
        "risk_band"
    ] = "Medium"

    # Save back
    data["final_orders"] = df

    # Logging for transparency
    logger.info(f"High Threshold (90th percentile): {round(high_threshold, 2)}")
    logger.info(f"Medium Threshold (70th percentile): {round(medium_threshold, 2)}")

    logger.info("Risk categorization completed successfully.")

    return data

#===========================================
# 24. Loss Proxy Calculation (North Star)
#===========================================
"""
Calculates order-level financial exposure.

North star Alignment:
Monthly Fraud Loss Prevented
Assumes 70% of high-risk Loss exposure is operationally preventable.

Includes:
- Refund loss
- COD RTO loss proxy
- Total loss exposure per order
"""

def create_loss_proxy_features(data):

    logger.info("Creating Loss Proxy Features...")

    orders = data["final_orders"].copy()

    #------------------------------------------
    # 1. Refund amount already created during
    #    feature engineering
    #------------------------------------------
    if"refund_amount" not in orders.columns:
        orders["refund_amount"] = 0

    orders["refund_amount"] = orders["refund_amount"].fillna(0)    

    #----------------------------
    # 2. Merge RTO Signals
    #----------------------------
    shipment_data = data["shipments"][["order_id", "rto_ts"]]

    orders = orders.merge(
        shipment_data,
        on="order_id",
        how="left"
    )

    orders["rto_flag"] = orders["rto_ts"].notna().astype(int)

    #----------------------------
    # 3. COD RTO Proxy
    #----------------------------
    orders["rto_loss_proxy"] = (
        orders["net_amount"] *
        orders["cod_flag"] *
        orders["rto_flag"]
    )

    #------------------------------------
    # 4. Total Order-Level Loss Exposure
    #------------------------------------
    orders["total_loss_exposure"] = (
        orders["refund_amount"] + 
        orders["rto_loss_proxy"]
    )

    data["final_orders"] = orders

    logger.info("Loss proxy features created successfully.")

    return data

#===================================
# 25. Monthly Loss Impact Summary    
#===================================
"""
Aggregates financial exposure at monthly level.

North Star Metric:
Estimated Monthly Fraud Loss Prevented

Claculates:
- Total loss exposure
- High-risk loss exposure
- Preventable loss (if high-risk orders stopped)
"""

def build_monthly_loss_summary(data):

    logger.info("Building  Executive-Level Monthly Loss Summary...")

    df = data["final_orders"].copy()

    # Create month column
    df["order_month"] = df["order_ts"].dt.to_period("M").astype(str)

    monthly = (
        df
        .groupby("order_month")
        .agg(
            total_orders=("order_id", "count"),
            total_loss_exposure=("total_loss_exposure", "sum"),

            high_risk_orders=(
                "risk_band",
                lambda x: (x == "High").sum()
            ),

            medium_risk_orders=("risk_band",
                               lambda x: (x == "Medium").sum()
            ),

            high_risk_loss_exposure=(
                "total_loss_exposure",
                lambda x: df.loc[x.index, "risk_band"]
                .eq("High")
                .mul(x)
                .sum()
            )
        )
        .reset_index()
    )

    # ----------------------------------------
    # Monthly Conversion Guardrail Calculation
    # ----------------------------------------

    # Prepare session-level monthly data
    session_df = data["sessions"].copy()
    session_df["session_month"] = session_df["session_ts"].dt.to_period("M").astype(str)

    monthly_sessions = (
        session_df
        .groupby("session_month")
        .agg(total_sessions=("session_id", "nunique"))
        .reset_index()
    )

    # Merge session data with order monthly data
    monthly = monthly.merge(
        monthly_sessions,
        left_on="order_month",
        right_on="session_month",
        how="left"
    )

    # Calculate conversion rate
    monthly["conversion_rate"] = (
        monthly["total_orders"] /
        monthly["total_sessions"].replace(0,np.nan)
    )

    # Drop helper column
    monthly = monthly.drop(columns=["session_month"])

    #---------------------------
    # Executive Metrics
    #---------------------------

    monthly["high_risk_order_ratio"] = (
        monthly["high_risk_orders"] /
        monthly["total_orders"]
    )

    monthly["risk_concentration_ratio"] = (
        monthly["high_risk_loss_exposure"] / 
        monthly["total_loss_exposure"].replace(0, np.nan)
    )
    
    monthly["estimated_preventable_loss"] = (
        monthly["high_risk_loss_exposure"] * 0.70
    )

    monthly["preventable_loss_pct"] = (
        monthly["estimated_preventable_loss"] / 
        monthly["total_loss_exposure"].replace(0, np.nan)
    )

    monthly["avg_loss_per_high_risk_order"] = (
        monthly["high_risk_loss_exposure"] /
        monthly["high_risk_orders"].replace(0, np.nan)
    )

    monthly["fraud_density_score"] = (
        monthly["high_risk_orders"] /
        monthly["total_orders"]
    ) * 100

    data["monthly_loss_summary"] = monthly

    logger.info(" Executive-level monthly Loss Summary created successfully.")

    return data


#================================
# 26. Executive KPI Summary 
#================================
"""
Creates a single executive-level summary table.

Purpose:
- Gives overall fraud health snapshot
- Aligns with North Star metric
- Shows financial exposure + preventable impact

Generated Metrics:
- Total orders
- High risk order count
- High risk ratio
- Total loss exposure
- High risk loss exposure
- Estimated preventable loss (70% assumption)
- Average fraud score
- Fraud density score
"""

def build_executive_kpi_summary(data):

    logger.info("Building Executive KPI Summary...")

    df = data["final_orders"].copy()

    total_orders = df.shape[0]
    # Guardrail KPI - Conversion Rate
    total_sessions = data["sessions"]["session_id"].nunique()
    conversion_rate = total_orders / total_sessions if total_sessions > 0 else 0
    high_risk_orders = (df["risk_band"] == "High").sum()

    # inestigation precision proxy:
    # % of high-risk orders that actually had refund or RTO Loss
    
    total_loss = df["total_loss_exposure"].sum()

    # total Loss exposure for high-risk orders
    high_risk_loss = df.loc[
        df["risk_band"] == "High",
        "total_loss_exposure"
    ].sum()

    high_risk_with_loss = df.loc[
        (df["risk_band"] == "High") &
        (df["total_loss_exposure"] > 0)
    ].shape[0]

    investigation_precision_proxy = (
        high_risk_with_loss / high_risk_orders
        if high_risk_orders > 0 else 0
)

    avg_risk_score = df["risk_score"].mean()

    executive_summary = pd.DataFrame({

        "total_sessions": [total_sessions],
        "conversion_rate": [conversion_rate],

        "total_orders": [total_orders],

        "high_risk_orders": [high_risk_orders],

        "high_risk_ratio": [
            high_risk_orders / total_orders
        ],

        "total_loss_exposure": [total_loss],

        "high_risk_loss_exposure": [high_risk_loss],

        "estimated_preventable_loss": [
            high_risk_loss * 0.70
        ],

        "avg_risk_score": [round(avg_risk_score, 2)],

        "fraud_density_score": [
            (high_risk_orders / total_orders) * 100
        ],

        "investigation_precision_proxy": [investigation_precision_proxy],
    })

    data["executive_kpi_summary"] = executive_summary

    logger.info("Executive KPI summary created successfully.")

    logger.info("North Star Metric (Estimated Preventable Loss):")
    logger.info(executive_summary["estimated_preventable_loss"].values[0])

    return data

#================================
# 27. Build Fact_orders_enriched
#================================
"""
Builds transaction-level fact table.

Includes:
- Financial metrics
- Coupon behavior
- Item aggregation
- Shipping intelligence 
- All engineered fraud risk signals
"""

def build_fact_orders_enriched(data):

    logger.info("Building fact_orders_enriched table...")

    df = data["final_orders"].copy()

    required_columns = [
        # Core identifiers
        "order_id",
        "user_id",
        "session_id",
        "order_ts",
        "multi_coupon_user_flag",

        # Financial metrics
        "gross_amount",
        "discount_amount",
        "net_amount",
        "coupon_discount_pct",
        "payment_method",

        # Coupon behavior
        "coupon_id",
        "high_discount_flag",

        # Item aggregation
        "item_count",
        "total_qty",
        "top_category",

        # Shipping intelligence
        "shipping_pincode",
        "shipping_city_tier",

        # Behavioral flags
        "new_user_flag",
        "cod_flag",
        "late_night_order_flag",
        "order_hour",
        "order_value_zscore_by_category",
        "high_value_order_flag",
        "category_value_outlier_flag",
        "qty_outlier_flag",

        # Payment behavior
        "multi_payment_attempt_flag",
        "high_payment_failure_flag",
        "fail_before_success",

        # Network signals
        "device_user_count",
        "pincode_user_count",
        "ip_user_count",
        "shared_device_flag",
        "shared_ip_flag",
        "shared_pincode_flag",

        # Final risk outputs
        "risk_score",
        "risk_band",
        "total_loss_exposure"
    ]

    missing_cols = [col for col in required_columns if col not in df.columns]

    if missing_cols:
        logger.error(f"Missing columns in fact_orders_enriched: {missing_cols}")
        raise ValueError("Schema mismatch in fact_orders_enriched")

    fact_orders = df[required_columns]

    data["fact_orders_enriched"] = fact_orders

    logger.info("fact_orders_enriched created successfully.")

    return data

#==================================
# 28. Build Fact_user_risk_weekly
#==================================
"""
Builds weekly user-level summary table.
Aggregates user behavior at weekly granularity.

Includes:
- Revenue exposure
- Refund risk
- RTO behavior
- Coupon dependency
- Payment instability
- Risk score trend
"""
def build_fact_user_risk_weekly(data):

    logger.info("Building fact_user_risk_weekly table...")

    df = data["final_orders"].copy()

    df["week_start"] = df["order_ts"].dt.to_period('W').apply(lambda r: r.start_time)

    df["refund_amount"] = df["refund_amount"].fillna(0)
    df["refund_flag"] = (df["refund_amount"] > 0).astype(int)

    # Remove artificial guest user bucket (user_id == 0)
    df = df[df["user_id"] != 0]

    weekly = (
        df
        .groupby(["user_id", "week_start"])
        .agg(
            orders_count=("order_id", "count"),
            net_revenue=("net_amount", "sum"),

            refunds_count=("refund_flag", "sum"),
            refund_amount=("refund_amount", "sum"),

            coupon_orders_count=("coupon_id", lambda x: (x != "no_coupon").sum()),
            avg_discount_pct=("coupon_discount_pct", "mean"),

            multi_coupon_orders=("multi_coupon_user_flag", "sum"),

            cod_orders_count=("cod_flag", "sum"),
            rto_count=("rto_flag", "sum"),

            payment_failures_count=("failed_attempts", "sum"),

            risk_score_avg=("risk_score", "mean")
        )
        .reset_index()
    )

    data["fact_user_risk_weekly"] = weekly

    logger.info("fact_user_risk_weekly created successfully.")

    return data


#================================
# 29. Build Investigation_queue
#================================
"""
Builds Investigation queue for high-risk orders.

Includes:
- Risk score
- Risk category
- Top risk reasons
- Recommended action
 """

def build_investigation_queue(data):

    logger.info("Building investigation_queue...")

    df = data["final_orders"].copy()

    # Include High Risk + Top 15% of Medium Risk
    high_cutoff = df["risk_score"].quantile(0.85)

    queue_df = df[
        (df["risk_band"] == "High") |
        (df["risk_score"] >= high_cutoff)
    ].copy()
    
    #------------------------------
    # Dynamic Risk Driver Logic
    #------------------------------

    def derive_risk_reasons(row):

        drivers = []

        if row["fail_before_success"] >= 2:
            drivers.append("Payment failure depth")

        if row["high_value_order_flag"] ==1:
            drivers.append("High order value")

        if row["shared_device_flag"] == 1:
            drivers.append("Shared device")

        if row.get("user_rto_rate", 0) > 0.3:
            drivers.append("High historical RTO")    

        if row.get("user_failed_payment_rate", 0) > 0.3:
            drivers.append("Frequent payment failures")

        if row["late_night_order_flag"] == 1:
            drivers.append("Late night activity")

        if len(drivers) == 0:
            return "Risk model composite score trigger"    

        return ", ".join(drivers[:3])
    
    queue_df["top_risk_reasons"] = queue_df.apply(
        derive_risk_reasons,
        axis=1
    )

    #-----------------------------
    # Action Recommendation
    #-----------------------------

    def recommended_action(score):
        if score >= 85:
            return "Manual verification + customer call"
        
        elif score >= 70:
            return "Payment re-verification"
        
        elif score >= 60:
            return "Soft review / Monitoring"
        
        else:
            return "Monitor"

    queue_df["recommended_action"] = queue_df[
        "risk_score"
    ].apply(recommended_action)

    #--------------------
    # Evidence Columns
    #--------------------
    queue_df["evidence_net_amount"] = queue_df["net_amount"]
    queue_df["evidence_fail_before_success"] = queue_df["fail_before_success"]
    queue_df["evidence_user_rto_rate"] = queue_df["user_rto_rate"]
    queue_df["evidence_device_shared"] = queue_df["shared_device_flag"]
    queue_df["evidence_payment_failure_rate"] = queue_df["user_failed_payment_rate"]

    final_queue = queue_df[
        [
            "order_id",
            "risk_score",
            "risk_band",
            "top_risk_reasons",
            "recommended_action",
            "total_loss_exposure",

            # Evidence columns
            "evidence_net_amount",
            "evidence_fail_before_success",
            "evidence_user_rto_rate",
            "evidence_device_shared",
            "evidence_payment_failure_rate"
        ]].sort_values("risk_score", ascending=False)

    data["investigation_queue"] = final_queue                      

    logger.info("investigation_queue created successfully." )

    return data


#==================================
# 30. Save Required Curated Tables
#==================================
"""
Saves all required curated tables
as per project submission specification.
"""

def save_project_outputs(data, curated_path):

    logger.info("Saving Project Required Outputs...")

    data["fact_orders_enriched"].to_csv(
        os.path.join(curated_path, "fact_orders_enriched.csv"),
        index=False
    )

    data["fact_user_risk_weekly"].to_csv(
        os.path.join(curated_path, "fact_user_risk_weekly.csv"),
        index=False
    )

    data["investigation_queue"].to_csv(
        os.path.join(curated_path, "investigation_queue.csv"),
        index=False
    )

    #data["monthly_loss_summary"].to_csv(
    #    os.path.join(curated_path, "monthly_loss_summary.csv"),
    #    index=False
    #)

    #data["executive_kpi_summary"].to_csv(
    #    os.path.join(curated_path, "executive_kpi_summary.csv"),
    #    index=False
    #)

    logger.info("All required curated outputs saved successfully.")

#===================================
# README Generation 
#===================================     

def generate_dynamic_readme():

    # Load curated datasets
    fact_orders = pd.read_csv("data/curated/fact_orders_enriched.csv")
    user_weekly = pd.read_csv("data/curated/fact_user_risk_weekly.csv")
    investigation_queue = pd.read_csv("data/curated/investigation_queue.csv")

    # Basic dataset stats
    total_orders = len(fact_orders)
    total_users = user_weekly["user_id"].nunique()

    high_risk_orders = (fact_orders["risk_band"] == "High").sum()
    medium_risk_orders = (fact_orders["risk_band"] == "Medium").sum()
    low_risk_orders = (fact_orders["risk_band"] == "Low").sum()

    # Financial exposure
    total_loss = fact_orders["total_loss_exposure"].sum()
    preventable_loss = total_loss * 0.70

    # Investigation queue size
    investigation_count = len(investigation_queue)

    # Fraud density
    fraud_density = (high_risk_orders / total_orders) * 100

    readme = f"""
# Fraud Monitoring & Investigation System

## Project Objective

The objective of this project is to build a fraud monitoring system for an e-commerce platform.

The system identifies suspicious transaction behavior using rule based fraud signals and prioritizes high-risk orders for investigation.

---

## North Star Metric

Estimated Fraud Loss Prevented

This metric estimates how much financial loss can be prevented by detecting high risk transactions early.

Estimated Fraud Loss Prevented = High Risk Loss Exposure × 70% Preventability Assumption

This metric helps measure the financial impact of the fraud monitoring system.

---

## Dataset Statistics

Total Orders Processed : {total_orders}

Total Users Analyzed : {total_users}

High Risk Orders : {high_risk_orders}

Medium Risk Orders : {medium_risk_orders}

Low Risk Orders : {low_risk_orders}

Fraud Density (%) : {round(fraud_density,2)}

Investigation Queue Size : {investigation_count}

---

## Financial Exposure

Total Fraud Loss Exposure : {round(total_loss,2)}

Estimated Preventable Fraud Loss (70% assumption) : {round(preventable_loss,2)}

---

## System Architecture

Raw Data → ETL Pipeline → Curated Tables → Fraud Analytics → Monitoring Dashboard

---

## Running the ETL Pipeline

To generate the curated datasets used in this project run the ETL pipeline:

python etl/etl_pipeline.py

The ETL pipeline performs the following steps:

- Load raw datasets
- Clean missing values and duplicates
- Generate fraud risk signals
- Calculate fraud risk score
- Create curated analytical tables

The pipeline generates the following datasets inside the data/curated folder:

fact_orders_enriched.csv  
fact_user_risk_weekly.csv  
investigation_queue.csv  

---

## Curated Tables

fact_orders_enriched  
Transaction level dataset containing fraud signals and risk score.

fact_user_risk_weekly  
User level weekly risk aggregation dataset.

investigation_queue  
Operational queue containing high risk transactions prioritized for investigation.

---

## Key Components

ETL Pipeline  
Fraud Risk Scoring  
Fraud Pattern Detection  
Investigation Queue  
Fraud Monitoring Dashboard

---

## Technology Stack

Python  
Pandas  
NumPy  
Matplotlib  
Power BI

---

## Dashboard

The fraud monitoring dashboard provides:

Executive fraud KPIs  
Fraud driver analysis  
Investigation queue monitoring  
Operational fraud control insights

"""

    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme)

    logger.info("Dynamic README generated successfully")  

#===============================
#  Main Execution
#=============================== 

def main():
    logger.info("="*80)
    logger.info("STARTING DATA LOAD")
    logger.info("="*80)

    data = load_raw_data()

    logger.info("\nDatasets Loaded:\n")

    for name, df in data.items():
        if name != "meta":
            logger.info(f"{name} Rows: {df.shape[0]}, Columns: {df.shape[1]}")
        else:
            logger.info(f"{name} JSON metadata file loaded.")

    #------Meta Preview--------
    logger.info("\nMeta Preview:\n")
    logger.info(data["meta"])       

    # Audit Each Tabular Dataset
    for name, df in data.items():
        if name != "meta":
            audit_dataframe(name, df)

    #===============================
    # Remove Exact Duplicates
    #===============================

    logger.info("\nStarting Duplicate Removal...\n")

    for name in list(data.keys()):
        if name != "meta":
            data[name] = remove_exact_duplicates(name, data[name])

    #=================================
    #  Business Key Duplicate Check
    #=================================

    logger.info("\nStarting Business-Key Duplicate Check...\n")

    business_keys = {
        "users": "user_id",
        "sessions": "session_id",
        "orders": "order_id",
        "payments": "payment_id",
        "refunds": "refund_id",
        "coupons": "coupon_id",
        "products": "product_id"
    }

    for name, key in business_keys.items():
        if name in data:
            check_business_key_duplicates(name, data[name], key)


    #============================
    # Missing Value Analysis
    #============================

    logger.info("\nStarting Missing Value Analysis...\n")

    for name in list(data.keys()):
        if name != "meta":
            missing_value_report(name, data[name])


    #============================
    # Date Parsing
    #============================

    logger.info("\nStarting Date Parsing...\n")

    for name in list(data.keys()):
        if name != "meta":
            data[name] = parse_datetime_columns(name, data[name])


    #=============================
    # Business-Key Resolution 
    #=============================

    logger.info("\nStarting Business-Key Resolution...\n")

    # Note: 
    # order_items table does not have a single-column business key.
    # Composite uniqueness is maintained via ( order_id + product_id).
    # Hence, business-key duplicate resolution is not applied here.

    resolution_config = {
        "users": ("user_id", "signup_date"),
        "sessions": ("session_id", "session_ts"),
        "orders": ("order_id", "order_ts"),
        "payments": ("payment_id", "payment_ts"),
        "shipments": ("shipment_id", "shipped_ts"),
        "refunds": ("refund_id", "refund_ts"),
        "coupons": ("coupon_id", "start_date"),
        "products": ("product_id", None)
    }

    for name, config in resolution_config.items():
        key_col, ts_col = config
        if name in data:
            data[name] = resolve_business_key_duplicates(
                name, data[name], key_col, ts_col
            )

    #==============================
    # Categorical Standardization
    #==============================

    logger.info("\nStarting Categorical Standardization...\n")

    for name in list(data.keys()):
        if name != "meta":
            data[name] = standardize_categorical_columns(name, data[name])


    #===============================
    # Foreign Key Checks
    #===============================

    logger.info("\nStarting Foreign Key Integrity Checks...\n")

    check_foreign_key("orders", data["orders"], "user_id",
                      "users", data["users"], "user_id")

    check_foreign_key("sessions", data["sessions"], "user_id",
                      "users", data["users"], "user_id")

    check_foreign_key("order_items", data["order_items"], "order_id",
                      "orders", data["orders"], "order_id")

    check_foreign_key("payments", data["payments"], "order_id",
                      "orders", data["orders"], "order_id")

    check_foreign_key("shipments", data["shipments"], "order_id",
                      "orders", data["orders"], "order_id")

    check_foreign_key("refunds", data["refunds"], "order_id",
                      "orders", data["orders"], "order_id")
    

    #============================
    # Missing Value Handling
    #============================

    data = handle_missing_values(data)

    #==============================
    # 16. Feature Engineering
    #==============================

    data = create_features(data)

    #==============================
    # User-Level Aggregation
    #==============================

    data = create_user_aggregates(data)

    #================================
    # Multi-Coupon Abuse Detection
    #================================

    data = create_multi_coupon_feature(data)

    #================================
    # Payment Failure Depth Signals
    #================================

    data = create_payment_failure_features(data)

    #==============================
    # Network Intelligence
    #==============================

    data = create_network_features(data)

    #==============================
    # Order-Level Item Aggregation
    #==============================

    data = create_order_item_features(data)

    #==============================
    # City Tier Feature
    #==============================

    data = create_city_tier_feature(data)

    #==============================
    # Fraud Risk Scoring
    #==============================

    data = calculate_risk_score(data)

    #==============================
    # Risk Categorization
    #==============================

    data = assign_risk_band(data)

    #==============================
    # Loss Proxy Integration
    #==============================

    data = create_loss_proxy_features(data)

    #==============================
    # Monthly Loss Imapct Summary
    #==============================

    data = build_monthly_loss_summary(data)

    #==============================
    # Executive KPI Summary
    #==============================

    data = build_executive_kpi_summary(data)

    #==============================
    # Saved Curated File
    #==============================

    data = build_fact_orders_enriched(data)
    data = build_fact_user_risk_weekly(data)
    data = build_investigation_queue(data)

    save_project_outputs(data, CURATED_DATA_PATH)

    #===============================
    # README Generation 
    #===============================

    generate_dynamic_readme()


if __name__ == "__main__":
    try:
        logger.info("ETL Job Started.")
        main()
        logger.info("ETL Job Completed Successfully.")
    except Exception as e:
        logger.exception(f"ETL Job Failed:{e}")                                                    