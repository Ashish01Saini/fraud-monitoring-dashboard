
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

Total Orders Processed : 4637

Total Users Analyzed : 1970

High Risk Orders : 511

Medium Risk Orders : 898

Low Risk Orders : 3228

Fraud Density (%) : 11.02

Investigation Queue Size : 710

---

## Financial Exposure

Total Fraud Loss Exposure : 2735232.59

Estimated Preventable Fraud Loss (70% assumption) : 1914662.81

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

