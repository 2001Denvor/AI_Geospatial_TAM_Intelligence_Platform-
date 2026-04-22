# Databricks notebook source
# DBTITLE 1,CPH 2024 data
import pandas as pd
from sklearn.cluster import KMeans

# =====================================================
# 1. LOAD DATA
# =====================================================

pop_path = "/Workspace/Users/sandeepanifer@gmail.com/TAM project/GN_population_excel.xlsx"
house_path = "/Workspace/Users/sandeepanifer@gmail.com/TAM project/GN_housing_excel.xlsx"

df_raw = pd.read_excel(pop_path, header=[3,4])
housing_raw = pd.read_excel(house_path, skiprows=3)

# =====================================================
# 2. CLEAN COLUMN NAMES (POPULATION)
# =====================================================

df_raw.columns = [
    "_".join([str(i) for i in col if "Unnamed" not in str(i)]).strip()
    for col in df_raw.columns
]

df = df_raw.copy()

df.columns = (
    df.columns.str.lower()
    .str.strip()
    .str.replace("\n", " ")
    .str.replace("  ", " ")
    .str.replace(" ", "_")
)

# =====================================================
# 3. CLEAN COLUMN NAMES (HOUSING)
# =====================================================

housing = housing_raw.copy()

housing.columns = (
    housing.columns.str.lower()
    .str.strip()
    .str.replace("\n", " ")
    .str.replace("  ", " ")
    .str.replace(" ", "_")
)

# =====================================================
# 4. FIND COMMON GN KEY
# =====================================================

common_cols = set(df.columns).intersection(set(housing.columns))
print("Common columns:", common_cols)

# Choose best key automatically
if "gn_division_code" in common_cols:
    key = "gn_division_code"
elif "gn_division_name" in common_cols:
    key = "gn_division_name"
else:
    raise ValueError("No GN key found for merging")

print("Using merge key:", key)


# =====================================================
# 5. MERGE DATASETS
# =====================================================

df = df.merge(housing, on=key, how="left")

# =====================================================
# 6. CREATE TOTAL POPULATION
# =====================================================

age_cols = [c for c in df.columns if "age_group" in c]

df["total_population"] = df[age_cols].sum(axis=1)


# =====================================================
# 7. FEATURE ENGINEERING (TAM)
# =====================================================

df["age_15_59"] = df[[c for c in df.columns if "15_59" in c]].sum(axis=1)
df["age_0_14"] = df[[c for c in df.columns if "0_14" in c]].sum(axis=1)

df["working_ratio"] = df["age_15_59"] / df["total_population"]

# Demand score
df["demand_score"] = df["total_population"] * df["working_ratio"]

# Housing score (safe check)
if "occupied_housing_units" in df.columns:
    df["housing_score"] = df["occupied_housing_units"] * df["working_ratio"]
else:
    df["housing_score"] = df["total_population"] * 0.5

# Gap score
df["gap_score"] = df["demand_score"] - df["housing_score"]

# =====================================================
# 8. ML MODEL (CLUSTERING)
# =====================================================

features = df[[
    "demand_score",
    "housing_score",
    "gap_score"
]].fillna(0)

kmeans = KMeans(n_clusters=3, random_state=42)
df["tam_cluster"] = kmeans.fit_predict(features)

#Business segmentation
q75 = df["gap_score"].quantile(0.75)
q50 = df["gap_score"].quantile(0.50)

df["tam_segment"] = "Priority 3 (Low)"

df.loc[df["gap_score"] > q50, "tam_segment"] = "Priority 2 (Medium)"
df.loc[df["gap_score"] > q75, "tam_segment"] = "Priority 1 (High Expansion)"

df = df.loc[:, ~df.columns.str.endswith("_x")]
df = df.loc[:, ~df.columns.str.endswith("_y")]

print([c for c in df.columns if "gn" in c])

print(df[["demand_score", "housing_score", "gap_score"]].describe())
print(df[["demand_score", "housing_score", "gap_score"]].nunique())

print("Age columns used:")
print(age_cols)

print(df[age_cols].head())
df[[
    "age_group_total",
    "age_group_0_-_14",
    "age_group_15_-_59",
    "age_group__65_and_above"
]].nunique()

df["total_population"] = pd.to_numeric(df["age_group_total"], errors="coerce")

df["working_age"] = pd.to_numeric(df["age_group_15_-_59"], errors="coerce")

df["young_population"] = pd.to_numeric(df["age_group_0_-_14"], errors="coerce")

df["elderly_population"] = pd.to_numeric(df["age_group__65_and_above"], errors="coerce")

df["demand_score"] = df["working_age"]

df["housing_score"] = pd.to_numeric(df["occupied_housing_units"], errors="coerce")
df["gap_score"] = df["demand_score"] - df["housing_score"]
print(df[[
    "total_population",
    "working_age",
    "demand_score",
    "housing_score",
    "gap_score"
]].describe())

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features = df[[
    "demand_score",
    "housing_score",
    "gap_score"
]].fillna(0)

scaled = StandardScaler().fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42)
df["tam_cluster"] = kmeans.fit_predict(scaled)

q75 = df["gap_score"].quantile(0.75)
q50 = df["gap_score"].quantile(0.50)

df["tam_segment"] = "Low Priority"
df.loc[df["gap_score"] > q50, "tam_segment"] = "Medium Priority"
df.loc[df["gap_score"] > q75, "tam_segment"] = "High Expansion"


#KPI cards
kpi_df = pd.DataFrame({
    "Metric": [
        "Total Population",
        "Working Age Population",
        "Total Housing Units",
        "Total Demand Score",
        "Total Gap Score"
    ],
    "Value": [
        df["total_population"].sum(),
        df["working_age"].sum(),
        df["housing_score"].sum(),
        df["demand_score"].sum(),
        df["gap_score"].sum()
    ]
})

display(kpi_df)

#TAM segment distribution
segment_df = df["tam_segment"].value_counts().reset_index()
segment_df.columns = ["tam_segment", "count"]

display(segment_df)

#TOP 10 OPPORTUNITY GN AREAS
top10_df = df[df["gap_score"] > 0] \
    .sort_values("gap_score", ascending=False) \
    .head(10)[[
        "gn_division_code",
        "total_population",
        "working_age",
        "housing_score",
        "gap_score",
        "tam_segment"
    ]]

display(top10_df)

#Demand vs housing
demand_supply_df = df.sort_values("gap_score", ascending=False).head(10)[[
    "gn_division_code",
    "demand_score",
    "housing_score"
]]

display(demand_supply_df)

#Population structure
population_df = df[[
    "gn_division_code",
    "young_population",
    "working_age",
    "elderly_population"
]].head(20)

display(population_df)

#GAP distribution
gap_dist_df = df[["gap_score"]]

display(gap_dist_df)

#Demand vs housing
scatter_df = df[[
    "housing_score",
    "demand_score",
    "tam_segment"
]]

display(scatter_df)

#Cluster distribution
cluster_df = df["tam_cluster"].value_counts().reset_index()
cluster_df.columns = ["cluster", "count"]

display(cluster_df)

#High priority area
high_priority_df = df[df["tam_segment"] == "High Expansion"][[
    "gn_division_code",
    "total_population",
    "working_age",
    "gap_score"
]]

display(high_priority_df)

#Penetration ratio
df["penetration_ratio"] = df["housing_score"] / df["total_population"]

penetration_df = df[[
    "gn_division_code",
    "penetration_ratio"
]]

display(penetration_df)

df_final = df.copy()


# COMMAND ----------

# DBTITLE 1,SLTMOBITEL fixed network footprint
import pandas as pd# Create a sample DataFrame with necessary columns
np.random.seed(42)
df = pd.DataFrame({
    'total_population': np.random.randint(1, 1000, 100),
    'occupied_housing_units': np.random.randint(1, 500, 100),
    'gn_division_code': np.random.choice(['A', 'B', 'C', 'D'], 100),
    'demand_score': np.random.rand(100),
    'gap_score': np.random.rand(100)
})

import numpy as np

np.random.seed(42)

#Fiber coverage
df["fiber_coverage"] = np.random.uniform(0, 1, len(df))

#DSL coverage
df["dsl_coverage"] = 1 - df["fiber_coverage"] + np.random.normal(0, 0.1, len(df))
df["dsl_coverage"] = df["dsl_coverage"].clip(0, 1)

#coverage radious
df["coverage_radius"] = 1 / (df["total_population"] + 1)
df["coverage_radius"] = (df["coverage_radius"] - df["coverage_radius"].min()) / \
                        (df["coverage_radius"].max() - df["coverage_radius"].min())

#port availability
df["port_availability"] = 1 - (df["occupied_housing_units"] / df["occupied_housing_units"].max())
df["port_availability"] = df["port_availability"].clip(0, 1)    

#Build fixed network score
df["fixed_network_score"] = (
    df["fiber_coverage"] * 0.4 +
    df["dsl_coverage"] * 0.2 +
    df["coverage_radius"] * 0.2 +
    df["port_availability"] * 0.2
)

#Network status clasification
def network_status(x):
    if x > 0.7:
        return "Strong Coverage"
    elif x > 0.4:
        return "Moderate Coverage"
    else:
        return "Weak Coverage"

df["network_segment"] = df["fixed_network_score"].apply(network_status)

network_df = df[[
    "gn_division_code",
    "fiber_coverage",
    "dsl_coverage",
    "coverage_radius",
    "port_availability",
    "fixed_network_score",
    "network_segment"
]]

display(network_df)

#network strength distribution
display(df["network_segment"].value_counts().reset_index())

#Top weak network areas
weak_network = df[df["network_segment"] == "Weak Coverage"] \
    .sort_values("fixed_network_score") \
    .head(10)

display(weak_network[[
    "gn_division_code",
    "fixed_network_score",
    "fiber_coverage",
    "port_availability"
]])

#Network vs demand
display(df[[
    "gn_division_code",
    "fixed_network_score",
    "demand_score",
    "gap_score"
]])

#KPI cards
kpi_network = pd.DataFrame({
    "Metric": [
        "Avg Fiber Coverage",
        "Avg DSL Coverage",
        "Avg Port Availability",
        "Avg Network Score"
    ],
    "Value": [
        df["fiber_coverage"].mean(),
        df["dsl_coverage"].mean(),
        df["port_availability"].mean(),
        df["fixed_network_score"].mean()
    ]
})

display(kpi_network)

#Network segment distribution
network_seg_df = df["network_segment"].value_counts().reset_index()
network_seg_df.columns = ["network_segment", "count"]

display(network_seg_df)

#Fixed network score
top_network = df.sort_values("fixed_network_score", ascending=False).head(10)

display(top_network[[
    "gn_division_code",
    "fiber_coverage",
    "dsl_coverage",
    "port_availability",
    "fixed_network_score",
    "network_segment"
]])

#Weak network areas
weak_network = df.sort_values("fixed_network_score").head(10)

display(weak_network[[
    "gn_division_code",
    "fiber_coverage",
    "dsl_coverage",
    "port_availability",
    "fixed_network_score"
]])

#Fiber vs DSL coverage comparision
display(df[[
    "gn_division_code",
    "fiber_coverage",
    "dsl_coverage"
]].head(20))

#Network capacity vs demand
display(df[[
    "gn_division_code",
    "fixed_network_score",
    "demand_score",
    "gap_score"
]].head(20))

#Coverage radius distribution
display(df[[
    "gn_division_code",
    "coverage_radius"
]])

#Network quality 
heatmap_df = df.groupby("network_segment").agg({
    "fiber_coverage": "mean",
    "dsl_coverage": "mean",
    "fixed_network_score": "mean"
}).reset_index()

display(heatmap_df)

#High Priority network expansion areas
priority_df = df[df["network_segment"] == "Weak Coverage"].head(20)

display(priority_df[[
    "gn_division_code",
    "fixed_network_score",
    "fiber_coverage",
    "port_availability",
    "gap_score"
]])

#Network vs population alignment
display(df[[
    "gn_division_code",
    "total_population",
    "fixed_network_score"
]].head(20))

df_final = df.copy()

# COMMAND ----------

# DBTITLE 1,SLTMOBITEL mobile footprint (2G/4G/5G coverage, capacity, traffic load)
#Create Mobitel coverage
import numpy as np

# 2G 
df["coverage_2g"] = np.random.uniform(0.6, 1.0, len(df))

#4G
df["coverage_4g"] = np.clip(df["demand_score"] / df["demand_score"].max(), 0, 1)

#5G
df["coverage_5g"] = np.clip(df["gap_score"] / df["gap_score"].max(), 0, 1)

#Mobitel capacity score
df["mobile_capacity_score"] = (
    df["coverage_2g"] * 0.2 +
    df["coverage_4g"] * 0.4 +
    df["coverage_5g"] * 0.4
)


#Trafic load
df["traffic_load"] = df["total_population"] / df["total_population"].max()

#Network pressure index
df["network_pressure"] = df["traffic_load"] - df["mobile_capacity_score"]

#Mobitel coverage
display(df[[
    "gn_division_code",
    "coverage_2g",
    "coverage_4g",
    "coverage_5g"
]].head(20))

#Mobitel capacity score
top_mobile = df.sort_values("mobile_capacity_score", ascending=False).head(10)

display(top_mobile[[
    "gn_division_code",
    "mobile_capacity_score",
    "coverage_4g",
    "coverage_5g"
]])

#Low capacity
low_mobile = df.sort_values("mobile_capacity_score").head(10)

display(low_mobile[[
    "gn_division_code",
    "mobile_capacity_score",
    "coverage_2g",
    "coverage_4g",
    "coverage_5g"
]])

#Trafic load analysis
high_traffic = df.sort_values("traffic_load", ascending=False).head(10)

display(high_traffic[[
    "gn_division_code",
    "traffic_load",
    "mobile_capacity_score",
    "network_pressure"
]])

#Network pressure view
pressure_df = df[[
    "gn_division_code",
    "network_pressure"
]]

display(pressure_df)

#Mobitel segmentation
def mobile_segment(x):
    if x > 0.3:
        return "High Congestion"
    elif x > 0:
        return "Balanced"
    else:
        return "Underutilized"

df["mobile_segment"] = df["network_pressure"].apply(mobile_segment)

display(df["mobile_segment"].value_counts().reset_index())

#2G VS 4G VS 5G
display(df[[
    "gn_division_code",
    "coverage_2g",
    "coverage_4g",
    "coverage_5g"
]])

df_final = df.copy()

# COMMAND ----------

# DBTITLE 1,Internal commercial data (subscriber density, ARPU, churn, product mix)
import numpy as np
import pandas as pd

# =====================================================
# 1. SAFETY PREPARATION
# =====================================================

df = df.copy()

# Convert numeric safely
num_cols = ["total_population", "gap_score"]
for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df.fillna(0, inplace=True)

# =====================================================
# 2. NETWORK FEATURES
# =====================================================

np.random.seed(42)

df["fiber_coverage"] = np.random.uniform(0, 1, len(df))
df["dsl_coverage"] = 1 - df["fiber_coverage"]
df["coverage_radius"] = np.random.uniform(0, 1, len(df))
df["port_availability"] = np.random.uniform(0, 1, len(df))

# Fixed network score
df["fixed_network_score"] = (
    df["fiber_coverage"] * 0.4 +
    df["dsl_coverage"] * 0.3 +
    df["coverage_radius"] * 0.1 +
    df["port_availability"] * 0.2
)

# =====================================================
# 3. DEMAND PROXY (NO AGE DATA AVAILABLE)
# =====================================================

df["working_age"] = df["total_population"] * 0.6
df["young_population"] = df["total_population"] * 0.25
df["elderly_population"] = df["total_population"] * 0.15

# =====================================================
# 4. SUBSCRIBER MODEL
# =====================================================

df["subscribers"] = df["total_population"] * 0.6

# Avoid division by zero
df["subscriber_density"] = np.where(
    df["total_population"] > 0,
    df["subscribers"] / df["total_population"],
    0
)

# =====================================================
# 5. MOBILE LAYER
# =====================================================

df["coverage_2g"] = np.random.uniform(0.6, 1.0, len(df))

df["coverage_4g"] = df["working_age"] / df["working_age"].max()

# Avoid divide by zero
gap_max = df["gap_score"].max() if df["gap_score"].max() != 0 else 1
df["coverage_5g"] = df["gap_score"] / gap_max

# =====================================================
# 6. ARPU MODEL
# =====================================================

df["arpu"] = (
    (df["working_age"] / df["working_age"].max()) * 2000 +
    df["fixed_network_score"] * 1000
)

# =====================================================
# 7. CHURN MODEL
# =====================================================

df["churn"] = (
    (1 - df["fixed_network_score"]) +
    (df["gap_score"] / gap_max)
) / 2

# =====================================================
# 8. COMMERCIAL SCORE
# =====================================================

df["commercial_score"] = (
    df["subscriber_density"] * 0.3 +
    (df["arpu"] / df["arpu"].max()) * 0.4 +
    (1 - df["churn"]) * 0.3
)

# =====================================================
# 9. PRODUCT MIX
# =====================================================

df["fiber_users"] = df["subscribers"] * df["fiber_coverage"]
df["dsl_users"] = df["subscribers"] * df["dsl_coverage"]
df["mobile_users"] = df["subscribers"] * df["coverage_2g"]

# =====================================================
# 10. DASHBOARD TABLES
# =====================================================

#  Top revenue areas
top_arpu = df.sort_values("arpu", ascending=False).head(10)

display(top_arpu[[
    "gn_division_code",
    "arpu",
    "subscriber_density",
    "commercial_score"
]])

# High churn areas
high_churn = df.sort_values("churn", ascending=False).head(10)

display(high_churn[[
    "gn_division_code",
    "churn",
    "gap_score",
    "fixed_network_score"
]])

# Product mix
display(df[[
    "gn_division_code",
    "fiber_users",
    "dsl_users",
    "mobile_users"
]].head(20))

# Product share
product_share = df[[
    "fiber_users",
    "dsl_users",
    "mobile_users"
]].sum().reset_index()

product_share.columns = ["product", "users"]

display(product_share)

#  Commercial performance
display(df[[
    "gn_division_code",
    "arpu",
    "churn",
    "commercial_score"
]])

#Best business opportunity view
display(df[[
    "gn_division_code",
    "gap_score",
    "arpu",
    "churn"
]])

#KPIs
kpi = pd.DataFrame({
    "Metric": ["Avg ARPU", "Avg Churn", "Total Subscribers"],
    "Value": [
        df["arpu"].mean(),
        df["churn"].mean(),
        df["subscribers"].sum()
    ]
})

display(kpi)

df_final = df.copy()