import pandas as pd

df = pd.read_csv('../Data/KOI_Data_Labeled.csv')

FEATURES = [
    "koi_period","koi_impact","koi_duration","koi_depth","koi_ror","koi_srho",
    "koi_dor","koi_max_mult_ev","koi_model_snr","koi_num_transits",
    "koi_steff","koi_slogg","koi_srad","koi_kepmag",
]
CORE_ALL = ["koi_model_snr", "koi_depth", "koi_period"]
CORE_ONE_OF = ["koi_duration", "koi_num_transits"]
MAX_MISSING_ALLOWED = 4

core_all_present = df[CORE_ALL].notna().all(axis=1)
core_one_present = df[CORE_ONE_OF].notna().any(axis=1)
core_mask = core_all_present & core_one_present

# Overall completeness rule:
missing_count = df[FEATURES].isna().sum(axis=1)
completeness_mask = missing_count <= MAX_MISSING_ALLOWED

# Combined keep mask:
keep_mask = core_mask & completeness_mask

# --- 3) Apply filters ---
df_filtered = df.loc[keep_mask].copy()

df_filtered.to_csv('../Data/KOI_Data_Filtered.csv', index=False)