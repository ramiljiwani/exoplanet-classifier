import pandas as pd

df = pd.read_csv('../Data/KOI_Data_Reduced.csv')
disp = df["koi_disposition"].astype(str).str.strip().str.upper()

to_drop = df.index[disp == "CANDIDATE"]
df = df.drop(index=to_drop).reset_index(drop=True)

df = df.sort_values(
    ["kepid", "koi_period", "koi_num_transits", "koi_model_snr", "koi_depth"],
    ascending=[True, True, False, False, False]
).copy()

df["per_star_idx"] = df.groupby("kepid").cumcount()
df["koi_uid"] = df["kepid"].astype(str) + "_kep_" + df["per_star_idx"].astype(str)

df.insert(1, "koi_uid", df.pop("koi_uid"))
df.drop(columns="per_star_idx", inplace=True)

assert df["koi_uid"].is_unique

df = df[df['koi_disposition'].str.strip().str.upper().isin(['CONFIRMED','FALSE POSITIVE'])].copy()
df['label'] = (df['koi_disposition'].str.strip().str.upper() == 'CONFIRMED').astype(int)

label_series = df.pop('label')  # removes and returns the column
df.insert(2, 'label', label_series)

df['label'].value_counts()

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

missing_count = df[FEATURES].isna().sum(axis=1)
completeness_mask = missing_count <= MAX_MISSING_ALLOWED

keep_mask = core_mask & completeness_mask

df_filtered = df.loc[keep_mask].copy()

df_filtered.to_csv('../Data/KOI_Data_Cleaned.csv', index=False)