import pandas as pd

df = pd.read_csv('../../Data/KOI_Data_Cleaned.csv')

df = df.sort_values(
    ["kepid", "koi_period", "koi_num_transits", "koi_model_snr", "koi_depth"],
    ascending=[True, True, False, False, False]
).copy()

df["per_star_idx"] = df.groupby("kepid").cumcount()
df["koi_uid"] = df["kepid"].astype(str) + "_kep_" + df["per_star_idx"].astype(str)

df.insert(1, "koi_uid", df.pop("koi_uid"))
df.drop(columns="per_star_idx", inplace=True)

assert df["koi_uid"].is_unique

df.to_csv('../Data/KOI_Data_Id.csv', index=False)
