import pandas as pd

df = pd.read_csv('../../Data/KOI_Data_Reduced.csv')
disp = df["koi_disposition"].astype(str).str.strip().str.upper()

to_drop = df.index[disp == "CANDIDATE"]
df = df.drop(index=to_drop).reset_index(drop=True)

df.to_csv('KOI_Data_Cleaned.csv', index=False)
