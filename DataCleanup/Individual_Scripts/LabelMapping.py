import pandas as pd

df = pd.read_csv('../Data/KOI_Data_Id.csv')

df = df[df['koi_disposition'].str.strip().str.upper().isin(['CONFIRMED','FALSE POSITIVE'])].copy()
df['label'] = (df['koi_disposition'].str.strip().str.upper() == 'CONFIRMED').astype(int)

label_series = df.pop('label')  # removes and returns the column
df.insert(2, 'label', label_series)

df['label'].value_counts()

df.to_csv('../Data/KOI_Data_Labeled.csv', index=False)