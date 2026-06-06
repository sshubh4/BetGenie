import pandas as pd
import glob

csv_files = glob.glob("./teamgamelogs/*.csv")

# Store tuples of (filename, DataFrame)
df_list = [(file, pd.read_csv(file)) for file in csv_files]

for filename, df in df_list:
    print(f"\nPRINTING {filename}")
    empty_season_rows = df[df["Season"].isna() | (df["Season"] == "")]
    print(empty_season_rows)
