import glob
import pandas as pd

# Get all CSV files
csv_files = glob.glob("./teamgamelogs/*.csv")

for file in csv_files:
    # Read the CSV
    df = pd.read_csv(file)

    # Replace OAK with ATH in the TM column
    if "Opp" in df.columns:
        df["Opp"] = df["Opp"].replace("OAK", "ATH")

    # Save back to the same file (overwrite)
    df.to_csv(file, index=False)

print("All files updated successfully.")
