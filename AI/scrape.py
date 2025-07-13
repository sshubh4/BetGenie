import pandas as pd

df = pd.read_csv('./boxstats/final_team_logs.csv')
list_under_9 = [entry for entry in df['num_batters'] if entry < 9]

print(list_under_9)
