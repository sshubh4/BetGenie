import pandas as pd
import numpy as np
import csv

#merge parkfactors
p2021_df = pd.read_csv('./parkfactors/parkfactors_2021.csv')
p2021_df['year'] = 2021
p2022_df = pd.read_csv('./parkfactors/parkfactors_2022.csv')
p2022_df['year'] = 2022
p2023_df = pd.read_csv('./parkfactors/parkfactors_2023.csv')
p2023_df['year'] = 2023
p2024_df = pd.read_csv('./parkfactors/parkfactors_2024.csv')
p2024_df['year'] = 2024
p2025_df = pd.read_csv('./parkfactors/parkfactors_2025.csv')
p2025_df['year'] = 2025

parkfactors_all = pd.concat([p2021_df,p2022_df,p2023_df,p2024_df,p2025_df], ignore_index=True)

parkfactors_all.to_csv('./parkfactors/parkfactors_all.csv', index=False)



#Batting and pitching game logs

pitching_df = pd.read_csv('./boxstats/pitching_stats_2021_to_today.csv')
batting_df = pd.read_csv('./boxstats/batting_stats_2021_to_today.csv')
