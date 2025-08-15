import time
import pandas as pd
import numpy as np
import antropy as ant
from scipy import stats

df = pd.read_csv("ifnDataset/seizure_features_scaled2.csv")
feature_list = df.columns
correlation_df = pd.DataFrame(columns=['feature','region_count','total_volume','NHS3'])

for column in correlation_df.columns:
    columnArray = []

    if column != 'feature':
        for i in range(2,36):
            #print(len(df[f"{feature_list[i]}"]))
            #print(len(df[f"{column}"]))
            rho = stats.spearmanr(df[f"{feature_list[i]}"],df[f"{column}"]).pvalue
            print(f"ρ = {rho}, {feature_list[i]} against {column}")
            columnArray.append(rho)
    else:
        for i in range(2,36):
            columnArray.append(df.columns[i])

    correlation_df[column] = np.array(columnArray)

print(correlation_df.head())
correlation_df.to_csv("ifnDataset/p_matrix.csv")



    
    


    






    

    