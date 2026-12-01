import pandas as pd

df = pd.read_csv("dataset\\signs.csv", header=None)
df = df[df[0] != "a"]          
df.to_csv("dataset\\signs.csv", header=False, index=False)