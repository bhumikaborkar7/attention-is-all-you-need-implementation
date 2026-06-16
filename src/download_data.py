import kagglehub
import os
import pandas as pd

# Download dataset
path = kagglehub.dataset_download("kaushal2896/english-to-german")
print("Downloaded at:", path)

file_path = os.path.join(path, "deu.txt")

print("Using file:", file_path)

# deu.txt format = tab-separated
df = pd.read_csv(file_path, sep="\t", header=None)

# Usually format:
# col0 = English
# col1 = German
df = df.iloc[:, [0, 1]]
df.columns = ["en", "de"]

# Clean
df = df.dropna()
df = df.sample(n=min(1000, len(df)), random_state=42)

# Save
with open("train_1k.txt", "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        f.write(row["en"].strip() + "\t" + row["de"].strip() + "\n")

print("Saved → train_1k.txt")