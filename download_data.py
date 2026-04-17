import urllib.request
import pandas as pd

url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
urllib.request.urlretrieve(url, "sms.tsv")

# Load to check
df = pd.read_csv("sms.tsv", sep='\t', header=None, names=['label', 'message'])
print(df.head())
print(f"Shape: {df.shape}")
print(f"Class distribution:\n{df['label'].value_counts()}")