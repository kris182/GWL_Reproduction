import glob, pandas as pd
for f in glob.glob("**/trust_results*.csv", recursive=True):
    if ".venv" in f:
        continue
    d = pd.read_csv(f)
    print(f, len(d), f"{((d.y >= d.lo) & (d.y <= d.hi)).mean()*100:.1f}%")