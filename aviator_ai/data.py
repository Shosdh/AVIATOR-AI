"""CSV and manual multiplier parsing."""
import re
import pandas as pd
from .analytics import clean_multipliers

def parse_values(raw:str):
    parts=[p for p in re.split(r"[\s,;]+",raw.strip()) if p]
    return clean_multipliers([float(p.lower().replace("x","")) for p in parts])

def load_csv(file):
    df=pd.read_csv(file)
    normalized={str(c).strip().lower():c for c in df.columns}
    col=normalized.get("multiplier")
    if col is None:
        numeric=df.select_dtypes(include="number").columns.tolist()
        if len(numeric)!=1: raise ValueError("CSV needs a multiplier column or exactly one numeric column.")
        col=numeric[0]
    x=clean_multipliers(pd.to_numeric(df[col],errors="coerce").dropna())
    return pd.DataFrame({"round":range(1,len(x)+1),"multiplier":x})
