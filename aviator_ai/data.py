"""CSV and manual multiplier parsing with optional chronological metadata."""
import re
import pandas as pd
from .analytics import clean_multipliers

def parse_values(raw: str):
    """Parse pasted values separated by whitespace, commas, or semicolons."""
    parts=[p for p in re.split(r"[\\s,;]+",raw.strip()) if p]
    parsed=[]
    for part in parts:
        token=part.strip().lower().removesuffix("x")
        try:
            parsed.append(float(token))
        except ValueError as exc:
            raise ValueError(f"Invalid multiplier value: {part!r}") from exc
    return clean_multipliers(parsed)

def load_csv(file):
    """Load multiplier history; retain source row and optional parsed timestamp."""
    df=pd.read_csv(file)
    normalized={str(c).strip().lower():c for c in df.columns}
    col=normalized.get("multiplier")
    if col is None:
        numeric=df.select_dtypes(include="number").columns.tolist()
        if len(numeric)!=1:
            raise ValueError("CSV needs a multiplier column or exactly one numeric column.")
        col=numeric[0]

    raw=df[col].astype("string").str.strip().str.lower().str.removesuffix("x")
    numeric_values=pd.to_numeric(raw,errors="coerce")
    valid=numeric_values.notna() & numeric_values.ge(1.0)
    if not valid.any():
        raise ValueError("CSV contains no valid multipliers >= 1.0.")

    result=pd.DataFrame({
        "source_row":df.index[valid].to_numpy()+2,
        "multiplier":numeric_values[valid].astype(float).to_numpy(),
    })
    time_col=next((normalized[k] for k in ("timestamp","time","created_at","date","datetime") if k in normalized),None)
    if time_col is not None:
        parsed_time=pd.to_datetime(df.loc[valid,time_col],errors="coerce",utc=True)
        if parsed_time.notna().all():
            result["timestamp"]=parsed_time.to_numpy()
            result=result.sort_values("timestamp",kind="stable").reset_index(drop=True)
        else:
            result["timestamp"]=parsed_time.to_numpy()
            result=result.reset_index(drop=True)
    else:
        result=result.reset_index(drop=True)
    result.insert(0,"round",range(1,len(result)+1))
    return result
