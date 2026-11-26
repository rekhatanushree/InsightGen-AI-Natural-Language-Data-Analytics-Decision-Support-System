import os, json, re
import pandas as pd
import numpy as np

NUMERIC_OPS = {"sum", "mean", "median", "min", "max", "count", "top_value", "group_sum", "group_mean", "group_count"}

def dataset_profile(df):
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "missing_values": int(df.isna().sum().sum()),
        "numeric_columns": [str(c) for c in df.select_dtypes(include="number").columns],
        "preview": df.head(5).fillna("").astype(str).to_dict(orient="records")
    }

def _column_match(candidate, columns):
    if candidate is None:
        return None
    candidate = str(candidate).strip().lower()
    for col in columns:
        if str(col).strip().lower() == candidate:
            return col
    for col in columns:
        if candidate in str(col).lower() or str(col).lower() in candidate:
            return col
    return None

def _llm_plan(question, columns, numeric_columns):
    """Ask the LLM for a constrained JSON analysis plan; never ask it to write or execute code."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        schema = {
            "operation": "sum|mean|median|min|max|count|top_value|group_sum|group_mean|group_count|describe|preview",
            "column": "exact dataset column name or null",
            "group_by": "exact dataset column name or null",
            "limit": "integer 1 to 20",
            "reason": "short explanation of intended analysis"
        }
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            response_format={"type": "json_object"},
            messages=[
                {"role":"system","content":"Convert the user's data question into a safe JSON analysis plan. Do not write code, SQL, formulas, or invent columns. Choose only an operation from this schema. If unclear, choose describe. Schema: "+json.dumps(schema)},
                {"role":"user","content":f"Available columns: {columns}. Numeric columns: {numeric_columns}. Question: {question}"}
            ],
            temperature=0
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return None

def _fallback_plan(question, columns, numeric):
    q = question.lower()
    col = _column_match(next((c for c in columns if str(c).lower() in q), None), columns)
    group = None
    if any(w in q for w in ["by ", "per ", "each ", "group", "category", "region", "month"]):
        group = next((c for c in columns if str(c).lower() in q and c != col), None)
    if any(w in q for w in ["highest", "top", "most", "maximum", "largest"]):
        return {"operation":"top_value", "column":col or (numeric[0] if numeric else None), "limit":5}
    if "average" in q or "mean" in q:
        return {"operation":"group_mean" if group else "mean", "column":col or (numeric[0] if numeric else None), "group_by":group}
    if "count" in q or "number of" in q or "how many" in q:
        return {"operation":"group_count" if group else "count", "column":col, "group_by":group}
    if "total" in q or "sum" in q or "revenue" in q or "sales" in q or "profit" in q:
        return {"operation":"group_sum" if group else "sum", "column":col or (numeric[0] if numeric else None), "group_by":group}
    if "minimum" in q or "lowest" in q:
        return {"operation":"min", "column":col or (numeric[0] if numeric else None)}
    if "maximum" in q or "highest" in q:
        return {"operation":"max", "column":col or (numeric[0] if numeric else None)}
    return {"operation":"describe", "column":col}

def analyze_question(df, question):
    columns = list(df.columns)
    numeric = list(df.select_dtypes(include="number").columns)
    plan = _llm_plan(question, [str(c) for c in columns], [str(c) for c in numeric])
    if not plan:
        plan = _fallback_plan(question, columns, numeric)
    op = str(plan.get("operation", "describe")).lower()
    col = _column_match(plan.get("column"), columns)
    group = _column_match(plan.get("group_by"), columns)
    limit = max(1, min(int(plan.get("limit", 10) or 10), 20))

    if op not in NUMERIC_OPS | {"describe", "preview"}:
        op = "describe"
    if op in {"sum","mean","median","min","max","top_value","group_sum","group_mean"}:
        if col is None:
            if numeric: col = numeric[0]
            else: raise ValueError("This question requires a numeric column, but none was detected.")
        if col not in numeric:
            raise ValueError(f"'{col}' is not a numeric column.")
    if op.startswith("group_") and group is None:
        raise ValueError("I couldn't identify the category column to group by. Mention its exact column name.")

    series = pd.to_numeric(df[col], errors="coerce").dropna() if col is not None and col in df else None
    chart = None
    if op == "sum": value = float(series.sum())
    elif op == "mean": value = float(series.mean())
    elif op == "median": value = float(series.median())
    elif op == "min": value = float(series.min())
    elif op == "max": value = float(series.max())
    elif op == "count": value = int(df[col].count()) if col else int(len(df))
    elif op == "top_value":
        result = df[col].value_counts().head(limit)
        rows = [{"label":str(k), "value":int(v)} for k,v in result.items()]
        chart = {"type":"bar", "labels":[r["label"] for r in rows], "values":[r["value"] for r in rows], "title":f"Top values in {col}"}
        value = rows
    elif op in {"group_sum","group_mean","group_count"}:
        if op == "group_count":
            grouped = df.groupby(group, dropna=False).size().sort_values(ascending=False).head(limit)
        else:
            temp = df[[group, col]].copy()
            temp[col] = pd.to_numeric(temp[col], errors="coerce")
            grouped = getattr(temp.groupby(group)[col], op.replace("group_",""))().sort_values(ascending=False).head(limit)
        rows = [{"label":str(k), "value":float(v)} for k,v in grouped.items()]
        chart = {"type":"bar", "labels":[r["label"] for r in rows], "values":[r["value"] for r in rows], "title":f"{op.replace('_',' ').title()} by {group}"}
        value = rows
    elif op == "preview":
        value = df.head(limit).fillna("").astype(str).to_dict(orient="records")
    else:
        value = df.describe(include="all").fillna("").astype(str).to_dict()
    if isinstance(value, (float, np.floating)):
        value = round(float(value), 3)
    explanation = _explain_with_llm(question, op, col, group, value)
    if not explanation:
        explanation = f"Analysis performed using the uploaded dataset: {op.replace('_',' ')}" + (f" on '{col}'" if col else "") + (f", grouped by '{group}'." if group else ".")
    return {"question":question, "operation":op, "column":str(col) if col is not None else None,
            "group_by":str(group) if group is not None else None, "result":value,
            "chart":chart, "explanation":explanation,
            "llm_used": bool(os.getenv("OPENAI_API_KEY"))}

def _explain_with_llm(question, operation, column, group, result):
    key = os.getenv("OPENAI_API_KEY")
    if not key: return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role":"system","content":"Explain this verified dataset analysis in plain language. Do not add facts or numbers not present in the supplied result. Mention limitations if relevant."},
                {"role":"user","content":json.dumps({"question":question,"operation":operation,"column":column,"group_by":group,"verified_result":result}, default=str)}
            ], temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None
