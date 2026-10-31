"""Tagged nonfinite FLOAT METADATA only; no model/value or threshold mutation."""
import math

def safe_metadata(value):
    if isinstance(value,float) and not math.isfinite(value):
        return {'__nonfinite_float__':'nan' if math.isnan(value) else '+inf' if value>0 else '-inf'}
    if isinstance(value,dict):return {k:safe_metadata(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe_metadata(v) for v in value]
    return value
