import os
TASK = os.environ.get("LOFT_TASK", "math")
if TASK == "math":
    import math_data as t
elif TASK == "code":
    import code_data as t
else:
    raise ValueError("LOFT_TASK must be math or code")
