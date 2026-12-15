"""Make chumpy importable on modern NumPy / Python (>=3.11). Idempotent."""
import importlib.util
import os
import re

spec = importlib.util.find_spec("chumpy")
assert spec is not None, "chumpy not installed (pip install --no-build-isolation chumpy)"
root = os.path.dirname(spec.origin)
for fn in os.listdir(root):
    if not fn.endswith(".py"):
        continue
    p = os.path.join(root, fn)
    s = open(p).read()
    s2 = s.replace(
        "from numpy import bool, int, float, complex, object, unicode, str, nan, inf",
        "from numpy import nan, inf",
    )
    s2 = re.sub(r"inspect\.getargspec\(", "inspect.getfullargspec(", s2)
    if s2 != s:
        open(p, "w").write(s2)
        print("patched", p)
import chumpy  # noqa: E402,F401

print("chumpy OK")
