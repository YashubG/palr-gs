"""Minimal pure-PyTorch stand-in for the parts of pytorch3d that GART uses.

Only used if building the real pytorch3d fails (setup.sh falls back to it automatically).
Conventions follow pytorch3d: quaternions are real-first (w, x, y, z).
"""
__version__ = "0.0-shim"
