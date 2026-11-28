"""Export the trained A3C model to docs/model.json for the browser version.

Usage:  python export_weights.py [--model_path ./models/1] [--out docs/model.json]

Each layer is stored as base64-encoded little-endian float64 values (the model's own
precision), so the browser runs exactly the same network as main.py.
"""
import argparse
import base64
import json

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", default="./models/1")
parser.add_argument("--out", default="docs/model.json")
args = parser.parse_args()

state = torch.load(args.model_path, map_location="cpu", weights_only=True)
layers = ["dense1", "dense2", "dense3", "dense4", "dense5", "dense6", "policy", "value"]

out = {"format": "float64-le-base64", "layers": {}}
for name in layers:
    w = state[f"{name}.weight"].numpy().astype("<f8")  # shape (out, in), row-major
    b = state[f"{name}.bias"].numpy().astype("<f8")
    out["layers"][name] = {
        "in": int(w.shape[1]),
        "out": int(w.shape[0]),
        "weight": base64.b64encode(np.ascontiguousarray(w).tobytes()).decode(),
        "bias": base64.b64encode(b.tobytes()).decode(),
    }

with open(args.out, "w") as f:
    json.dump(out, f)

# Reference output for a fixed input, so the browser port can be checked against PyTorch.
probe = torch.linspace(0, 1, 245, dtype=torch.float64)
from a3c import ActorCritic  # noqa: E402

model = ActorCritic(245, 5)
model.load_state_dict(state)
with torch.no_grad():
    value, proba, _ = model(probe)
print(f"wrote {args.out}")
print("probe = linspace(0, 1, 245)")
print("value", float(value[0]))
print("proba", [float(p) for p in proba])
