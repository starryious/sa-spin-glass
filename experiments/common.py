import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from sk import sk_instance, landscape_stats

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

# The instance studied exactly: N = 13, seed 35 (d* at the ~70th percentile
# of a survey of 200 seeds, 16 local minima on the quotient space).
N_EXACT, SEED_EXACT = 13, 35


def exact_instance():
    J = sk_instance(N_EXACT, SEED_EXACT)
    return J, landscape_stats(J)


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(os.path.join(RESULTS, name + ".json"), "w") as f:
        json.dump(obj, f, default=conv)


def load(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)
