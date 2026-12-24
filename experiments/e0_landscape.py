"""E0. Exact landscape statistics of SK instances vs N: Hajek's critical
depth d*, Chang's constant rL, Catoni's difficulty D, the gap, the number of
local minima (quotient by the antipodal map), and the ground-state energy."""
import time
import numpy as np
from common import *

out = {}
for N in range(6, 23):
    n_inst = 100 if N <= 16 else (40 if N <= 20 else 12)
    t = time.time()
    rows = []
    for seed in range(n_inst):
        st = landscape_stats(sk_instance(N, seed))
        rows.append([st["dstar"], st["chang_rL"], st["difficulty"], st["gap"],
                     st["n_minima"], st["Emin"] / N])
    out[str(N)] = np.array(rows)
    a = out[str(N)]
    print(f"N={N:2d} d* median {np.median(a[:,0]):.3f}  rL median {np.median(a[:,1]):.1f}  "
          f"D median {np.median(a[:,2]):.2f}  #min median {np.median(a[:,4]):.0f}  ({time.time()-t:.0f}s)", flush=True)
    save("e0_landscape", out)
