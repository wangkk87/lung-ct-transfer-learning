import sys, numpy as np; sys.path.insert(0, sys.argv[1]); from groups import find_groups
d = np.load(sys.argv[2]); g = find_groups(d["X"], d["y"])
np.save(sys.argv[3], g); print("groups:", [len(np.unique(g[d['y']==k])) for k in range(3)], "total", len(np.unique(g)))
