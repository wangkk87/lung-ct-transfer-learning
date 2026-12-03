import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
def make_folds(y, groups, protocol, k=5, seed=42):
    if protocol == "random":
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
