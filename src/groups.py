"""Recover approximate patient (scan) groups. File names carry no patient ID, but
consecutively numbered files are mostly adjacent slices of one scan. Two slices of the
same class are linked if (a) they are consecutive files with correlation >= T_CONSEC, or
(b) any pair has correlation > T_PAIR. Groups = connected components of this graph."""
import numpy as np
from PIL import Image
from scipy.sparse.csgraph import connected_components
T_CONSEC, T_PAIR = 0.8, 0.9
def slice_vectors(X, size=64):
    S = np.array([np.asarray(Image.fromarray(x).resize((size, size)), dtype=np.float32).ravel() for x in X])
    S -= S.mean(1, keepdims=True); S /= np.linalg.norm(S, axis=1, keepdims=True)
    return S
def find_groups(X, y):
    S = slice_vectors(X); groups = np.empty(len(y), int); offset = 0
    for k in np.unique(y):
        ii = np.flatnonzero(y == k); C = S[ii] @ S[ii].T
        A = (C > T_PAIR)
        c = np.sum(S[ii[:-1]] * S[ii[1:]], 1)
        for j in np.flatnonzero(c >= T_CONSEC): A[j, j+1] = A[j+1, j] = True
        n, lab = connected_components(A, directed=False)
        groups[ii] = lab + offset; offset += n
    return groups
