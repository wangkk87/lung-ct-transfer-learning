import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, confusion_matrix
def compute(y, P):
    p = P.argmax(1); r = recall_score(y, p, average=None, labels=[0,1,2], zero_division=0)
    return dict(acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                rec_normal=r[0], rec_benign=r[1], rec_malignant=r[2],
                auc=roc_auc_score(y, P, multi_class="ovr", average="macro"),
                cm=confusion_matrix(y, p, labels=[0,1,2]).tolist())
