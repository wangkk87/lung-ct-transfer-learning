import os, re, numpy as np
from PIL import Image
CLASSES=[("Normal cases","Normal"),("Bengin cases","Benign"),("Malignant cases","Malignant")]
def load(root, size=224):
    X=[];y=[];num=[];orig=[]
    for k,(d,_) in enumerate(CLASSES):
        fs=sorted(os.listdir(os.path.join(root,d)), key=lambda f:int(re.search(r'\((\d+)\)',f).group(1)))
        for f in fs:
            im=Image.open(os.path.join(root,d,f)); orig.append(im.size)
            X.append(np.asarray(im.convert('L').resize((size,size),Image.BILINEAR),dtype=np.uint8))
            y.append(k); num.append(int(re.search(r'\((\d+)\)',f).group(1)))
    return np.array(X),np.array(y),np.array(num),np.array(orig)
