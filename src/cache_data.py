import sys,numpy as np; sys.path.insert(0,sys.argv[2]); from load import load
X,y,num,orig=load(sys.argv[1],224); np.savez_compressed(sys.argv[3],X=X,y=y,num=num,orig=orig); print(X.shape)
