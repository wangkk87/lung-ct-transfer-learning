"""Download the ImageNet weights used by Keras applications into weights/."""
import os, urllib.request
URLS = {"efficientnetb0_notop.h5": "https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5",
        "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5": "https://storage.googleapis.com/tensorflow/keras-applications/resnet/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5"}
os.makedirs("weights", exist_ok=True)
for f, u in URLS.items():
    p = os.path.join("weights", f)
    if not os.path.exists(p): print("downloading", u); urllib.request.urlretrieve(u, p)
