"""Download and unzip the IQ-OTH/NCCD dataset into data/.
Usage: python src/download_data.py [URL]"""
import sys, os, zipfile, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else "DATASET_URL_PLACEHOLDER"   # ERAU-hosted copy
os.makedirs("data", exist_ok=True); zp = "data/IQ-OTHNCCD.zip"
if not os.path.exists(zp): print("downloading", URL); urllib.request.urlretrieve(URL, zp)
zipfile.ZipFile(zp).extractall("data"); print("extracted to data/")
