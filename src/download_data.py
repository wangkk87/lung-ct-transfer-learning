"""Get the IQ-OTH/NCCD dataset into data/.

Usage:
    python src/download_data.py [URL]

If data/IQ-OTHNCCD.zip already exists (for example because you downloaded the
zip by hand from the shared OneDrive link), nothing is downloaded and that file
is used. Otherwise the zip is downloaded from URL.

The Mendeley release is a zip inside a zip, so any inner zip is unpacked too.
At the end the slices are in "data/The IQ-OTHNCCD lung cancer dataset/" with the
sub-folders "Normal cases", "Bengin cases" and "Malignant cases".
"""
import sys, os, zipfile, urllib.request

ZIP = "data/IQ-OTHNCCD.zip"
TARGET = "data/The IQ-OTHNCCD lung cancer dataset"
CLASS_DIRS = ["Normal cases", "Bengin cases", "Malignant cases"]


def ready():
    return all(os.path.isdir(os.path.join(TARGET, d)) for d in CLASS_DIRS)


os.makedirs("data", exist_ok=True)
if ready():
    print("dataset already in", TARGET); sys.exit(0)

URL = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].strip() else None
if not os.path.exists(ZIP):
    if URL is None:
        sys.exit("No dataset found. Download the zip from the link in the report, save it as "
                 f"{ZIP}, and run this script again (or pass a direct download URL).")
    print("downloading", URL)
    urllib.request.urlretrieve(URL, ZIP)

zipfile.ZipFile(ZIP).extractall("data")
# unpack nested zips (the original release contains the image zip inside another zip)
for root, _, files in os.walk("data"):
    for f in files:
        p = os.path.join(root, f)
        if f.lower().endswith(".zip") and os.path.abspath(p) != os.path.abspath(ZIP) and not ready():
            print("unpacking", p)
            zipfile.ZipFile(p).extractall("data")

if not ready():
    sys.exit(f"Could not find the class folders under {TARGET}; check the zip contents.")
print("dataset ready in", TARGET)
