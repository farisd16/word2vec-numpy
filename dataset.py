import os
from urllib import request
import zipfile


def prepare_dataset():
    URL = "http://mattmahoney.net/dc/text8.zip"
    DATA_DIR = "data"
    ZIP_PATH = os.path.join(DATA_DIR, "text8.zip")
    TXT_PATH = os.path.join(DATA_DIR, "text8")

    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(TXT_PATH):
        print("Downloading text8...")
        request.urlretrieve(URL, ZIP_PATH)

        print("Extracting text8...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

        print("Done.")
    else:
        print("text8 already downloaded.")
