
import requests
from clint.textui import progress
import zipfile
import io
import sys

file = 'data_2.zip'
folder = 'data'
url_string = 'https://alexandria.physik3.uni-goettingen.de/downloads/tk_icra_2020/data_2.zip'




r = requests.get(url_string, stream=True)
with open(file, 'wb') as f:
    total_length = int(r.headers.get('content-length'))
    for chunk in progress.bar(r.iter_content(chunk_size=1024), expected_size=(total_length/1024) + 1): 
        if chunk:
            f.write(chunk)
            f.flush()

with zipfile.ZipFile(file, 'r') as zip_ref:
    zip_ref.extractall(folder)