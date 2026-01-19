import pandas as pd
import os
from tqdm import tqdm
import traceback

from classification_proc import classify

num_tiles = 5000

csv_name = f'out_all_{num_tiles}.csv'

def classify_all():
    if not os.path.exists(csv_name):
        classifications = {
            "fname": [],
            "lymphocytes": [],
            "tumor cells": [],
            "coordinates": []
        }
    else:
        classifications = pd.read_csv(csv_name).to_dict(orient='list')

    path = '/mnt/research/viewer/data/projects/32/'
    for f in tqdm(os.listdir(path)):
        if not os.path.isfile(os.path.join(path, f)) or f in classifications['fname']:
            continue

        try:
            classification_set_lyc, classification_set_tumor, tile_coords = classify(os.path.join(path, f), num_tiles, 500)
        except Exception as e:
            print(traceback.format_exception(e))
            classifications["fname"].append(f)
            classifications["lymphocytes"].append(None)
            classifications["tumor cells"].append(None)
            classifications["coordinates"].append(None)
        else:
            classifications["fname"].append(f)
            classifications["lymphocytes"].append(classification_set_lyc)
            classifications["tumor cells"].append(classification_set_tumor)
            classifications["coordinates"].append(tile_coords)
    
        df = pd.DataFrame(classifications)
        df.to_csv(csv_name, index=False)
    
    return classifications

classifications = classify_all()


