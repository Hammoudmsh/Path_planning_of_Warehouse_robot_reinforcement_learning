import warnings
warnings.filterwarnings('ignore')

import os, sys
import numpy as np
import pandas as pd
import seaborn as sb
import datetime
import joblib
import pathlib

# In[2]:

import matplotlib.pyplot as plt
import numpy as np
import pathlib
from tqdm.notebook import tqdm

import os
import time
import random
import numpy as np
import cv2
import torch
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

import seaborn as sn
from pathlib import Path

def seeding(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def get_map(seed = 42, percentage = 50, shape = (10,10)):
	seeding(seed)
	np.random
	






if __name__ == "__main__":
	get_map(seed = 42, percentage =  50, shape = (10, 10))