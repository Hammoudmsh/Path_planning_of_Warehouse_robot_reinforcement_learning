# -*- coding: utf-8 -*-
"""
Created on Sat Oct 14 09:23:47 2023

@author: Moham
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_map_datasets(map_dataset: str = 'data/data_2/maze_10x10_rnd/', maps_num = 10):
    
    x = np.loadtxt(map_dataset + 'inputs.dat')
    s_map = np.loadtxt(map_dataset + 's_maps.dat')
    g_map = np.loadtxt(map_dataset + 'g_maps.dat')
    y = np.loadtxt(map_dataset + 'outputs.dat')
    map_size = [int(np.sqrt(len(x[0]))), int(np.sqrt(len(x[0])))]
        
    MAPS = []
    OUTS = []
    STATS = []
    GOALS = [] 
    DENSITY = []
    for i in range(len(x[0:maps_num])):
        MAPS.append(x[i].reshape(map_size[0],map_size[1]))
        OUTS.append(y[i].reshape(map_size[0],map_size[1]))
        s_tmp = s_map[i].reshape(map_size[0],map_size[1])
        g_tmp = g_map[i].reshape(map_size[0],map_size[1])
        t = np.where(s_tmp == 1)
        s_coors = (t[0][0], t[1][0])
        
        t = np.where(g_tmp == 1)
        g_coors = (t[0][0], t[1][0])
        
        STATS.append(s_coors)
        GOALS.append(g_coors)
        
        t = np.mean(MAPS[i])
        DENSITY.append(t)
    print(f"Dataset loaded: {map_dataset} of length {len(MAPS)}")
    #print(set(DENSITY))
    return MAPS, OUTS, s_map, g_map, STATS, GOALS, DENSITY


# MAPS, OUTS, s_map, g_map, STATS, GOALS, DENSITY = read_map_datasets(map_dataset = 'data/data_2/maze_10x10_rnd/', maps_num = -1)


# x = np.array([
#     [1,2],
#     [4,5]
#     ])

# print(isinstance(x, np.ndarray))

# RESULTS_DICT = {"map0": {"col1":1, "col2":2},
#      "map1": {"col1":3, "col2":4}
#      }


# ttt = pd.DataFrame.from_dict(RESULTS_DICT).T
# ttt.to_csv(f"hereqqqqqq.csv", index=False)


# RESULTS_DICT = {"col1": {"map0":1, "map1":1, "map2":12},
#      "col2": {"map0":3, "map1":4, "map2":40},
#      "col3": {"map0":5, "map1":12, "map1":4}
#      }


# ttt = pd.DataFrame.from_dict(RESULTS_DICT)
# ttt.to_csv(f"ddddddd.csv")

# print(ttt)

# out_avg_per_density = ttt.groupby('col1').mean()
# print(out_avg_per_density)

f1, ax1  = plt.subplots(1, 1, figsize=(10,5), tight_layout=True)    
f2, ax2  = plt.subplots(1, 1, figsize=(10,5), tight_layout=True)    
f3, ax3  = plt.subplots(1, 1, figsize=(10,5), tight_layout=True)    
f4, ax4  = plt.subplots(1, 1, figsize=(10,5), tight_layout=True)    

out_avg_per_density = pd.read_csv("out_avg_per_density.csv")

ax_all =[ax1, ax2, ax3, ax4]


for kk, metric in enumerate(["mean_reward", "last_reward", "mean_time", "last_time"]):
    for alg in ["Qlearning", "SARSA","EXP_SARSA"]:
        out_avg_per_density.plot(x = "Density", y=f'{metric}_{alg}', label = alg, ax = ax_all[kk])


