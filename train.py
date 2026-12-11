#!/usr/bin/env python
# coding: utf-8

# In[1]:


import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import datetime
import pathlib
import cv2
# In[2]:
import os
import torch
from scipy.spatial import distance

import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
import time

# import common
# from ML_DL_utilis import MLDL_utilitis
from utilis_map import plot_algorithm,readMap
import Qparsing_file
# plt.rcParams['axes.titlecolor']= 'black'
# plt.rcParams['axes.titlesize']= 'xx-large'
# plt.rcParams['figure.dpi']=  100
# # plt.rcParams['figure.figsize']= [6.4, 4.8]
# plt.rcParams['figure.labelsize']= 'xx-large'
# plt.rcParams['figure.titlesize']= 'xx-large'
# plt.rcParams['font.size']= 16.0
# plt.rcParams['legend.fontsize']= 'large'
# plt.rcParams['xtick.labelsize']= 'xx-large'
# plt.rcParams['ytick.labelsize']= 'xx-large'

def seeding(seed):
    # np.random.seed(seed)
    # os.environ["PYTHONHASHSEED"] = str(seed)
    # np.random.seed(seed)
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    # torch.backends.cudnn.deterministic = True
    pass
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
        MAPS.append((1-x[i].reshape(map_size[0],map_size[1])).astype(int))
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



class envirement:
    def __init__(self, map_filename_array, goal = (0, 5)):
        self.actions = ['up', 'right', 'down', 'left']
        
        if isinstance(map_filename_array, np.ndarray):
           self.map =  map_filename_array
        elif '.map' in map_filename_array:
            map_grid, self.map, map_grid_str = readMap("Berlin_0_256.map")
        elif '.txt' in map_filename_array:
            # self.map = np.random.randint(0,2, (10,10))# 
            self.map = np.loadtxt(map_filename_array).astype(int)
        


        self.environment_rows, self.environment_columns = self.map.shape
        self.Q = np.zeros((self.environment_rows, self.environment_columns, 4))
        self.rewards = -1. + (1-self.map) * -99#np.full((environment_rows, environment_columns), -100.)
        # self.rewards = np.full((self.environment_rows, self.environment_columns), 0)

        self.rewards[goal[0], goal[1]] = 100.
        self.goal = goal


    def get_Q(self, s, action):
        r,c = s
        return self.Q[r, c, action]

    def set_Q(self, s, action, val):
        r,c = s
        self.Q[r, c, action] = val


    def get_R(self, s):
        r,c = s
        return self.rewards[r,c]
    def isogoal(self, s):
        r, c = s
        return r == self.goal[0] and c == self.goal[1]

    def isobstacle(self, s):
        r, c = s
        return self.map[r,c] == 0

    #define a function that determines if the specified location is a terminal state
    def is_terminal_state(self, s):
        # r, c = s
        return  self.isobstacle(s) or self.isogoal(s)
         

      #   # self.map[current_row_index, current_column_index] == 0.:
      #   return False
      # else:
      #   return True


    #define a function that will choose a random, non-terminal starting location


    def get_starting_location(self):
        seeding(42)
        #get a random row and column index
        r = np.random.randint(self.environment_rows)
        c = np.random.randint(self.environment_columns)
        #continue choosing random row and column indexes until a non-terminal state is identified
        #(i.e., until the chosen state is a 'white square').
        #ii = 0
        while self.is_terminal_state((r, c)):# and ii<100:
            #ii +=1
            r = np.random.randint(self.environment_rows)
            c = np.random.randint(self.environment_columns)
        return (r, c)

    #define an epsilon greedy algorithm that will choose which action to take next (i.e., where to move next)
    def get_next_action(self, s, epsilon):
        seeding(42)
        r, c = s
        #if a randomly chosen value between 0 and 1 is less than epsilon, 
        #then choose the most promising value from the Q-table for this state.
        # if np.random.random() > epsilon:
        #     return np.random.randint(4)
        # else:
        #     return np.argmax(self.Q[r, c])
        if np.random.uniform(0, 1) < epsilon:
            return np.random.randint(4)
        else:
            return np.argmax(self.Q[r, c])
        # 
            


    # #define an epsilon greedy algorithm that will choose which action to take next (i.e., where to move next)
    # def get_next_action(self, current_row_index, current_column_index, epsilon):
    #     #if a randomly chosen value between 0 and 1 is less than epsilon, 
    #     #then choose the most promising value from the Q-table for this state.
    #     if np.random.uniform(0, 1) < epsilon:
    #         return np.random.randint(4)
    #     else:
    #         return np.argmax(self.Q[current_row_index, current_column_index])
            


    #define a function that will get the next location based on the chosen action
    def get_next_location(self, s, action_index):
        r, c = s
        r_ = r
        c_ = c
        if self.actions[action_index] == 'up' and r > 0:
            r_ -= 1
        elif self.actions[action_index] == 'right' and c < self.environment_columns - 1:
            c_ += 1
        elif self.actions[action_index] == 'down' and r < self.environment_rows - 1:
            r_ += 1
        elif self.actions[action_index] == 'left' and c > 0:
            c_ -= 1
        return (r_, c_)

    #Define a function that will get the shortest path between any location within the warehouse that 
    #the robot is allowed to travel and the item packaging location.
    def get_shortest_path(self, s):
        shortest_path = []
        # start_row_index, start_column_index = s
        if self.is_terminal_state(s):
            return []
        shortest_path.append([s[0], s[1]])
        s_start = s
        i = 0
        #continue moving along the path until we reach the goal (i.e., the item packaging location)
        while not self.is_terminal_state(s_start):
            #get the best action to take
            action_index = self.get_next_action(s_start, 0)
            # print(s_start, self.actions[action_index])

            s_start = self.get_next_location(s_start, action_index)

            shortest_path.append([s_start[0], s_start[1]])

            # if i > (self.environment_columns * self.environment_rows):
            #     break
            # i += 1
        return shortest_path
    

    def plot_env(self, show, filename):
        plot_algorithm(map = '', map_arr = self.map, map_size = self.map.shape[0], fileName = filename, show = False)

    def plot_Q1_with_without_s_g_path(self, start = None, goal = None, path = [], show = False, quanti = True, filename = "qtable.png", show_policy = False):
        if quanti is False:
            Q = self.Q
            fs = 'small'
        else:
            Q = self.Q.copy()#np.argsort()
            # Q = np.argsort(self.Q.copy())
            # Q = self.Q

            # Q = self.Q

#         print(q)
        # fs = 'xx-large'

        ROWS = Q.shape[0]
        COLUMNS = Q.shape[1]
        # 1positions = [(x,y) for x in range(ROWS) for y in range(COLUMNS)]

        fig, ax = plt.subplots(1, 1, figsize=(ROWS+2,COLUMNS+2), tight_layout=True)   

        preferred_colors = {
            "start":'cyan',
            "goal":'skyblue',
            "path":"wheat",
            "obstacle":'black',
            "free":'white'
        }
    
    
        COLORS = ['black','white']
        data = self.map.copy()
        if goal is  None:
            data[self.goal[0], self.goal[1]] = 2
            COLORS.append(preferred_colors["goal"])
        else:
            data[goal[0], goal[1]] = 2
            COLORS.append(preferred_colors["goal"])


        if start is not None:
            data[start[0], start[1]] = 3
            COLORS.append(preferred_colors["start"])
        
#         print("path       ", path)
        if path is not None:
            COLORS.append(preferred_colors["path"])
            for p in path[1:-1]:
                data[p[0], p[1]] = 4




        
        
        
        
        from matplotlib import colors

        cmap = colors.ListedColormap(COLORS)
        names = ['^', '>', 'V', '<']
        ax.matshow(data, cmap=cmap)
        space = "   "
        for r in range(ROWS):
            for c in range(COLUMNS):
                node = Q[r,c]
                # num_max = np.sum(node == node.max(axis=-1, keepdims=True), axis=-1)>1
                if show_policy:
                    max_idx = (node == node.max(axis=-1, keepdims=True)).astype(int)
                    up    = names[0]  if max_idx[0] else ''    
                    right = names[1]  if max_idx[1] else ''
                    down  = names[2]  if max_idx[2]else  ''
                    left  = names[3]  if max_idx[3] else ''
                    s = ''
                    fs = 25
                    # print(np.sum(max_idx))
                    if np.sum(max_idx)==1:#max_idx[0] + max_idx[1] + max_idx[2] + max_idx[3]:
                        s = f'{up}{left}{right}{down}'
                    else:
                        s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'
                else:
                    up, right, down, left = node#['up', 'right', 'down', 'left']
                    up, right, down, left  = round(up,3),round(right,3), round(down,3), round(left,3)
                    fs = 'medium'
                    s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'

                # s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'
                # s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'
                # s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'
                #             s = f'up: {up}\nRight: {right}\nDown: {down}\nLeft{left}{space}'
                if start is not None and r == start[0] and c == start[1]:
                    # s += f"\n{space}S"
                    pass
                elif goal is not None and  r == self.goal[0] and c == self.goal[1]:
                    s = f"\n{space}G"
                    
                    
                if (data[r][c]) != 0: 
                    ax.text(c, r, s, ha='center', va='center', fontsize = fs, color='black' if (data[r][c]) == 0 else 'black')
        # plt.axis('off')
        plt.xticks(range(ROWS))
        plt.yticks(range(COLUMNS))
        plt.grid(False)

        for i in np.arange(-0.5,ROWS,1):
            plt.axvline(x = i, color = 'r', label = '', linewidth = 3)

        for i in np.arange(-0.5,COLUMNS,1):
            plt.axhline(y = i, color = 'r', label = '', linewidth = 4)



        if path is not None:
            for i, cell in enumerate(path):
                if i != 0:
                    x1,y1 = path[i-1]
                    x2,y2 = path[i]
                    plt.plot([y1,y2],[x1,x2],color='g', linewidth=2)


        if filename:
            plt.savefig(filename)
        if show is False:
            plt.close()
        plt.close()

"""
    def plot_Q1_with_without_s_g_path(self, start = None, goal = None, path = [], show = False, quanti = True, filename = "qtable.png"):
        if quanti is False:
            Q = self.Q
            fs = 'medium'
        else:
            Q = np.argsort(self.Q.copy())
            # Q = np.argsort(self.Q.copy())
            # Q = self.Q

            # Q = self.Q

            fs = 'xx-large'
#         print(q)
        
        ROWS = Q.shape[0]
        COLUMNS = Q.shape[1]
        # 1positions = [(x,y) for x in range(ROWS) for y in range(COLUMNS)]

        fig, ax = plt.subplots(1, 1, figsize=(ROWS+2,COLUMNS+2), tight_layout=True)   

        preferred_colors = {
            "start":'cyan',
            "goal":'green',
            "path":"wheat",
            "obstacle":'black',
            "free":'white'
        }
    
    
        COLORS = ['black','white']
        data = self.map.copy()
        if goal is  None:
            data[self.goal[0], self.goal[1]] = 2
            COLORS.append(preferred_colors["goal"])
        else:
            data[goal[0], goal[1]] = 2
            COLORS.append(preferred_colors["goal"])
        if start is not None:
            data[start[0], start[1]] = 3
            COLORS.append(preferred_colors["start"])
        
#         print("path       ", path)
        if path is not None:
            COLORS.append(preferred_colors["path"])
            for p in path:
                data[p[0], p[1]] = 4

        
        
        
        
        from matplotlib import colors

        cmap = colors.ListedColormap(COLORS)

        ax.matshow(data, cmap=cmap)
        space = "   "
        for r in range(ROWS):
            for c in range(COLUMNS):
                node = Q[r, c]
                if r==0 and c == 1:
                    print(node)
            
                up, right, down, left = node#['up', 'right', 'down', 'left']
                up, right, down, left  = round(up,3),round(right,3), round(down,3), round(left,3)
                s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'
                s = f'{space}{up}{space}\n{left}{space}{right}\n{space}{down}{space}'
                #             s = f'up: {up}\nRight: {right}\nDown: {down}\nLeft{left}{space}'
                
                if start is not None and r == start[0] and c == start[1]:
                    s += f"\n{space}Start"
                elif goal is not None and  r == self.goal[0] and c == self.goal[1]:
                    s += f"\n{space}Goal"
                
                    
                if (data[r][c]) != 0: 
                    ax.text(c, r, s, ha='center', va='center', fontsize = fs, color='black' if (data[r][c]) == 0 else 'black')
        plt.axis('off')
        for i in np.arange(-0.5,ROWS,1):
            plt.axvline(x = i, color = 'g', label = '', linewidth = 3)

        for i in np.arange(-0.5,COLUMNS,1):
            plt.axhline(y = i, color = 'g', label = '', linewidth = 3)

        if filename:
            plt.savefig(filename)
        if show is False:
            plt.close()


"""









class uts:
    def __init__(self):
        pass
    def plot_results(self, steps = None, cost = None, saveTo = None, suffix = ''):
            if steps is None:
                steps = self.episode_lengths
            if cost is None:
                cost = self.all_costs
            size = (7,5)
            plt.style.use(plt.style.available[4])
            f, ax1  = plt.subplots(1, 1, figsize=size, tight_layout=True)   
            ax1.plot(np.arange(len(steps)), steps, 'b')
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('Steps')
            ax1.set_title('Episode via steps')
            plt.savefig(f"{saveTo}Episode via steps_{suffix}.png")


            f, ax2  = plt.subplots(1, 1, figsize=size, tight_layout=True)   
            ax2.plot(np.arange(len(cost)), cost, 'r')
            ax2.set_xlabel('Episode')
            ax2.set_ylabel('Cost')
            ax2.set_title('Episode via cost')
            plt.savefig(f"{saveTo}Episode via cost_{suffix}.png")

            f, ax3  = plt.subplots(1, 1, figsize=size, tight_layout=True)   
            ax3.plot(np.arange(len(steps)), steps, 'b')
            ax3.set_title('Episode via steps')
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('Steps')
            plt.savefig(f"{saveTo}Episode via steps_{suffix}.png")

            f, ax3  = plt.subplots(1, 1, figsize=size, tight_layout=True)   
            ax3.plot(np.arange(len(cost)), cost, 'r')
            ax3.set_title('Episode via cost')
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('Cost')
            plt.savefig(f"{saveTo}Episode via cost_{suffix}.png")

            f, ax4  = plt.subplots(1, 1, figsize=size, tight_layout=True)   
            ax4.plot(np.arange(len(cost)), cost, 'r')
            ax4.set_title('Episode via time')
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Time')
            plt.savefig(f"{saveTo}Episode via time_{suffix}.png")

class Qlearning_agent(uts):
    def __init__(self, MAP_NAME, epsilon = 0.9, gamma = 0.9, lr = 0.9, episods_num = 3, epsilon_decay_scheduler = {'enable': True, 'start':1.0, 'decay':0.9999, 'min':0.05}, GOAL = (5,9)):
        #define training parameters
        self.epsilon = epsilon #the percentage of time when we should take the best action (instead of a random action)
        self.gamma = gamma #discount factor for future rewards
        self.lr = lr #the rate at which the AI agent should learn
        self.episods_num = episods_num #the rate at which the AI agent should learn
        self.agent_name = "Qlearning"    
        self.envirement = envirement(MAP_NAME, goal = GOAL)
        self.epsilon_decay_scheduler = epsilon_decay_scheduler
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = self.epsilon_decay_scheduler['start'] 

    def epsillon_scheduler(self):
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = max(self.epsilon*self.epsilon_decay_scheduler["decay"], self.epsilon_decay_scheduler["min"])

    def update(self, state1, state2, Q_old, reward, action1, action2 = None):
        r1, c1 = state1
        r2, c2 = state2  
        

        Q_new =  Q_old + self.lr * (
                                    reward + self.gamma * np.max(self.envirement.Q[r2, c2]) - Q_old
                                    )
        self.envirement.set_Q(state1, action1, Q_new)


    def train(self):
        self.episode_lengths = [0]*self.episods_num
        self.all_costs = [0]*self.episods_num
        self.all_rewards = [0]*self.episods_num
        self.all_times = [99]*self.episods_num


        # Q_prev = self.envirement.Q.copy()
        for episode in tqdm(range(self.episods_num), desc = "Training: Q-Learning", total = self.episods_num):
            time_start = time.time()
            #get the starting location for this episode
            state1 = self.envirement.get_starting_location()
            # action1 = self.envirement.get_next_action(state1, self.epsilon)
            while not self.envirement.is_terminal_state(state1):
                action1 = self.envirement.get_next_action(state1, self.epsilon)
                state2 = self.envirement.get_next_location(state1, action1)

                reward = self.envirement.get_R(state2)
                Q_old = self.envirement.get_Q(state1, action1)

                self.update(state1, state2, Q_old, reward, action1, action2 = None)


                self.all_costs[episode] += Q_old
                self.all_rewards[episode] += reward
                self.episode_lengths[episode] += 1
                state1 = state2 
            self.all_times[episode] = float(time.time() - time_start)               
            self.epsillon_scheduler()




        mean_reward = np.array(self.all_rewards).mean()
        last_reward = self.all_rewards[-1]

        # print(last_reward, "************")
        mean_time = np.array(self.all_times).mean()


        self.history = {"alg":self.agent_name, "episode_lengths": self.episode_lengths, "all_costs": self.all_costs, "all_rewards":self.all_rewards, "all_times":self.all_times, "mean_time":mean_time, "mean_reward":mean_reward, "last_reward":last_reward}
        return self.history 





#     def train_Q(self):
#         self.episode_lengths = [0]*self.episods_num
#         self.all_costs = [0]*self.episods_num
#         self.all_rewards = [0]*self.episods_num

#         for episode in tqdm(range(self.episods_num), desc = "Training: Q-Learning"):
#             #get the starting location for this episode
#             r1, c1 = self.envirement.get_starting_location()
#             a1 = self.envirement.get_next_action(r1, c1, self.epsilon)

#             while not self.envirement.is_terminal_state(r1, c1):
#                 r2, c2 = self.envirement.get_next_location(r1, c1, a1)
#                 R = self.envirement.rewards[r2, c2]
#                 Q_old = self.envirement.Q[r1, c1, a1]
#                 self.envirement.Q[r1, c1, a1] =  Q_old + self.lr * (
#                                             R + self.gamma * np.max(self.envirement.Q[r2, c2]) - Q_old
#                                             )

#                 self.all_costs[episode] += Q_old
#                 self.all_rewards[episode] += R
#                 self.episode_lengths[episode] += 1                

#                 r , c = r_, c_
#         return {"alg":"QLearning", "episode_lengths": self.episode_lengths, "all_costs": self.all_costs, "all_rewards":self.all_rewards}

class SARSA_agent(uts):
    def __init__(self, MAP_NAME, epsilon = 0.9, gamma = 0.9, lr = 0.9, episods_num = 3, epsilon_decay_scheduler = {'enable': True, 'start':1.0, 'decay':0.9999, 'min':0.05},GOAL = (5,9)):
        #define training parameters
        self.epsilon = epsilon #the percentage of time when we should take the best action (instead of a random action)
        self.gamma = gamma #discount factor for future rewards
        self.lr = lr #the rate at which the AI agent should learn
        self.episods_num = episods_num #the rate at which the AI agent should learn
        self.agent_name = "SARSA"    
        self.envirement = envirement(MAP_NAME, goal = GOAL)
        self.epsilon_decay_scheduler = epsilon_decay_scheduler
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = self.epsilon_decay_scheduler['start'] 
    def epsillon_scheduler(self):
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = max(self.epsilon*self.epsilon_decay_scheduler["decay"], self.epsilon_decay_scheduler["min"])
            # print("eps", self.epsilon)

    # def update(self, state1, state2, Q_old, reward, action1, action2):
    #     Q_new =  Q_old + self.lr * (
    #                                 reward + self.gamma * self.envirement.get_Q(state2, action2) - Q_old
    #                                 )
    #     self.envirement.set_Q(state1, action1, Q_new)

    def train(self):
        self.episode_lengths = [0]*self.episods_num
        self.all_costs = [0]*self.episods_num
        self.all_rewards = [0]*self.episods_num
        self.all_times = [0]*self.episods_num







        for episode in tqdm(range(self.episods_num), desc = "Training: SARSA", total = self.episods_num):
            # if episode%5000 == 0:
            #     print(episode)
            time_start = time.time()

            #get the starting location for this episode
            s = self.envirement.get_starting_location()
            a = self.envirement.get_next_action(s, self.epsilon)
            # print("Episode:", episode)
            while not self.envirement.is_terminal_state(s):
                s_ = self.envirement.get_next_location(s, a)
                reward = self.envirement.get_R(s_)

                a_ = self.envirement.get_next_action(s_, self.epsilon)

                Q_old = self.envirement.get_Q(s, a)
                # print(state1, action1, state2, action2)


                # self.update(state1, state2, Q_old, reward, action1, action2 = action2)
                is_obstacle = 1-int(self.envirement.is_terminal_state(s_))
                Q_new =  Q_old + self.lr * (
                                            reward + self.gamma * self.envirement.get_Q(s_, a_) - Q_old
                                            )
                self.envirement.set_Q(s, a, Q_new)

                self.all_costs[episode] += Q_old
                self.all_rewards[episode] += reward 
                self.episode_lengths[episode] += 1                
                # print(reward)
                s = s_
                a = a_
            self.all_times[episode] = time.time() - time_start               
            self.epsillon_scheduler()
        mean_reward = np.array(self.all_rewards).mean()
        last_reward = self.all_rewards[-1]
        mean_time = np.array(self.all_times).mean()

        self.history = {"alg":self.agent_name, "episode_lengths": self.episode_lengths, "all_costs": self.all_costs, "all_rewards":self.all_rewards, "all_times":self.all_times, "mean_time":mean_time, "mean_reward":mean_reward, "last_reward":last_reward}
        return self.history 


class EXP_SARSA_agent(uts):
    def __init__(self, MAP_NAME, epsilon = 0.9, gamma = 0.9, lr = 0.9, episods_num = 3, epsilon_decay_scheduler = {'enable': True, 'start':1.0, 'decay':0.9999, 'min':0.05},GOAL = (5,9)):
        #define training parameters
        self.epsilon = epsilon #the percentage of time when we should take the best action (instead of a random action)
        self.gamma = gamma #discount factor for future rewards
        self.lr = lr #the rate at which the AI agent should learn
        self.episods_num = episods_num #the rate at which the AI agent should learn
        self.agent_name = "EXP_SARSA"    
        self.envirement = envirement(MAP_NAME, goal = GOAL)

        self.epsilon_decay_scheduler = epsilon_decay_scheduler
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = self.epsilon_decay_scheduler['start'] 
    def epsillon_scheduler(self):
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = max(self.epsilon*self.epsilon_decay_scheduler["decay"], self.epsilon_decay_scheduler["min"])
            # print("eps", self.epsilon)

    def get_p(self, state1, state2, Q_old, reward, action1, action2):
        num_actions = len(self.envirement.actions)
        r2, c2 = state2
        expected_q = 0
        q_max = np.max(self.envirement.Q[r2, c2, :])
        greedy_actions = 0
        for i in range(num_actions):
            if self.envirement.get_Q(state2, i) == q_max:
                greedy_actions += 1
     
        non_greedy_action_probability = self.epsilon / num_actions
        greedy_action_probability = ((1 - self.epsilon) / greedy_actions) + non_greedy_action_probability
 
        for i in range(num_actions):
            if self.envirement.Q[state2][i] == q_max:
                expected_q += self.envirement.get_Q(state2, i) * greedy_action_probability
            else:
                expected_q += self.envirement.get_Q(state2, i) * non_greedy_action_probability

        return expected_q
    def update(self, state1, state2, Q_old, reward, action1, action2):
        r1, c1 = state1
        r2, c2 = state2  
        expected_q = self.get_p(state1, state2, Q_old, reward, action1, action2)
        Q_new =  Q_old + self.lr * (
                                    reward + self.gamma * expected_q - Q_old
                                    )
        self.envirement.set_Q(state1, action1, Q_new)

    def train(self):
        self.episode_lengths = [0]*self.episods_num
        self.all_costs = [0]*self.episods_num
        self.all_rewards = [0]*self.episods_num
        self.all_times = [0]*self.episods_num


        for episode in tqdm(range(self.episods_num), desc = "Training: EXP_SARSA", total = self.episods_num):
            time_start = time.time()

            #get the starting location for this episode
            state1 = self.envirement.get_starting_location()

            while not self.envirement.is_terminal_state(state1):
                action1 = self.envirement.get_next_action(state1, self.epsilon)
                state2 = self.envirement.get_next_location(state1, action1)
                # action2 = self.envirement.get_next_action(state2, self.epsilon)
                reward = self.envirement.get_R(state2)
                Q_old = self.envirement.get_Q(state1, action1)

                self.update(state1, state2, Q_old, reward, action1, action2=None)


                self.all_costs[episode] += Q_old
                self.all_rewards[episode] += reward
                self.episode_lengths[episode] += 1                

                state1 = state2 
            self.all_times[episode] = time.time() - time_start               
            self.epsillon_scheduler()
        mean_reward = np.array(self.all_rewards).mean()
        last_reward = self.all_rewards[-1]
        mean_time = np.array(self.all_times).mean()

        self.history = {"alg":self.agent_name, "episode_lengths": self.episode_lengths, "all_costs": self.all_costs, "all_rewards":self.all_rewards, "all_times":self.all_times, "mean_time":mean_time, "mean_reward":mean_reward, "last_reward":last_reward}
        return self.history 


    # def train1(self):
    #     self.episode_lengths = [0]*self.episods_num
    #     self.all_costs = [0]*self.episods_num
    #     self.all_rewards = [0]*self.episods_num

    #     for episode in tqdm(range(self.episods_num), desc = "Training: EXP_SARSA", total = self.episods_num):
    #         #get the starting location for this episode
    #         state1 = self.envirement.get_starting_location()
    #         action1 = self.envirement.get_next_action(state1, self.epsilon)

    #         while not self.envirement.is_terminal_state(state1):
    #             state2 = self.envirement.get_next_location(state1, action1)
    #             action2 = self.envirement.get_next_action(state2, self.epsilon)
    #             reward = self.envirement.get_R(state2)
    #             Q_old = self.envirement.get_Q(state1, action1)

    #             self.update(state1, state2, Q_old, reward, action1, action2)


    #             self.all_costs[episode] += Q_old
    #             self.all_rewards[episode] += reward
    #             self.episode_lengths[episode] += 1                

    #             state1 = state2 
    #             action1 = action2
    #         self.epsillon_scheduler()
    #     mean_reward = np.array(self.all_rewards).mean()
    #     last_reward = self.all_rewards[-1]
    #     mean_time = np.array(self.all_times).mean()

    #     self.history = {"alg":self.agent_name, "episode_lengths": self.episode_lengths, "all_costs": self.all_costs, "all_rewards":self.all_rewards, "all_times":self.all_times, "mean_time":mean_time, "mean_reward":mean_reward, "last_reward":last_reward}
    #     return self.history 


class MC_agent(uts):
    def __init__(self, MAP_NAME, epsilon = 0.9, gamma = 0.9, lr = 0.9, episods_num = 3, epsilon_decay_scheduler = {'enable': True, 'start':1.0, 'decay':0.9999, 'min':0.05},GOAL = (5,9)):
        #define training parameters
        self.epsilon = epsilon #the percentage of time when we should take the best action (instead of a random action)
        self.gamma = gamma #discount factor for future rewards
        self.lr = lr #the rate at which the AI agent should learn
        self.episods_num = episods_num #the rate at which the AI agent should learn
        self.agent_name = "MC"    
        self.envirement = envirement(MAP_NAME, goal = GOAL)

        self.epsilon_decay_scheduler = epsilon_decay_scheduler
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = self.epsilon_decay_scheduler['start'] 

    def epsillon_scheduler(self):
        if self.epsilon_decay_scheduler['enable']:
            self.epsilon = max(self.epsilon*self.epsilon_decay_scheduler["decay"], self.epsilon_decay_scheduler["min"])
            # print("eps", self.epsilon)

    def get_probs(self, Q_s, epsilon, nA):
        """ obtains the action probabilities corresponding to epsilon-greedy policy """
        policy_s = np.ones(nA) * epsilon / nA
        best_a = np.argmax(Q_s)
        policy_s[best_a] = 1 - epsilon + (epsilon / nA)
        return policy_s

    def update_Q(self, episode_list):
        """ updates the action-value function estimate using the most recent episode """
        states, actions, rewards = zip(*episode_list)       
        G = 0
        for i, state in enumerate(states):
            G = self.gamma * G + rewards[i]
            old_Q = self.envirement.get_Q(state, actions[i])
            Q_new = old_Q + self.lr*(G - old_Q)
            self.envirement.set_Q(state, actions[i], Q_new)

    def train(self):

        self.episode_lengths = [0]*self.episods_num
        self.all_costs = [0]*self.episods_num
        self.all_rewards = [0]*self.episods_num

        self.all_times = [0]*self.episods_num





        # loop over episodes
        for episode in tqdm(range(self.episods_num), desc = "Training: MC", total = self.episods_num):
            time_start = time.time()
            episode_list = []
            state1 = self.envirement.get_starting_location()
            while not self.envirement.is_terminal_state(state1):
                action1 = self.envirement.get_next_action(state1, self.epsilon)
                state2 = self.envirement.get_next_location(state1, action1)
                reward = self.envirement.get_R(state2)
                self.episode_lengths[episode] += 1
                self.all_rewards[episode] += reward
                self.all_costs[episode] += self.envirement.get_Q(state1, action1)
                
                episode_list.append((state1, action1, reward))
                state1 = state2    
            self.update_Q(episode_list)
            self.epsillon_scheduler()
            self.all_times[episode] = time.time() - time_start               

        mean_reward = np.array(self.all_rewards).mean()
        last_reward = self.all_rewards[-1]
        mean_time = np.array(self.all_times).mean()

        # policy = dict((k,np.argmax(v)) for k, v in Q.items())
        self.history = {"alg":self.agent_name, "episode_lengths": self.episode_lengths, "all_costs": self.all_costs, "all_rewards":self.all_rewards, "all_times":self.all_times, "mean_time":mean_time, "mean_reward":mean_reward, "last_reward":last_reward}
        return self.history 





def readParametersFromCmd(read):
    global STATS, MAP_NAME, ALGORITHM, TRAIN, EPISODS_NUM, EPSILON, DISCOUNT_FACTOR, LEARNING_RATE, START, GOAL, EPSILON_DECAY_SCHEDULER, SIZE, MAPS_NUM
    if read:
        parser = Qparsing_file.create_parser_disease_model()
        args = parser.parse_args()
        STATS = []
        MAP_NAME = args.MAP_NAME
        SIZE = args.SIZE
        MAPS_NUM = args.MAPS_NUM


        START = args.START
        GOAL = args.GOAL
        GOAL = [int(GOAL[0]), int(GOAL[1])]
        # GOAL = GOAL.strip('[]').split(','); GOAL = int(GOAL[0]), int(GOAL[1])
     
        if START != '':
            for e in START.split('+'):
                s = list(e.strip("()").split(","))
                STATS.append([int(s[0]), int(s[1])])
        ALGORITHM = args.ALGORITHM
        TRAIN = args.TRAIN
        EPISODS_NUM = args.EPISODS_NUM
        EPSILON = args.EPSILON
        DISCOUNT_FACTOR = args.DISCOUNT_FACTOR
        LEARNING_RATE = args.LEARNING_RATE
        EPSILON_DECAY_SCHEDULER = {'enable': args.EPSILON_DECAY_ENABLE, 'start':args.EPSILON_DECAY_START, 'decay':args.EPSILON_DECAY_VALUE, 'min':args.EPSILON_DECAY_STOP}

    else:
        pass

# python train.py --ALGORITHM Q  --TRAIN 1  --EPSILON 0.9 --DISCOUNT_FACTOR 0.9 --LEARNING_RATE 0.3 --GOAL 8 9 --MAP_NAME maps/map_paper1.txt --EPISODS_NUM 1000 --EPSILON_DECAY_ENABLE 1 --EPSILON_DECAY_START 1.0 --EPSILON_DECAY_STOP 0.05 --EPSILON_DECAY_VALUE 0.85
# # #------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------

if __name__ == "__main__":
    readParametersFromCmd(True)
    
    if TRAIN:
        current_model = datetime.datetime.now().strftime("%d_%m_%Y__%H_%M_%S")
        current_model = f"Article/{current_model}/"
        pathlib.Path(f'{current_model}/').mkdir(parents=True, exist_ok=True)#metrics
        pathlib.Path(f'{current_model}/separated').mkdir(parents=True, exist_ok=True)#metrics
        
        all_history = {}
        # tmp_envirement = envirement(MAP_NAME, goal = GOAL)

        # EPSILON_DECAY_SCHEDULER = {'enable': True, 'start':1.0, 'decay':0.9999, 'min':0.05}
        Qlearning_ob = Qlearning_agent(MAP_NAME = MAP_NAME, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER)
        SARSA_ob = SARSA_agent(MAP_NAME = MAP_NAME, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER)
        EXP_SARSA_ob = EXP_SARSA_agent(MAP_NAME = MAP_NAME, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER)
        MC_ob = MC_agent(MAP_NAME = MAP_NAME, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER)
        OBJ = [SARSA_ob, Qlearning_ob, EXP_SARSA_ob]
        # OBJ = [Qlearning_ob]
        # OBJ = [SARSA_ob]

        # OBJ = [EXP_SARSA_ob]



        # for agent in [SARSA_ob, Qlearning_ob]:# EXP_SARSA_ob, SARSA_ob, MC_ob]:#MC_ob, Qlearning_agent_mine_ob
        for agent in OBJ:#, MC_ob]:#MC_ob, Qlearning_agent_mine_ob
            ALGORITHM = agent.agent_name
            all_history[ALGORITHM] = agent.train()

            agent.plot_results(saveTo = f'{current_model}/separated/', suffix = ALGORITHM)
            np.save(f"{current_model}/separated/{ALGORITHM}_history_{GOAL}", all_history[ALGORITHM])

            agent.envirement.plot_env(show = False, filename = f"{current_model}/separated/MAP_NAME_{agent.envirement.map.mean()}.png")
            agent.envirement.plot_Q1_with_without_s_g_path(start = None, goal = GOAL, path = None, show = True, filename = f"{current_model}/separated/{ALGORITHM}_table_no_quantization.png", quanti = False, show_policy = True)
            agent.envirement.plot_Q1_with_without_s_g_path(start = None, goal = GOAL, path = None, show = True, filename = f"{current_model}/separated/{ALGORITHM}_table_quantization.png", quanti = True, show_policy=  False)
            np.save(f"{current_model}/separated/{ALGORITHM}_Qvalue_{GOAL}", agent.envirement.Q)


        # plot_history(all_history)
        size = (12,6)
        num = -1
        window = EPISODS_NUM // 5
        min_periods = EPISODS_NUM // 5
        
        plt.style.use(plt.style.available[4])


        f1, ax1  = plt.subplots(1, 1, figsize=size, tight_layout=True)    
        f2, ax2  = plt.subplots(1, 1, figsize=size, tight_layout=True)
        f3, ax3  = plt.subplots(1, 1, figsize=size, tight_layout=True)
        f4, ax4  = plt.subplots(1, 1, figsize=size, tight_layout=True)



        for alg in all_history:
            plt.yscale("log")
            ax1.plot(pd.Series(all_history[alg]["all_rewards"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
            plt.yscale("log")
            ax2.plot(pd.Series(all_history[alg]["episode_lengths"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
            plt.yscale("log")
            ax3.plot(pd.Series(all_history[alg]["all_costs"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
            ax4.plot(pd.Series(all_history[alg]["all_costs"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)

            # print(f'{alg} : {all_history[alg]["mean_reward"]}')



        ax1.set_xlabel('Episode')
        ax1.set_ylabel('rewards')
        ax1.set_title('Episode via Rewards')
        ax1.legend()
        plt.yscale("log")


        plt.yscale("log")
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('steps')
        ax2.set_title('Episode via steps')
        ax2.legend()
        plt.yscale("log")


        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Cost')
        ax3.set_title('Episode via cost')
        ax3.legend()
        plt.yscale("log")

        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Time')
        ax4.set_title('Episode via time')
        ax4.legend()
        plt.yscale("log")

        # plt.xlabel('Epoch', fontsize=15)
        # plt.ylabel(f'{metric}', fontsize=15)
        # labels = ax1.get_xticklabels() + ax1.get_yticklabels()
        # [label.set_fontsize(13) for label in labels]
        # [label.set_fontweight('bold') for label in labels]



        f1.savefig(f"{current_model}Episode via rewards_all.png")
        f2.savefig(f"{current_model}Episode via steps_all.png")
        f3.savefig(f"{current_model}Episode via cost_all.png")
        f4.savefig(f"{current_model}Episode via time_all.png")

        for agent in OBJ:#, EXP_SARSA_ob, SARSA_ob, MC_ob]:#MC_ob, Qlearning_agent_mine_ob
            ALGORITHM = agent.agent_name
            # print("-"*50)
            for i, state_start in enumerate(STATS):
                path = agent.envirement.get_shortest_path(state_start)
                # path = path[1:-1]            
                agent.envirement.plot_Q1_with_without_s_g_path(start = state_start, goal = GOAL, path = path, show = True, filename = f"{current_model}{ALGORITHM}_example_{i}_Q.png", quanti = False, show_policy = False)
                agent.envirement.plot_Q1_with_without_s_g_path(start = state_start, goal = GOAL, path = path, show = True, filename = f"{current_model}{ALGORITHM}_example_{i}_policy.png", quanti = False, show_policy = True)
                
    else:
        MAPS_ALL, OUTS_ALL, s_map, g_map, STATS_ALL, GOALS_ALL, DENSITY_ALL = read_map_datasets(map_dataset = f'data/data_2/maze_{SIZE}x{SIZE}_rnd/', maps_num = MAPS_NUM)
        
        
        # EPSILON_DECAY_SCHEDULER = {'enable': True, 'start':1.0, 'decay':0.9999, 'min':0.05}
        
        # OBJ = [Qlearning_ob]
        # OBJ = [SARSA_ob]

        # OBJ = [EXP_SARSA_ob]

        RESULTS = []
        RESULTS_DICT = {
            "Density":{},
            "mean_reward_Qlearning":{},
            "last_reward_Qlearning":{},
            "mean_time_Qlearning":{},
            "last_time_Qlearning":{},

            "mean_reward_SARSA":{},
            "last_reward_SARSA":{},
            "mean_time_SARSA":{},
            "last_time_SARSA":{},
            
            "mean_reward_EXP_SARSA":{},
            "last_reward_EXP_SARSA":{},
            "mean_time_EXP_SARSA":{},
            "last_time_EXP_SARSA":{},

        }

        current_model1 = datetime.datetime.now().strftime("%d_%m_%Y__%H_%M_%S")

        for i, (MAP_ARRAY, GOAL, DENS) in  tqdm(enumerate(zip(MAPS_ALL, GOALS_ALL, DENSITY_ALL))):
            current_model = f"Article/{current_model1}/{i}/"
            pathlib.Path(f'{current_model}/').mkdir(parents=True, exist_ok=True)#metrics
            pathlib.Path(f'{current_model}/separated').mkdir(parents=True, exist_ok=True)#metrics
            pathlib.Path(f'{current_model}/maps').mkdir(parents=True, exist_ok=True)#metrics

            all_history = {}
            Qlearning_ob = Qlearning_agent(MAP_NAME = MAP_ARRAY, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER, GOAL = GOAL)
            SARSA_ob = SARSA_agent(MAP_NAME = MAP_ARRAY, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER, GOAL = GOAL)
            EXP_SARSA_ob = EXP_SARSA_agent(MAP_NAME = MAP_ARRAY, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER, GOAL = GOAL)
            MC_ob = MC_agent(MAP_NAME = MAP_ARRAY, epsilon = EPSILON, gamma = DISCOUNT_FACTOR, lr = LEARNING_RATE, episods_num = EPISODS_NUM, epsilon_decay_scheduler = EPSILON_DECAY_SCHEDULER, GOAL = GOAL)
            OBJ = [Qlearning_ob, SARSA_ob, EXP_SARSA_ob]
            # OBJ = [MC_ob]
            RESULTS_DICT[i] = {}
            for agent in OBJ:
                ALGORITHM = agent.agent_name
                all_history[ALGORITHM] = agent.train()


                agent.plot_results(saveTo = f'{current_model}/separated/', suffix = ALGORITHM)
                np.save(f"{current_model}/separated/{ALGORITHM}_history_{GOAL}", all_history[ALGORITHM])
                agent.envirement.plot_env(show = False, filename = f"{current_model}/maps/MAP_NAME{i}.png")
                agent.envirement.plot_Q1_with_without_s_g_path(start = None, goal = GOAL, path = None, show = True, filename = f"{current_model}/separated/{ALGORITHM}_table_no_quantization.png", quanti = False, show_policy = True)
                agent.envirement.plot_Q1_with_without_s_g_path(start = None, goal = GOAL, path = None, show = True, filename = f"{current_model}/separated/{ALGORITHM}_table_quantization.png", quanti = True, show_policy=  False)
                np.save(f"{current_model}/separated/{ALGORITHM}_Qvalue_{GOAL}", agent.envirement.Q)


                # plot_history(all_history)
                size = (12,6)
                num = -1
                window = EPISODS_NUM // 5
                min_periods = EPISODS_NUM // 5
                plt.style.use(plt.style.available[4])
                f1, ax1  = plt.subplots(1, 1, figsize=size, tight_layout=True)    
                f2, ax2  = plt.subplots(1, 1, figsize=size, tight_layout=True)
                f3, ax3  = plt.subplots(1, 1, figsize=size, tight_layout=True)
                f4, ax4  = plt.subplots(1, 1, figsize=size, tight_layout=True)

                for alg in all_history:
                    # plt.yscale("log")
                    ax1.semilogy(pd.Series(all_history[alg]["all_rewards"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
                    # plt.yscale("log")
                    ax2.semilogy(pd.Series(all_history[alg]["episode_lengths"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
                    # plt.yscale("log")
                    ax3.semilogy(pd.Series(all_history[alg]["all_costs"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
                    ax4.semilogy(pd.Series(all_history[alg]["all_costs"][0:num]).rolling(window = window, min_periods = min_periods).mean(), label = alg)
        
                    # print(f'{alg} : {all_history[alg]["mean_reward"]}')
                    
                    RESULTS_DICT["Density"][i] = DENS
                    RESULTS_DICT[f"mean_reward_{alg}"][i] = all_history[alg]["mean_reward"]
                    RESULTS_DICT[f"last_reward_{alg}"][i] = all_history[alg]["last_reward"]
                    RESULTS_DICT[f"mean_time_{alg}"][i] = all_history[alg]["mean_time"]
                    RESULTS_DICT[f"last_time_{alg}"][i] = all_history[alg]["all_times"][-1]


                ax1.set_xlabel('Episode')
                ax1.set_ylabel('rewards')
                ax1.set_title('Episode via Rewards')
                ax1.legend()
                plt.yscale("log")
        


                ax2.set_xlabel('Episode')
                ax2.set_ylabel('steps')
                ax2.set_title('Episode via steps')
                ax2.legend()
                
                ax3.set_xlabel('Episode')
                ax3.set_ylabel('Cost')
                ax3.set_title('Episode via cost')
                ax3.legend()


                ax4.set_xlabel('Episode')
                ax4.set_ylabel('Time')
                ax4.set_title('Episode via time')
                ax4.legend()
                plt.yscale("log")

                f1.savefig(f"{current_model}Episode via rewards_all.png")
                f2.savefig(f"{current_model}Episode via steps_all.png")
                f3.savefig(f"{current_model}Episode via cost_all.png")
                f4.savefig(f"{current_model}Episode via time_all.png")
            
            for agent in OBJ:#, EXP_SARSA_ob, SARSA_ob, MC_ob]:#MC_ob, Qlearning_agent_mine_ob
                ALGORITHM = agent.agent_name
                # print("-"*50)
                for j, state_start in enumerate([STATS_ALL[i]]):
                    path = agent.envirement.get_shortest_path(state_start)
                    # path = path[1:-1]            
                    agent.envirement.plot_Q1_with_without_s_g_path(start = state_start, goal = GOAL, path = path, show = True, filename = f"{current_model}{ALGORITHM}_example_{j}_Q.png", quanti = False, show_policy = False)
                    agent.envirement.plot_Q1_with_without_s_g_path(start = state_start, goal = GOAL, path = path, show = True, filename = f"{current_model}{ALGORITHM}_example_{j}_policy.png", quanti = False, show_policy = True)
    ttt = pd.DataFrame.from_dict(RESULTS_DICT)
    ttt.to_csv(f"Article/{current_model1}/hereqqqqqq.csv")

    out_avg_per_density = ttt.groupby('Density').mean()
    out_avg_per_density.to_csv(f"Article/{current_model1}/out_avg_per_density.csv")


    f1, ax1  = plt.subplots(1, 1, figsize=size, tight_layout=True)    
    f2, ax2  = plt.subplots(1, 1, figsize=size, tight_layout=True)
    f3, ax3  = plt.subplots(1, 1, figsize=size, tight_layout=True)
    f4, ax4  = plt.subplots(1, 1, figsize=size, tight_layout=True)



    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Mean rewards')
    ax1.set_title('Mean Rewards')
    ax1.legend()

    ax_all =[ax1, ax2, ax3, ax4]
    f_all =[f1, f2, f3, f4]

    out_avg_per_density = pd.read_csv(f"Article/{current_model1}/out_avg_per_density.csv")
    for kk, metric in enumerate(["mean_reward", "last_reward", "mean_time", "last_time"]):
        for alg in ["Qlearning", "SARSA","EXP_SARSA"]:
            out_avg_per_density.plot(x = "Density", y=f'{metric}_{alg}', label = alg, ax = ax_all[kk], title = metric)
            ax_all[kk].legend()

        f_all[kk].savefig(f"Article/{current_model1}/{metric}_all_maps_{SIZE}.png")
    



