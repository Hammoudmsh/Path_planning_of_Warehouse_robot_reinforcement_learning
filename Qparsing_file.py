import argparse
import json
def create_parser_disease_model():
    parser = argparse.ArgumentParser()
    parser.add_argument('--MAP_NAME', type=str, default = 'maps/map010x10.txt')
    parser.add_argument('--SIZE', type=int, default = 10)
    parser.add_argument('--MAPS_NUM', type=int, default = 3)



    parser.add_argument('--ALGORITHM', type=str, default = 'SARSA')
    # parser.add_argument('--TRAIN', type=int, default = 1)
    parser.add_argument('--TRAIN', type=int, default = 0)

    parser.add_argument('--EPISODS_NUM', type=int, default = 100)
    parser.add_argument('--EPSILON', type=float, default = 0.9)
    parser.add_argument('--DISCOUNT_FACTOR', type=float, default = 0.9)
    parser.add_argument('--LEARNING_RATE', type=float, default = 0.9)    
    # parser.add_argument('--GOAL', type=str, default ='[8,9]')    
    parser.add_argument('--START', type=str, default ='(0,0)+(0,4)')    
    parser.add_argument('-l','--GOAL', nargs='+', default =[8,9])

    parser.add_argument('--EPSILON_DECAY_ENABLE', type=int, default = 0)
    parser.add_argument('--EPSILON_DECAY_START', type=float, default = 1.0)
    parser.add_argument('--EPSILON_DECAY_STOP', type=float, default = 0.1)
    parser.add_argument('--EPSILON_DECAY_VALUE', type=float, default = 0.9999)




    # parser.add_argument('-l','--START', nargs='+', default =[(8,9)])

    # parser.add_argument('--epochs', type=int, default = 2)
    # parser.add_argument('--lr', type=float, default = 1e-3)
    # parser.add_argument('--es', type=int, default = 1)
    # parser.add_argument('--batch_size', type=int, default = 16)
    # parser.add_argument('--file2read', type=int, default = -1)
    # parser.add_argument('--output', type=str, default = 'output_file')
    # parser.add_argument('--experiment_tag', type=str, default = 'alg')
    
     
    
    return parser

    