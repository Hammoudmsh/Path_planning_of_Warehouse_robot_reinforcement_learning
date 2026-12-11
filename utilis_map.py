import matplotlib.pyplot as plt
import numpy as np

from pathfinding.core.grid import Grid

def grid_As_str(map_grid, path, sx, sy, gx, gy):
    grid = Grid(matrix=map_grid)
    start = grid.node(10, 30)
    end = grid.node(10, 40)
    map_with_path = grid.grid_str(path=path, start=start, end=end)
    return map_with_path


def plot_algorithm(map: str, map_arr : np.array, map_size: int, fileName: str, show: bool = False):
    """
    Visualize results of A* algorithm.
    :param map: outputted map with path
    :type map: str
    :param map_size: size of the output map
    :type map_size: int
    :param fileName: desired name of saved image
    :type filename: str
    :param show: whether to show the plot
    :type show: bool
    """
    # print(set(map))

    # map = map.split('\n')

    print(map)
    if map != '':
        matrix = []
        mapper = {'|': 0, '+': 0, '-': 0, '#': 0, ' ': 1, 's': 2, 'x': 3, 'e': 4}
        mapper = {'|': 0, '+': 0, '-': 0, '#': 0, ' ': 0, 's': 0, 'x': 255, 'e': 0}

        mapper = {'|': 0, '+': 0, '-': 0, '#': 0, ' ': 0, 's': 0, 'x': 255, 'e': 0, '.' : 200, '@' : 100, 's':150, 'g':50}

        #     mapper = {'|': 1, '+': 0, '-': 0, '#': 0, ' ': 0, 's': 0, 'x': 0, 'e': 4}

        for row in map:
            matrix.append([mapper[x] for x in list(row)])
        print(matrix)
        matrix = np.array(matrix).reshape(map_size, map_size)
    else:
        matrix = map_arr.copy()

    plt.ioff()
    plt.style.use("ggplot")
    fig, axs = plt.subplots(1, 1, figsize=(6, 6), tight_layout=True)  

    axs.matshow(matrix, cmap='gist_earth')
    plt.axis('off')
    if fileName:
        plt.savefig(fileName)
    # cv2.imwrite("nn"+fileName + '.png', matrix)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return matrix


def readMap(fileName: str) -> np.array:
    """
    Read map file, process it and return map object.
    While preprocessing maps passable terrain to 
    True and other to False.
    :param fileName: name of file .map
    :type fileName: str
    :return: shaped preprocessed array with map
    :rtype: np.array
    """
    map_path = fileName#os.path.join('maps/', fileName)
    matrix = []

    with open(map_path, 'r') as map_file:
        data = map_file.read()
        data = data.split('\n')
        map_height = int(data[1].split()[1])
        map_width = int(data[2].split()[1]) 
        data = "".join(data[4:])
        data_str = data
        map = [1 if x == '.' else 0 for x in data]

        mapper = {'|': 0, '+': 0, '-': 0, '#': 0, ' ': 0, 's': 0, 'x': 255, 'e': 0, '.' : 100, '@' : 200}
        for row in data:
            matrix.append([mapper[x] for x in list(row)])
        matrix = np.array(matrix).reshape(map_width, map_height)


        map = np.array(map).reshape(map_width, map_height)
    return map,  matrix, data_str
