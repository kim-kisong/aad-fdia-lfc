import numpy as np

def get_mean(x):
    means = np.zeros([x.shape[1], x.shape[2]])
    means[0, :] = np.mean(x[:, 0, :], axis=0)
    for i in range(x.shape[1]-1):
        means[i+1, :] = np.mean(x[:, i+1, :], axis=0)
    return means

def get_std(x):
    stds = np.ones([x.shape[1], x.shape[2]])
    stds[0, :] = np.std(x[:, 0, :], axis=0)
    for i in range(x.shape[1]-1):
        stds[i+1, :] = np.std(x[:, i+1, :], axis=0)
    for j in range(stds.shape[0]):
        for k in range(stds.shape[1]):
            if stds[j, k] == 0:
                stds[j, k] = 1
    return stds

def pathlist(basepath, indexes):
    return [basepath.format(index) for index in indexes]
