import numpy
from sklearn.preprocessing import OneHotEncoder
from tools import get_mean, get_std

class Processor:
    def __init__(self,
                 features: numpy.ndarray,
                 labels: numpy.ndarray) -> None:
        self.features = features
        self.labels = labels
        pass

    def __call__(self,
                 n_class: int,
                 step: int):
        self.one_hot_encode(n_class=n_class)
        self.sequentialize(step=step)
        trn_in, val_in, trn_out, val_out = self.ttsplit()
        trn_in, val_in = self.standardize(trn_in, val_in)
        return trn_in, val_in, trn_out, val_out

    def one_hot_encode(self,
                       n_class: int):
        labels = self.labels.copy()
        if n_class==2:
            label = labels[:, 0].reshape(-1, 1)>=4
        elif n_class==5:
            labels[numpy.where(labels[:,0]==5)[0], 0] = 4
            labels[numpy.where(labels[:,0]==6)[0], 0] = 5
            label = labels[:, 0].reshape(-1, 1)
        elif n_class==15:
            labels[numpy.where(labels[:,0]==5)[0], 0] = 4
            labels[numpy.where(labels[:,0]==6)[0], 0] = 5
            labels[numpy.where(labels[:,0]>=4)[0], 2] = labels[numpy.where(labels[:,0]>=4)[0], 1]
            label = ((labels[:,0]-1)*3+labels[:,2]).reshape(-1, 1)
        elif n_class==18:
            labels[numpy.where(labels[:,0]>=4)[0], 2] = labels[numpy.where(labels[:,0]>=4)[0], 1]
            label = ((labels[:,0]-1)*3+labels[:,2]).reshape(-1, 1)
        enc = OneHotEncoder(sparse_output=False)
        self.one_hot_vectors = enc.fit_transform(label)
        pass
    
    def sequentialize(self,
                      step: int):
        self.check_ohv()
        x = []
        t = []
        for i in range(len(self.features)-step+1):
            x.append(self.features[i:i+step])
            t.append(self.one_hot_vectors[i+step-1])
        self.input = numpy.array(x).reshape(-1, step, self.features.shape[1])
        self.output = numpy.array(t).reshape(-1, self.one_hot_vectors.shape[1])
        pass

    def rsplit(self,
               size: float):
        return *numpy.split(self.input, [round(len(self.input)*size)], axis=0), *numpy.split(self.output, [round(len(self.output)*size)], axis=0)

    def ttsplit(self,
                test_size: float = 0.2,
                shuffle: bool = True,
                seed: int = 42,
                method = 'classic'):
        if method=='classic':
            from sklearn.model_selection import train_test_split
            return train_test_split(self.input, self.output, test_size=test_size, shuffle=shuffle, random_state=seed)
        elif method=='self-made':
            if shuffle:
                self.shuffle(seed=seed)
            return self.rsplit(size=(1-test_size))
        pass
    
    def standardize(self,
                    train,
                    val):
        self.means = get_mean(train)
        self.stds = get_std(train)
        return (train-self.means)/self.stds, (val-self.means)/self.stds
    
    def shuffle(self,
                seed: int = 42):
        rng = numpy.random.default_rng(seed=seed)
        rng.shuffle(self.input)
        rng = numpy.random.default_rng(seed=seed)
        rng.shuffle(self.output)
        pass
    
    def Ksplit(self,
               K: int,
               shuffle: bool = False,
               seed: int = 42):
        if shuffle:
            self.shuffle(seed=seed)
        return numpy.array_split(self.input, K), numpy.array_split(self.output, K)
    
    def check_ohv(self):
        if not hasattr(self, 'one_hot_vectors'):
            raise AttributeError("Processor dose NOT have attribute 'one_hot_vector'. Call 'one_hot_encode(n_class: int)' before.")
        pass
