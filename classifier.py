class RNNBasedClassifier:
    def __init__(self,
                 n_class: int,
                 ModelName: str,
                 ModelParams: dict):
        self.n_class = n_class
        self.ModelName = ModelName.upper()
        self.ModelParams = ModelParams
        self.model = self.build()
    
    def build(self):
        if self.ModelName == 'SIMPLERNN':
            model = SimpleRNNBasedModel(self.n_class,
                                        self.ModelParams)
        elif self.ModelName == 'LSTM':
            model = LSTMBasedModel(self.n_class,
                                   self.ModelParams)
        elif self.ModelName == 'GRU':
            model = GRUBasedModel(self.n_class,
                                  self.ModelParams)
        elif self.ModelName == 'ESN':
            model = ESNBasedModel(self.n_class,
                                  self.ModelParams)
        else:
            raise ValueError("Selected model '{}' is NOT DEFINED.".format(self.ModelName))
        
        return model
    
    def call(self,
             inputs):
        return self.model(inputs)

import tensorflow as tf
from keras.initializers import RandomUniform
from keras.models import Sequential
from keras.layers import SimpleRNN, LSTM, GRU, Dense
from keras.callbacks import ModelCheckpoint
from esn_layer import ESN

class RNNBasedModel:
    def __init__(self,
                 n_class: int,
                 Params: dict):
        self.n_class = n_class
        self.Params = Params
        self.model = Sequential()
    
    def compile(self):
        self.model.compile(optimizer=self.Params['optimizer'],
                           loss=self.Params['loss'],
                           metrics=self.Params['metrics'])
    
    def build(self, size):
        self.model.build(input_shape=(None, self.Params['step'], size))
    
    def evaluate(self, x, t, **kwargs):
        if 'batch_size' in kwargs:
            return self.model.evaluate(x, t, batch_size=kwargs['batch_size'], verbose=0)
        else:
            return self.model.evaluate(x, t, batch_size=self.Params['batch_size'], verbose=0)
    
    def predict(self, inputs):
        return self.model.predict(inputs)
    
    def call(self, inputs):
        return self.model(inputs)

class SimpleRNNBasedModel(RNNBasedModel):
    def __init__(self,
                 n_class: int,
                 Params: dict):
        super(SimpleRNNBasedModel, self).__init__(n_class, Params)
        self.create()

    def create(self):
        tf.keras.utils.set_random_seed(1)
        tf.config.experimental.enable_op_determinism()
        for itr in range(self.Params['layers'] - 1):
            self.model.add(SimpleRNN(units=self.Params['units'][itr],
                                     activation='tanh',
                                     return_sequences=True))
        self.model.add(SimpleRNN(units=self.Params['units'][self.Params['layers']-1],
                                 activation='tanh'))
        self.model.add(Dense(units=self.n_class,
                             activation='softmax'))
    
    def train(self, x, x_val, t, t_val,
              verbose: int = 0,
              get_history: bool = False):
        mcp = ModelCheckpoint('./checkpoint/simplernn.h5', monitor='val_accuracy', save_best_only=True)
        hist = self.model.fit(x, t, epochs=self.Params['epochs'], batch_size=self.Params['batch_size'],
                              verbose=verbose, validation_data=(x_val, t_val), callbacks=[mcp])
        self.model.load_weights('./checkpoint/simplernn.h5')
        if get_history:
            return hist
        pass

class LSTMBasedModel(RNNBasedModel):
    def __init__(self,
                 n_class: int,
                 Params: dict):
        super(LSTMBasedModel, self).__init__(n_class, Params)
        self.create()

    def create(self):
        tf.keras.utils.set_random_seed(1)
        tf.config.experimental.enable_op_determinism()
        for itr in range(self.Params['layers'] - 1):
            self.model.add(LSTM(units=self.Params['units'][itr],
                                activation='tanh',
                                recurrent_activation='sigmoid',
                                return_sequences=True))
        self.model.add(LSTM(units=self.Params['units'][self.Params['layers']-1],
                            activation='tanh',
                            recurrent_activation='sigmoid'))
        self.model.add(Dense(units=self.n_class,
                             activation='softmax'))
    
    def train(self, x, x_val, t, t_val,
              verbose: int = 0,
              get_history: bool = False):
        mcp = ModelCheckpoint('./checkpoint/lstm.h5', monitor='val_accuracy', save_best_only=True)
        hist = self.model.fit(x, t, epochs=self.Params['epochs'], batch_size=self.Params['batch_size'],
                              verbose=verbose, validation_data=(x_val, t_val), callbacks=[mcp])
        self.model.load_weights('./checkpoint/lstm.h5')
        if get_history:
            return hist
        pass

class GRUBasedModel(RNNBasedModel):
    def __init__(self,
                 n_class: int,
                 Params: dict):
        super(GRUBasedModel, self).__init__(n_class, Params)
        self.create()

    def create(self):
        tf.keras.utils.set_random_seed(1)
        tf.config.experimental.enable_op_determinism()
        for itr in range(self.Params['layers'] - 1):
            self.model.add(GRU(units=self.Params['units'][itr],
                               activation='tanh',
                               recurrent_activation='sigmoid',
                               return_sequences=True))
        self.model.add(GRU(units=self.Params['units'][self.Params['layers']-1],
                           activation='tanh',
                           recurrent_activation='sigmoid'))
        self.model.add(Dense(units=self.n_class,
                             activation='softmax'))
    
    def train(self, x, x_val, t, t_val,
              verbose: int = 0,
              get_history: bool = False):
        mcp = ModelCheckpoint('./checkpoint/gru.h5', monitor='val_accuracy', save_best_only=True)
        hist = self.model.fit(x, t, epochs=self.Params['epochs'], batch_size=self.Params['batch_size'],
                              verbose=verbose, validation_data=(x_val, t_val), callbacks=[mcp])
        self.model.load_weights('./checkpoint/gru.h5')
        if get_history:
            return hist
        pass

class ESNBasedModel(RNNBasedModel):
    def __init__(self,
                 n_class: int,
                 Params: dict):
        super(ESNBasedModel, self).__init__(n_class, Params)
        self.create()

    def create(self):
        tf.keras.utils.set_random_seed(1)
        tf.config.experimental.enable_op_determinism()
        for itr in range(self.Params['layers'] - 1):
            self.model.add(ESN(units=self.Params['units'][itr],
                               connectivity=self.Params['connectivity'],
                               leaky=self.Params['leaky'],
                               spectral_radius=self.Params['spectral_radius'],
                               kernel_initializer=RandomUniform(minval=-1*self.Params['input_scale'],
                                                                maxval=self.Params['input_scale'],
                                                                seed=self.Params['seed']),
                               return_sequences=True))
        self.model.add(ESN(units=self.Params['units'][self.Params['layers']-1],
                           connectivity=self.Params['connectivity'],
                           leaky=self.Params['leaky'],
                           spectral_radius=self.Params['spectral_radius'],
                           kernel_initializer=RandomUniform(minval=-1*self.Params['input_scale'],
                                                            maxval=self.Params['input_scale'],
                                                            seed=self.Params['seed'])))
        self.model.add(Dense(units=self.n_class,
                             activation=None))
    
    def train(self, x, t, *args):
        bias = self.model.layers[-1].get_weights()[-1]
        W_out = RidgeRegression(self.model, x, t, *args)
        self.model.layers[-1].set_weights([W_out, bias])
    

import numpy as np

def RidgeRegression(model,
                    x,
                    t,
                    Alpha=0.01,
                    use_batch=True,
                    batch_size=5000):
    units = model.layers[-1].get_weights()[0].shape[0]
    last_layer = model.layers[-1]
    model.pop()
    if use_batch:
        batches = x.shape[0] // batch_size
        H = np.zeros([1, units]).astype('float32')
        for n in range(batches):
            Hn = np.array(model(x[n*batch_size:(n+1)*batch_size]))
            H = np.vstack([H, Hn])
        Hn = np.array(model(x[batches*batch_size:]))
        H = np.vstack([H, Hn])
        H = H[1:]
    else:
        H = np.array(model(x))
    model.add(last_layer)
    W_out = np.linalg.inv((H.T @ H) + Alpha*np.eye(units)) @ H.T @ t
    
    return W_out