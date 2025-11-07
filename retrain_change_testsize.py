import numpy as np
import pandas as pd
import keras
from classifier import RNNBasedClassifier
from databox import Databox
from processor import Processor
import tools
import time
import gc
from sklearn.metrics import classification_report
import argparse

parser = argparse.ArgumentParser(description='K-FoldCV for re-training')

parser.add_argument('--model', '-m', default='esn', choices=['esn', 'lstm', 'gru', 'simplernn'])
parser.add_argument('--n_class', default=5, type=int, help='Number of class')
parser.add_argument('--data', default=202, type=int, help='Data index used for retraining')
parser.add_argument('--save', action='store_true')

args = parser.parse_args()

basepath = './data/dataset{}.csv'
indexes = [args.data]
filepaths = tools.pathlist(basepath, indexes)
db = Databox(filepaths)
db.slice_data(-4, retain='right')

# -------------------------------------------------------------------
# Model Selection
# a. ESN
# -> HyperParams = {1, 150, [1300], 0.5, 0.01, 0.05, 0.99, 42,
#                  'adam', 'mse', 'accuracy', -, 512}
# 
# b. LSTM or GRU
# -> HyperParams = {1, 120, [300], -, -, -, -, -, 'adamax', 
#                  'categorical_crossentropy', 'accuracy', 50, 256}
# -------------------------------------------------------------------

if args.model.upper() == 'ESN':
    # ESN default
    HyperParams = {'layers': 1,
                    'step': 150,
                    'units': [1300],
                    'input_scale': 0.5,
                    'connectivity': 0.01,
                    'leaky': 0.05,
                    'spectral_radius': 0.99,
                    'seed': 42,
                    'optimizer': 'adam',
                    'loss': 'mse',
                    'metrics': 'accuracy',
                    'batch_size': 512}
else:
    # other RNNs default
    HyperParams = {'layers': 1,
                    'step': 120,
                    'units': [300],
                    'optimizer': 'adamax',
                    'loss': 'categorical_crossentropy',
                    'metrics': 'accuracy',
                    'epochs': 50,
                    'batch_size': 256}

proc = Processor(db.get_features(-3), db.get_labels(-3))
proc.one_hot_encode(n_class=args.n_class)
proc.sequentialize(HyperParams['step'])
K = 20
inputs, outputs = proc.Ksplit(K=K, shuffle=True)

clf = RNNBasedClassifier(n_class=args.n_class, ModelName=args.model, ModelParams=HyperParams)
if args.model.upper() == 'ESN':
    clf.model.compile()
    clf.model.build(proc.features.shape[-1])

test_size = list(np.arange(4, 20))
idx_list = list(np.arange(K)) + list(np.arange(K-1))

met_all = None
df_avg = None
for ts in test_size:
    for itr in range(len(inputs)):
        x_train = np.concatenate([inputs[idx] for idx in idx_list[itr:itr+K-ts]], axis=0)
        t_train = np.concatenate([outputs[idx] for idx in idx_list[itr:itr+K-ts]], axis=0)
        x_val = proc.input
        t_val = proc.output
        x_train, x_val = proc.standardize(x_train, x_val)
        
        if args.model.upper() == 'ESN':
            train_sta = time.perf_counter()
            clf.model.train(x_train, t_train)
            train_end = time.perf_counter()
        else:
            clf.model.model = keras.models.load_model(f"./pretrained/{args.model.lower()}_{args.n_class}class.h5")
            train_sta = time.perf_counter()
            clf.model.train(x_train, x_val, t_train, t_val)
            train_end = time.perf_counter()

        pred = clf.model.predict(x_val).argmax(axis=-1)
        classification_report(t_val.argmax(-1), pred, digits=4)
        metrics = classification_report(t_val.argmax(-1), pred, digits=4, output_dict=True)

        if met_all is None:
            met_all = pd.DataFrame(metrics)
            met_all['time'] = train_end-train_sta
        else:
            new = pd.DataFrame(metrics)
            new['time'] = train_end-train_sta
            met_all = pd.concat([met_all, new])

        print(f"\r  Iteration: {itr+1} / {K}", end="")

        gc.collect()
        pass

    avg = np.mean(met_all.values.reshape(-1, 4, 9), axis=0)
    if df_avg is None:
        df_avg = pd.DataFrame(avg, index=['precision', 'recall', 'f1-score', 'support'], 
                              columns=['0', '1', '2', '3', '4', 'accuracy', 'macro avg', 'weighted avg', 'time'])
    else:
        new_avg = pd.DataFrame(avg, index=['precision', 'recall', 'f1-score', 'support'], 
                               columns=['0', '1', '2', '3', '4', 'accuracy', 'macro avg', 'weighted avg', 'time'])
        df_avg = pd.concat([df_avg, new_avg])

if args.save:
    met_all.to_csv(f"./results/retraining_{K}foldCV_ts4to19_{args.model.lower()}_dataset{indexes[0]}_{args.n_class}class.csv")
    df_avg.to_csv(f"./results/retraining_{K}foldCV_ts4to19_{args.model.lower()}_dataset{indexes[0]}_{args.n_class}class_avg.csv")
