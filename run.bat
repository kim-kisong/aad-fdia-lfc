mkdir pretrained results

@REM Pretraining evaluation (Table 5)
python evaluate.py --model esn --save
python evaluate.py --model lstm --units 300 --step 120 --optimizer adamax --loss categorical_crossentropy --batch_size 1024 --save
python evaluate.py --model gru --units 300 --step 120 --optimizer adamax --loss categorical_crossentropy --batch_size 1024 --save

@REM Degradation in 3 cases (Table 6)
python degrade.py --model esn --data 201 --save
python degrade.py --model esn --data 202 --save
python degrade.py --model esn --data 203 --save
python degrade.py --model lstm --data 201 --save
python degrade.py --model lstm --data 202 --save
python degrade.py --model lstm --data 203 --save
python degrade.py --model gru --data 201 --save
python degrade.py --model gru --data 202 --save
python degrade.py --model gru --data 203 --save

@REM 20-fold cross-validation for retraining (Table 7)
python retrain_cv.py --model esn --data 202 --save
python retrain_cv.py --model esn --data 203 --save
python retrain_cv.py --model lstm --data 202 --save
python retrain_cv.py --model lstm --data 203 --save
python retrain_cv.py --model gru --data 202 --save
python retrain_cv.py --model gru --data 203 --save

@REM Robustness of retraining (Table 8)
python robust.py --model esn --save
python robust.py --model lstm --save
python robust.py --model gru --save

@REM Retraining of ESN with error-injected dataset (Table 9)
python robust.py --model esn --data 203 305 310 --save

@REM Retraining with reduced dataset (Figure. 8)
python retrain_change_testsize.py --model esn --data 202 --save
python retrain_change_testsize.py --model esn --data 203 --save
python retrain_change_testsize.py --model lstm --data 202 --save
python retrain_change_testsize.py --model lstm --data 203 --save
python retrain_change_testsize.py --model gru --data 202 --save
python retrain_change_testsize.py --model gru --data 203 --save