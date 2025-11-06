import tensorflow as tf
from keras.callbacks import ModelCheckpoint
from keras import backend as K
import numpy as np
from util.loss import *
from keras.callbacks import Callback
import json, warnings, keras

import time

class TimeHistory(Callback):
    def on_train_begin(self, logs={}):
        self.times = []

    def on_epoch_begin(self, epoch, logs={}):
        self.epoch_time_start = time.time()

    def on_epoch_end(self, epoch, logs={}):
        self.times.append(time.time() - self.epoch_time_start)

class ZiyuEarlyStopping(keras.callbacks.Callback):
    def __init__(self, min_delta=0, patience=0, verbose=0, predict_batch_size=1024):
        #print("self vars: ",vars(self))  #uncomment and discover some things =)

        # FROM EARLY STOP
        super(ZiyuEarlyStopping, self).__init__()
        self.patience = patience
        self.verbose = verbose
        self.min_delta = min_delta
        self.wait = 0
        self.stopped_epoch = 0
        self.monitor_op = np.greater
        self.predict_batch_size=predict_batch_size

    def on_batch_begin(self, batch, logs={}):
        if not(self.verbose > 1):
            if(batch!=0):
                print("")
            print("Hi! on_batch_begin() , batch=",batch,",logs:",logs)
            #print("self vars: ",vars(self))  #uncomment and discover some things =)

    def on_batch_end(self, batch, logs={}):
        if not(self.verbose > 1):
            print("Hi! on_batch_end() , batch=",batch,",logs:",logs)
            #print("self vars: ",vars(self))  #uncomment and discover some things =)

    def on_train_begin(self, logs={}):
        if not(self.verbose > 1):
            print("Hi! on_train_begin() ,logs:",logs)
            #print("self vars: ",vars(self))  #uncomment and discover some things =)

        # FROM EARLY STOP
        # Allow instances to be re-used
        self.wait = 0
        self.stopped_epoch = 0
        self.best = -np.Inf

    def on_train_end(self, logs={}):
        if not(self.verbose > 1):
            print("Hi! on_train_end() ,logs:",logs)
            #print("self vars: ",vars(self))  #uncomment and discover some things =)

        # FROM EARLY STOP
        if self.stopped_epoch > 0 and self.verbose > 0:
            print('Epoch ',self.stopped_epoch,': GiniEarlyStopping')

    def on_epoch_begin(self, epoch, logs={}):
        if not(self.verbose > 1):
            print("Hi! on_epoch_begin() , epoch=",epoch,",logs:",logs)
            #print("self vars: ",vars(self))  #uncomment and discover some things =)

    def on_epoch_end(self, epoch, logs={}):
        if(self.validation_data):
            y_hat_val=self.model.predict(self.validation_data[0],batch_size=self.predict_batch_size)

        if(self.verbose > 1):
            print("Hi! on_epoch_end() , epoch=",epoch,",logs:",logs)
            if epoch==0:
                with open("logs.json", "w", encoding='utf-8') as json_file:
                    json.dump(logs, json_file)
                    json_file.write("\n")
                    print("epoch {} :\n {}".format(epoch, logs))
            else:
                with open("logs.json", "r", encoding='utf-8') as json_file:
                    for line in json_file: pass
                    previous = line
                with open("logs.json", "a", encoding='utf-8') as json_file:
                    json.dump(logs, json_file)
                    json_file.write("\n")
                    print("Epoch {} :\n{}\nEpoch {} :\n {}".format(epoch-1,
                                                        previous, epoch, logs))
            #print("self vars: ",vars(self))  #uncomment and discover some things =)
            #print('\n\nCurrent  Logs (others metrics):',logs)

        # FROM EARLY STOP
        if(self.validation_data):
            current = logs.get("om")
            if self.monitor_op(current - self.min_delta, self.best):
                self.best = current
                self.wait = 0
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    self.stopped_epoch = epoch
                    self.model.stop_training = True


class EarlyStoppingByOMVal(Callback):
    def __init__(self, monitor='loss', value=0.01, verbose=0):
        super(Callback, self).__init__()
        self.monitor = monitor
        self.value = value
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs={}):
        current = logs.get(self.monitor)
        if current is None:
            print("Early stopping requires %s available!" % self.monitor)
            exit()
        print("current : ",current)
        print("logs : ", logs)
        if current > self.value:

            if self.verbose > 0:
                print("Epoch %05d: early stopping THR" % epoch)
            self.model.stop_training = True


class ModelCheckpointForBatch(Callback):
    def __init__(self, filepath, monitor='val_loss', verbose=0,
                 save_best_only=False, save_weights_only=False,
                 mode='auto', period=1):
        super(ModelCheckpointForBatch, self).__init__()
        self.monitor = monitor
        self.verbose = verbose
        self.filepath = filepath
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.period = period
        self.epochs_since_last_save = 0

        if mode not in ['auto', 'min', 'max']:
            warnings.warn('ModelCheckpoint mode %s is unknown, '
                          'fallback to auto mode.' % (mode),
                          RuntimeWarning)
            mode = 'auto'

        if mode == 'min':
            self.monitor_op = np.less
            self.best = np.Inf
        elif mode == 'max':
            self.monitor_op = np.greater
            self.best = -np.Inf
        else:
            if 'acc' in self.monitor or self.monitor.startswith('fmeasure'):
                self.monitor_op = np.greater
                self.best = -np.Inf
            else:
                self.monitor_op = np.less
                self.best = np.Inf
    def on_train_begin(self, logs={}):
        self.times = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.epochs_since_last_save += 1
        if self.epochs_since_last_save >= self.period:
            self.epochs_since_last_save = 0
            filepath = self.filepath.format(epoch=epoch + 1, **logs)
            if self.save_best_only:
                current = logs.get(self.monitor)
                if current is None:
                    warnings.warn('Can save best model only with %s available, '
                                  'skipping.' % (self.monitor), RuntimeWarning)
                else:
                    if self.monitor_op(current, self.best):
                        if self.verbose > 0:
                            print('\t %s improved from %0.5f to %0.5f,'
                                  ' saving model to %s'
                                  % (self.monitor, self.best,
                                     current, filepath))
                        self.best = current
                        if self.save_weights_only:
                            self.model.save_weights(filepath, overwrite=True)
                        else:
                            self.model.save(filepath, overwrite=True)
                    else:
                        if self.verbose >= 1:
                            print('\t %s did not improve from %0.5f' %
                                  (self.monitor, self.best))
            else:
                if self.verbose > 0:
                    print('\t saving model to %s' % (filepath))
                if self.save_weights_only:
                    self.model.save_weights(filepath, overwrite=True)
                else:
                    self.model.save(filepath, overwrite=True)

def create_callbacks(folder):
    checkpoint_loss = ModelCheckpoint(folder+'/model_loss.h5',
                                    monitor = 'val_loss', verbose = 0.5,
                                    save_best_only = True, mode = 'min')
    checkpoint_loss_train = ModelCheckpoint(folder+'/model_train_loss.h5',
                                    monitor = 'loss', verbose = 0.5,
                                    save_best_only = True, mode = 'min')
    checkpoint_om_train = ModelCheckpoint(folder+'/model_train_om.h5',
                                    monitor = 'om', verbose = 0.5,
                                    save_best_only = True, mode = 'max')
    checkpoint_om = ModelCheckpoint(folder+'/model_om.h5',
                                    monitor = 'val_om', verbose = 0.5,
                                    save_best_only = True, mode = 'max')
    # omTrainValueSmallerThen0_9 = EarlyStoppingByOMVal("om", 0.9, verbose=1)
    # omTrainValueSmallerThen0_85 = EarlyStoppingByOMVal("om", 0.85, verbose=1)
    # test = ZiyuEarlyStopping(patience=1, verbose=2)
    # return [test]
    return [checkpoint_loss_train, checkpoint_om_train,
            checkpoint_loss, checkpoint_om]

def create_callbacksForBatch(folder, all_use=True):
    time_callback = TimeHistory()
    if all_use == 'loss':
        checkpoint_loss = ModelCheckpointForBatch(folder+'/model_loss.h5',
                                        monitor = 'val_loss', verbose = 0.5,
                                        save_best_only = True, mode = 'min')
        checkpoint_loss_train = ModelCheckpointForBatch(folder+'/model_train_loss.h5',
                                        monitor = 'loss', verbose = 0.5,
                                        save_best_only = True, mode = 'min')
        return [checkpoint_loss_train, checkpoint_loss, time_callback]
    else:
        checkpoint_loss = ModelCheckpointForBatch(folder+'/model_loss.h5',
                                        monitor = 'val_loss', verbose = 0.5,
                                        save_best_only = True, mode = 'min')
        checkpoint_loss_train = ModelCheckpointForBatch(folder+'/model_train_loss.h5',
                                        monitor = 'loss', verbose = 0.5,
                                        save_best_only = True, mode = 'min')
        checkpoint_om_train = ModelCheckpointForBatch(folder+'/model_train_om.h5',
                                        monitor = 'om', verbose = 0.5,
                                        save_best_only = True, mode = 'max')
        checkpoint_om = ModelCheckpointForBatch(folder+'/model_om.h5',
                                        monitor = 'val_om', verbose = 0.5,
                                        save_best_only = True, mode = 'max')

        return [checkpoint_loss_train, checkpoint_om_train,
                checkpoint_loss, checkpoint_om, time_callback]

def binary_accuracy(y_true, y_pred):
    return K.mean(K.equal(y_true, K.round(y_pred)), axis=[1,2])

def om(y_true, y_pred):
    # intersection = y_true * y_pred
    # notTrue = 1 - y_true
    # union = y_true + (notTrue * y_pred)
    # return (K.sum(intersection, axis=-1) + K.epsilon()) / (K.sum(union, axis=-1) + K.epsilon())
    intersection = K.sum(y_true*K.round(y_pred),axis=[1,2])
    trueSet = K.sum(y_true,axis=[1,2])
    predSet = K.sum(K.round(y_pred),axis=[1,2])
    union = trueSet + predSet - intersection
    # numOfPixel = K.shape(intersection)[0] * K.shape(intersection)[1]

    # union = tf.Print(union, [K.shape(union)], "sss is")
    # overlap_metric = (K.sum(intersection) + K.epsilon()) / (K.sum(union) + K.epsilon())
    # overlap_metric = tf.Print(overlap_metric, [K.shape(overlap_metric)], "sss is")
    # return overlap_metric
    # print(K.int_shape(overlap_metric),K.int_shape(K.mean(overlap_metric)))
    # K.print_tensor(K.mean(overlap_metric), message='K.mean(overlap_metric) = ')
    overlap_metric = (intersection + K.epsilon()) / (union + K.epsilon())
    return K.mean(overlap_metric)
    # overlap_metric = K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    # return K.mean(overlap_metric)

def save_history(history,path):
    his = np.array(history.history)
    np.save(path,his)

def loss_arg(loss):
    if loss == 'CE': return binary_cross_entropy
    if loss == 'DL': return Dice_loss
    if loss == 'SS': return Sensitivity_Specificty
    if loss == 'WCE': return weighted_CE
    if loss == 'WDL': return weighted_DL
    if loss == 'WSS': return weighted_SS
    return None


def fit_training(X,y,X_val,y_val,model,args):
    print('loss function:',loss_arg(args.loss))
    print("Input data shape:{}".format(X.shape))
    call_backs = create_callbacks(args.model_dest)
    model.compile(loss=loss_arg(args.loss),optimizer='adam',metrics=[binary_accuracy,om])
    history = model.fit(X, y,
    batch_size=args.batch_size,
    epochs=args.epochs,
    verbose=1,
    validation_split=0.0,validation_data=(X_val,y_val),callbacks=call_backs, shuffle=False)
    # from keras.utils import multi_gpu_model
    # parallel_model = multi_gpu_model(model, gpus=2)
    # parallel_model.compile(loss=loss_arg(args.loss),
    #         optimizer='adam',metrics=[binary_accuracy,om])
    # model.compile(loss=loss_arg(args.loss),optimizer='adam',metrics=[binary_accuracy,om])
    # history = parallel_model.fit(X, y,
    # batch_size=args.batch_size,
    # epochs=args.epochs,
    # verbose=1,
    # validation_split=0.0,validation_data=(X_val,y_val),callbacks=call_backs)

    save_history(history,args.model_dest+'/history.npy')
