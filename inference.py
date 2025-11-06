import numpy as np
import matplotlib.pyplot as plt
import scipy.misc
import os
# keras module
import tensorflow as tf
from keras import Model
from keras import backend as K
from keras.models import load_model
from util.loss import *

class ArgumentForLoss(object):
    def __init__(self, loss_ratio, consecutive):
        self.loss_ratio = loss_ratio
        self.consecutive = consecutive
        
data_path = './inference/inference_data/'
inference_dest = './inference/prediction/'

# model_dest = './experiment/wholeLiver_cons2_conn5_loss3/'
# add_feature = False

model_dest = './experiment/rightLiver_cons2_conn5_loss3_add_feature/'
add_feature = True

loss = 'weightedCDL'
input_shape = (512, 512)
consecutive = 2
loss_ratio = 3


args = ArgumentForLoss(loss_ratio, consecutive)
model = load_model(
            model_dest+'/model_loss.h5',
            {
                loss_arg("DL")[0]:loss_arg("DL")[1],
                loss_arg("cDL")[0]:loss_arg(loss, args)[1],
                loss_arg("cDL3")[0]:loss_arg(loss, args)[1],
                loss_arg(loss)[0]:loss_arg(loss, args)[1],
                'tf':tf
            })

image_list = list()
im_list = os.listdir(data_path)
im_list.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))
for im in im_list:
    img = scipy.misc.imread(os.path.join(data_path, im), flatten=False, mode='L')
    img = img.reshape(input_shape[0], input_shape[1],1).astype('float32')
    tmp_X = (img-np.min(img))/(np.max(img)-np.min(img))
    if add_feature:
        feature = scipy.misc.imread("./inference/feature/"+im, flatten=False, mode='L')
        feature = feature.reshape(input_shape[0], input_shape[1],1).astype('float32')/255
        tmp_X = np.dstack((tmp_X, feature))
        tmp_X = np.array(tmp_X)
    image_list.append(tmp_X)
X = np.array(image_list)
if consecutive == 2 or consecutive == 3:
    a = np.asarray(X)
    if args.consecutive == 3:
        if a.shape[0] == 1:
            b = a; c = a
        else:
            b = np.insert(a[1:], -1, np.array(a[-1]), 0)
            c = np.insert(b[1:], -1, np.array(a[-1]), 0)
        pred = model.predict([a,b,c], batch_size=10, verbose=1)
    elif args.consecutive == 2:
        print(a.shape)
        b = a if a.shape[0] == 1 else np.insert(a[1:], -1, np.array(a[-1]), 0)
        pred = model.predict([a,b], batch_size=10, verbose=1)
else:
    pred = model.predict(X, batch_size=10, verbose=1)

for p, im_name in zip(pred, im_list):
    scipy.misc.imsave(os.path.join(inference_dest, im_name),np.round(p)[...,0])