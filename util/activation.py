import tensorflow as tf
import keras.backend as K
import numpy as np

def alpha_sigmoid(x, alpha=0.1):
    return  K.sigmoid(alpha*x)

def customized_activation(name):
    if name == "linear":
        return "linear", K.linear
    if name == "sigmoid":
        return "sigmoid", K.sigmoid
    if name == "alpha_sigmoid":
        return "alpha_sigmoid", alpha_sigmoid
