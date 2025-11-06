import numpy as np
import tensorflow
import keras
from keras import Model
from keras.layers import Dense, Activation,Dropout,Flatten,add,Input,UpSampling2D,concatenate,ZeroPadding2D,BatchNormalization,concatenate
from keras.layers.core import Activation, Dense, Dropout, Flatten, Lambda
from keras.layers.convolutional import Conv2D,Conv2DTranspose,SeparableConv2D,DepthwiseConv2D
from keras.layers.pooling import MaxPooling2D,AveragePooling2D
from keras.callbacks import ModelCheckpoint
from keras import backend as K
from keras.models import load_model
from keras import optimizers
from keras.utils import plot_model
from contextlib import redirect_stdout
from util.layers.dynamic_gaussian import Gaussian_filter
from util.layers.trainable_gradient import Gradient_filter
from util.activation import *

def output_layer(inputs):
    with tf.variable_scope("output"):
        output = Conv2D(1 ,name='output', kernel_size=(1, 1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='sigmoid')(inputs)
    return output

def padding_calculate(H, W, blocks):
    padding_H = [False]*blocks
    for i in range(blocks):
        if H%2!=0:
            padding_H[-(i+1)]=True
        H=int(H/2)
    padding_W = [False]*blocks
    for i in range(blocks):
        if W%2!=0:
            padding_W[-(i+1)]=True
        W=int(W/2)
    #print("padding_H :{}, padding_W: {}".format(padding_H,padding_W))
    return padding_H, padding_W
    pass

def filters(input_channel):
    output_filter = np.zeros((3,3,input_channel,8))
    filt = np.array([
                        [[1/16,2/16,1/16],
                        [2/16,4/16,2/16],
                        [1/16,2/16,1/16]],

                        [[0,1,0],
                        [1,-4,1],
                        [0,1,0]],

                        [[1,0,-1],
                        [2,0,-2],
                        [1,0,-1]],

                        [[1,2,1],
                        [0,0,0],
                        [-1,-2,-1]],

                        [[1,0,-1],
                        [1,0,-1],
                        [1,0,-1]],

                        [[1,1,1],
                        [0,0,0],
                        [-1,-1,-1]],

                        [[3,0,-3],
                        [10,0,-10],
                        [3,0,-3]],

                        [[3,10,3],
                        [0,0,0],
                        [-3,-10,-3]],
        ])
    filt = np.transpose(filt,axes=(1,2,0))
    for i in range(input_channel):
        for j in range(8):
            output_filter[:,:,i,j] = filt[:,:,j]
    # for i in range(input_channel):
    #     for j in range(8):
    #         print(output_filter[:,:,i,j])

    return output_filter

def model_summary(model, model_dest):
    plot_model(model,to_file=model_dest+'/model.png',show_shapes=True)
    trainable_count = int(np.sum([K.count_params(p) for p in set(model.trainable_weights)]))
    nontrainable_count = int(np.sum([K.count_params(p) for p in set(model.non_trainable_weights)]))
    with open(model_dest+'/modelsummary.txt', 'w') as f:
        f.write('Number of non-trainable parameters: '+str(nontrainable_count)+'\n')
        f.write('Number of trainable parameters:     '+str(trainable_count)+'\n')
        f.write('Number of total parameters:         '+str(nontrainable_count+trainable_count)+'\n')
        with redirect_stdout(f):
            model.summary()

    print('######################################-Summary-#########################################')
    print('Number of non-trainable parameters:',nontrainable_count)
    print('Number of trainable parameters:    ',trainable_count)
    print('Number of total parameters:        ',nontrainable_count+trainable_count)
    print('########################################################################################')
    return None

def fcn_graph(blocks,block_conv,block_channels,dropout_rate,input_shape,channels,model_dest):
    print("FCN graph")
    H, W = input_shape[0], input_shape[1]
    padding_H, padding_W = padding_calculate(H, W, blocks)
    output_frame = 4
    up_block_channels = [block_channels[-(x+2)] for x in range(len(block_channels)-1)]+ [output_frame]
    maxp_list = list()
    input_img = Input(batch_shape=(None,None,None,channels))

    #----down sampling----
    for i in range(blocks):
        for j in range(block_conv):
            layer_name = 'down_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'down_block_'+str(i)+'_BN_'+str(j)
            if i==0 and j == 0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(input_img)
                conv = BatchNormalization(name=layer_name_BN)(conv)
            elif i!=0 and j==0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[i-1])
                conv = BatchNormalization(name=layer_name_BN)(conv)
            else:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(conv)
                conv = BatchNormalization(name=layer_name_BN)(conv)

        maxp = MaxPooling2D(name='down_block_'+str(i)+'_maxp')(conv)
        maxp = Dropout(dropout_rate,name='down_block_'+str(i)+'_dropout')(maxp)
        maxp_list.append(maxp)
    #----down sampling----
    #-----up sampling-----
    for i in range(blocks):
        for j in range(block_conv+1):
            layer_name = 'up_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'up_block_'+str(i)+'_BN_'+str(j)
            layer_name_convt = 'up_block_'+str(i)+'_ConvT'
            if i==0 and j == 0:
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv1', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[-(i+1)])
                up = BatchNormalization(name='mini_maxp_BN1')(up)
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv2', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name='mini_maxp_BN2')(up)
                up = Dropout(dropout_rate,name='mini_maxp_BN2_dropout')(up)

                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                # ((top_pad, bottom_pad), (left_pad, right_pad))
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            elif i!=0 and j==0:
                up = add([maxp_list[-(i+1)],up])
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            else:
                up = Conv2D(up_block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
    #-----up sampling-----
    output = output_layer(up)
    model = Model(input_img,output)
    model_summary(model, model_dest)

    return model
    pass

def U_net(channels, args):
    print("Unet graph")
    blocks, block_conv, block_channels = args.blocks,  args.block_conv,  args.block_channels
    dropout_rate, model_dest = args.dropout_rate, args.model_dest
    padding_H, padding_W = padding_calculate(args.H, args.W, blocks)
    output_frame = 4
    up_block_channels = [block_channels[-(x+2)] for x in range(len(block_channels)-1)]+ [output_frame]
    maxp_list = list()
    input_img = Input(batch_shape=(None,None,None,channels))
    connected_block = [i for i in range(args.connected)]
    #----down sampling----
    for i in range(blocks):
        for j in range(block_conv):
            layer_name = 'down_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'down_block_'+str(i)+'_BN_'+str(j)
            if i==0 and j == 0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(input_img)
                conv = BatchNormalization(name=layer_name_BN)(conv)
            elif i!=0 and j==0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[i-1])
                conv = BatchNormalization(name=layer_name_BN)(conv)
            else:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(conv)
                conv = BatchNormalization(name=layer_name_BN)(conv)

        maxp = MaxPooling2D(name='down_block_'+str(i)+'_maxp')(conv)
        maxp = Dropout(dropout_rate,name='down_block_'+str(i)+'_dropout')(maxp)
        maxp_list.append(maxp)
    #----down sampling----
    #-----up sampling-----
    for i in range(blocks):
        for j in range(block_conv+1):
            layer_name = 'up_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'up_block_'+str(i)+'_BN_'+str(j)
            layer_name_convt = 'up_block_'+str(i)+'_ConvT'
            if i==0 and j == 0:
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv1', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[-(i+1)])
                up = BatchNormalization(name='mini_maxp_BN1')(up)
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv2', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name='mini_maxp_BN2')(up)
                up = Dropout(dropout_rate,name='mini_maxp_BN2_dropout')(up)

                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                # ((top_pad, bottom_pad), (left_pad, right_pad))
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            elif i!=0 and j==0:
                if args.connected == 1:
                    pass
                else:
                    if i in connected_block:
                        up = concatenate([maxp_list[-(i+1)], up])
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            else:
                up = Conv2D(up_block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
    #-----up sampling-----
    output = output_layer(up)
    model = Model(input_img,output)
    model_summary(model, model_dest)

    return model
    pass

def depthwise_graph(blocks,block_conv,block_channels,dropout_rate,input_shape,channels,model_dest):
    print("Depthwise graph")
    H, W = input_shape[0], input_shape[1]
    padding_H, padding_W = padding_calculate(H, W, blocks)
    output_frame = 4
    up_block_channels = [block_channels[-(x+2)] for x in range(len(block_channels)-1)]+ [output_frame]
    maxp_list = list()
    input_img = Input(batch_shape=(None,None,None,channels))
    nontrainable_name = list()

    #----down sampling----
    for i in range(blocks):
        for j in range(block_conv):
            layer_name = 'down_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'down_block_'+str(i)+'_BN_'+str(j)
            layer_name_depth = 'down_block_'+str(i)+'_depth'

            if i==0 and j == 0:
                conv = Conv2D(int(block_channels[i]/2) ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(input_img)
                conv = BatchNormalization(name=layer_name_BN)(conv)

                conv_depth_input = DepthwiseConv2D(depth_multiplier=8,name=layer_name_depth, kernel_size=(3,3), padding='same',dilation_rate=(1, 1))(input_img)
                conv_depth_input = BatchNormalization(name=layer_name_depth+'_BN')(conv_depth_input)

                pointwise_conv = Conv2D(int(block_channels[i]/2) ,name='pointwise_'+str(i), kernel_size=(1,1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='sigmoid')(conv_depth_input)
                pointwise_conv= BatchNormalization(name=layer_name_depth+'_BN_2')(pointwise_conv)
                combine = concatenate([pointwise_conv,conv])

            elif i!=0 and j==0:
                conv = Conv2D(int(block_channels[i]/2) ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[i-1])
                conv = BatchNormalization(name=layer_name_BN)(conv)

                conv_depth = DepthwiseConv2D(depth_multiplier=8,name=layer_name_depth, kernel_size=(3,3), padding='same',dilation_rate=(1, 1))(maxp_list[i-1])
                conv_depth = BatchNormalization(name=layer_name_depth+'_BN')(conv_depth)

                pointwise_conv = Conv2D(int(block_channels[i]/2) ,name='pointwise_'+str(i), kernel_size=(1,1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='sigmoid')(conv_depth)
                pointwise_conv= BatchNormalization(name=layer_name_depth+'_BN_2')(pointwise_conv)
                combine = concatenate([pointwise_conv,conv])

            elif  j==1:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(combine)
                conv = BatchNormalization(name=layer_name_BN)(conv)

            else:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(conv)
                conv = BatchNormalization(name=layer_name_BN)(conv)

        nontrainable_name.append(layer_name_depth)
        maxp = MaxPooling2D(name='down_block_'+str(i)+'_maxp')(conv)
        maxp = Dropout(dropout_rate,name='down_block_'+str(i)+'_dropout')(maxp)
        maxp_list.append(maxp)
    #----down sampling----

    #-----up sampling-----
    for i in range(blocks):
        for j in range(block_conv+1):
            layer_name = 'up_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'up_block_'+str(i)+'_BN_'+str(j)
            layer_name_convt = 'up_block_'+str(i)+'_ConvT'
            if i==0 and j == 0:
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv1', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[-(i+1)])
                up = BatchNormalization(name='mini_maxp_BN1')(up)
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv2', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name='mini_maxp_BN2')(up)
                up = Dropout(dropout_rate,name='mini_maxp_BN2_dropout')(up)
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            elif i!=0 and j==0:
                up = add([maxp_list[-(i+1)],up])
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            else:
                up = Conv2D(up_block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
    #-----up sampling-----
    output = output_layer(up)
    model = Model(input_img,output)
    layer_dict = dict([(layer.name, layer) for layer in model.layers])
    for name in nontrainable_name:
        input_channel = layer_dict[name].input_shape[3]
        bias = layer_dict[name].get_weights()[1]
        init_filter = filters(input_channel)
        # print(input_channel,init_filter.shape,layer_dict[name].get_weights()[0].shape)
        layer_dict[name].set_weights([init_filter,bias])
        layer_dict[name].trainable=False
    model_summary(model, model_dest)

    return model
    pass

def customized_num_filter_graph(blocks,block_conv,block_channels,dropout_rate,input_shape,channels,model_dest,num_nontrainable_conv):
    print("Customized num filter graph")
    nontrainable_conv = [x for x in range(num_nontrainable_conv)]
    H, W = input_shape[0], input_shape[1]
    padding_H, padding_W = padding_calculate(H, W, blocks)
    output_frame = 4
    up_block_channels = [block_channels[-(x+2)] for x in range(len(block_channels)-1)]+ [output_frame]
    maxp_list = list()
    input_img = Input(batch_shape=(None,None,None,channels))
    nontrainable_name = list()

    #----down sampling----
    for i in range(blocks):
        for j in range(block_conv):
            layer_name = 'down_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'down_block_'+str(i)+'_BN_'+str(j)
            layer_name_depth = 'down_block_'+str(i)+'_depth'

            if i==0 and i in nontrainable_conv and j == 0:
                conv = Conv2D(int(block_channels[i]/2) ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(input_img)
                conv = BatchNormalization(name=layer_name_BN)(conv)

                conv_depth_input = DepthwiseConv2D(depth_multiplier=8,name=layer_name_depth, kernel_size=(3,3), padding='same',dilation_rate=(1, 1))(input_img)
                conv_depth_input = BatchNormalization(name=layer_name_depth+'_BN')(conv_depth_input)

                pointwise_conv = Conv2D(int(block_channels[i]/2) ,name='pointwise_'+str(i), kernel_size=(1,1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='sigmoid')(conv_depth_input)
                pointwise_conv= BatchNormalization(name=layer_name_depth+'_BN_2')(pointwise_conv)
                combine = concatenate([pointwise_conv,conv])

            elif i==0 and i not in nontrainable_conv and j==0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(input_img)
                combine = BatchNormalization(name=layer_name_BN)(conv)

            elif i!=0 and i in nontrainable_conv and j==0:
                conv = Conv2D(int(block_channels[i]/2) ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[i-1])
                conv = BatchNormalization(name=layer_name_BN)(conv)

                conv_depth = DepthwiseConv2D(depth_multiplier=8,name=layer_name_depth, kernel_size=(3,3), padding='same',dilation_rate=(1, 1))(maxp_list[i-1])
                conv_depth = BatchNormalization(name=layer_name_depth+'_BN')(conv_depth)

                pointwise_conv = Conv2D(int(block_channels[i]/2) ,name='pointwise_'+str(i), kernel_size=(1,1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='sigmoid')(conv_depth)
                pointwise_conv= BatchNormalization(name=layer_name_depth+'_BN_2')(pointwise_conv)
                combine = concatenate([pointwise_conv,conv])

            elif i!=0 and i not in nontrainable_conv and j==0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[i-1])
                combine = BatchNormalization(name=layer_name_BN)(conv)

            elif  j==1:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(combine)
                conv = BatchNormalization(name=layer_name_BN)(conv)

            else:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(conv)
                conv = BatchNormalization(name=layer_name_BN)(conv)
        if i in nontrainable_conv:
            nontrainable_name.append(layer_name_depth)
        maxp = MaxPooling2D(name='down_block_'+str(i)+'_maxp')(conv)
        maxp = Dropout(dropout_rate,name='down_block_'+str(i)+'_dropout')(maxp)
        maxp_list.append(maxp)
    #----down sampling----

    #-----up sampling-----
    for i in range(blocks):
        for j in range(block_conv+1):
            layer_name = 'up_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'up_block_'+str(i)+'_BN_'+str(j)
            layer_name_convt = 'up_block_'+str(i)+'_ConvT'
            if i==0 and j == 0:
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv1', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(maxp_list[-(i+1)])
                up = BatchNormalization(name='mini_maxp_BN1')(up)
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv2', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name='mini_maxp_BN2')(up)
                up = Dropout(dropout_rate,name='mini_maxp_BN2_dropout')(up)
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            elif i!=0 and j==0:
                up = add([maxp_list[-(i+1)],up])
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            else:
                up = Conv2D(up_block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation='relu')(up)
                up = BatchNormalization(name=layer_name_BN)(up)
    #-----up sampling-----
    output = output_layer(up)
    model = Model(input_img,output)

    layer_dict = dict([(layer.name, layer) for layer in model.layers])
    for name in nontrainable_name:
        input_channel = layer_dict[name].input_shape[3]
        bias = layer_dict[name].get_weights()[1]
        init_filter = filters(input_channel)
        # print(input_channel,init_filter.shape,layer_dict[name].get_weights()[0].shape)
        layer_dict[name].set_weights([init_filter,bias])
        layer_dict[name].trainable=False

    model_summary(model, model_dest)
    return model
    pass

def gaussian_filter_graph(blocks, block_conv, block_channels,
        dropout_rate, input_shape, channels, model_dest,
        num_gaussian_filter_blocks, trainable_gaussian_kernel_shape,
        conv_activation, output_activation):
    print("Gaussian filter graph")
    gaussian_filters = [x for x in range(num_gaussian_filter_blocks)]
    H, W = input_shape[0], input_shape[1]
    padding_H, padding_W = padding_calculate(H, W, blocks)
    output_frame = 4
    up_block_channels = [block_channels[-(x+2)] for x in range(len(block_channels)-1)]+ [output_frame]
    maxp_list = list()
    input_img = Input(batch_shape=(None,None,None,channels))
    guassian_kernel_shape = (int(trainable_gaussian_kernel_shape),int(trainable_gaussian_kernel_shape))

    #----down sampling----
    for i in range(blocks):
        for j in range(block_conv):
            layer_name = 'down_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'down_block_'+str(i)+'_BN_'+str(j)
            layer_name_depth = 'down_block_'+str(i)+'_gaussian'
            layer_name_gradient = 'down_block_'+str(i)+'_gradient'

            if i==0 and i in gaussian_filters and j == 0:
                conv = Conv2D(int(block_channels[i]/2)+2 ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(input_img)
                conv = BatchNormalization(name=layer_name_BN)(conv)

                conv_depth_input = Gaussian_filter(depth_multiplier=int(block_channels[i]/2)-2,name=layer_name_depth, kernel_size=guassian_kernel_shape,use_bias=False, padding='same',dilation_rate=(1, 1))(input_img)
                grad_input = Gradient_filter(depth_multiplier=4,name=layer_name_gradient, kernel_size=(5,5),use_bias=False, padding='same',dilation_rate=(1, 1))(conv_depth_input)
                conv_depth_input = BatchNormalization(name=layer_name_depth+'_BN')(grad_input)
                pointwise_conv = Conv2D(int(block_channels[i]/2)-2 ,name='pointwise_'+str(i), kernel_size=(1,1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(conv_depth_input)

                pointwise_conv= BatchNormalization(name=layer_name_depth+'_BN_2')(pointwise_conv)
                combine = concatenate([pointwise_conv,conv])

            elif i==0 and i not in gaussian_filters and j==0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(input_img)
                combine = BatchNormalization(name=layer_name_BN)(conv)

            elif i!=0 and i in gaussian_filters and j==0:
                conv = Conv2D(int(block_channels[i]/2) ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(maxp_list[i-1])
                conv = BatchNormalization(name=layer_name_BN)(conv)

                conv_depth = Gaussian_filter(depth_multiplier=int(block_channels[i]/2),name=layer_name_depth, kernel_size=(3,3), padding='same',dilation_rate=(1, 1))(maxp_list[i-1])
                conv_depth = BatchNormalization(name=layer_name_depth+'_BN')(conv_depth)

                pointwise_conv = Conv2D(int(block_channels[i]/2) ,name='pointwise_'+str(i), kernel_size=(1,1), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(conv_depth)
                pointwise_conv= BatchNormalization(name=layer_name_depth+'_BN_2')(pointwise_conv)
                combine = concatenate([pointwise_conv,conv])

            elif i!=0 and i not in gaussian_filters and j==0:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(maxp_list[i-1])
                combine = BatchNormalization(name=layer_name_BN)(conv)

            elif  j==1:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(combine)
                conv = BatchNormalization(name=layer_name_BN)(conv)

            else:
                conv = Conv2D(block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(conv)
                conv = BatchNormalization(name=layer_name_BN)(conv)

        maxp = MaxPooling2D(name='down_block_'+str(i)+'_maxp')(conv)
        maxp = Dropout(dropout_rate,name='down_block_'+str(i)+'_dropout')(maxp)
        maxp_list.append(maxp)
    #----down sampling----
    #-----up sampling-----
    for i in range(blocks):
        for j in range(block_conv+1):
            layer_name = 'up_block_'+str(i)+'_conv_'+str(j)
            layer_name_BN = 'up_block_'+str(i)+'_BN_'+str(j)
            layer_name_convt = 'up_block_'+str(i)+'_ConvT'
            if i==0 and j == 0:
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv1', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(maxp_list[-(i+1)])
                up = BatchNormalization(name='mini_maxp_BN1')(up)
                up = Conv2D(block_channels[-1] ,name='mini_maxp_conv2', kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(up)
                up = BatchNormalization(name='mini_maxp_BN2')(up)
                up = Dropout(dropout_rate,name='mini_maxp_BN2_dropout')(up)
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation=conv_activation)(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            elif i!=0 and j==0:
                up = add([maxp_list[-(i+1)],up])
                up = Conv2DTranspose(up_block_channels[i],name=layer_name_convt, kernel_size=(2,2),strides=(2, 2), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',
                    activation=conv_activation)(up)
                up = BatchNormalization(name=layer_name_BN)(up)
                if padding_H[i] == True and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == True and padding_W[i] == False:
                    up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                elif padding_H[i] == False and padding_W[i] == True:
                    up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                else:
                    pass
            else:
                up = Conv2D(up_block_channels[i] ,name=layer_name, kernel_size=(3,3), padding='same',dilation_rate=(1, 1),kernel_initializer='glorot_uniform',activation=conv_activation)(up)
                up = BatchNormalization(name=layer_name_BN)(up)
    #-----up sampling-----
    output = output_layer(up)
    model = Model(input_img,output)

    layer_dict = dict([(layer.name, layer) for layer in model.layers])
    print(layer_dict['down_block_0_gaussian'].get_weights())
    model_summary(model, model_dest)


    return model
    pass

def concurrent_fcn_graph(blocks,block_conv,block_channels,dropout_rate,input_shape,channels,model_dest, n=2, connected=1):
    print("consecutive model graph")
    H, W = input_shape[0], input_shape[1]
    padding_H, padding_W = padding_calculate(H, W, blocks)
    conv_storge, BN_storge, dp_storge, maxPool_storge = {}, {}, {}, {}
    encoder_layers = dict()
    def set_or_get_conv2d(name, block_channel):
        if name not in conv_storge:
            conv_storge[name] = Conv2D(block_channel ,name=name,
                                        kernel_size=(3,3),
                                        padding='same',
                                        dilation_rate=(1, 1),
                                        kernel_initializer='glorot_uniform',
                                        activation='relu')
        return conv_storge[name]

    def set_or_get_conv2dtranspose(name, block_channel):
        if name not in conv_storge:
            conv_storge[name] = Conv2DTranspose(block_channel ,name=name,
                                                kernel_size=(2,2),
                                                strides=(2, 2),
                                                padding='same',
                                                dilation_rate=(1, 1),
                                                kernel_initializer='glorot_uniform',
                                                activation='relu')
        return conv_storge[name]

    def set_or_get_BN(name):
        if name not in BN_storge:
            BN_storge[name] = BatchNormalization(name=name)
        return BN_storge[name]

    def set_or_get_maxPool(name):
        if name not in maxPool_storge:
            maxPool_storge[name] = MaxPooling2D(name=name)
        return maxPool_storge[name]

    def set_or_get_dp(name, rate):
        if name not in dp_storge:
            dp_storge[name] = Dropout(rate ,name=name)
        return dp_storge[name]
    def enc_layer(index, state="curr_"):
        return encoder_layers['{}down_block_{}_maxp'.format(state, index)]

    def buildDecoder_with_prev(inputs, block_conv, block_channels, dropout_rate=.25, feature_tensor=None, n=2, connected=1):
        up_block_channels = [block_channels[-(x+2)] for x in range(len(block_channels)-1)]+ [4]
        connected_block = [i for i in range(connected)]
        with tf.variable_scope(name_or_scope='up_blocks', reuse=tf.AUTO_REUSE):
            for i in range(len(block_channels)):
                for j in range(block_conv+1):
                    layer_name = 'up_block_{}_conv_{}'.format(i, j)
                    layer_name_BN = 'up_block_{}_BN_{}'.format(i, j)
                    layer_name_convt = 'up_block_{}_ConvT'.format(i)
                    if i==0 and j == 0:
                        if feature_tensor != None:
                            x = feature_tensor
                        else:
                            if n == 3:
                                x = concatenate([inputs['prev_down_block_{}_maxp'.format(len(block_channels)-1)],
                                         inputs['curr_down_block_{}_maxp'.format(len(block_channels)-1)],
                                         inputs['next_down_block_{}_maxp'.format(len(block_channels)-1)]])
                            else: # assume n==2
                                x = concatenate([inputs['prev_down_block_{}_maxp'.format(len(block_channels)-1)],
                                         inputs['curr_down_block_{}_maxp'.format(len(block_channels)-1)]])
                        up = set_or_get_conv2d("mini_maxp_conv1", block_channels[0])(x)
                        up = set_or_get_BN(name='mini_maxp_BN1')(up)
                        up = set_or_get_conv2d("mini_maxp_conv2", block_channels[0])(up)
                        up = set_or_get_BN(name='mini_maxp_BN2')(up)
                        up = set_or_get_dp('mini_maxp_BN2_dropout', dropout_rate)(up)

                        up = set_or_get_conv2dtranspose(layer_name_convt, up_block_channels[i])(up)
                        up = set_or_get_BN(name=layer_name_BN)(up)
                        # ((top_pad, bottom_pad), (left_pad, right_pad))
                        if padding_H[i] == True and padding_W[i] == True:
                            up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                        elif padding_H[i] == True and padding_W[i] == False:
                            up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                        elif padding_H[i] == False and padding_W[i] == True:
                            up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                        else:
                            pass
                    elif i!=0 and j==0:
                        # all connecting
                        if i in connected_block:
                            up = concatenate([inputs['curr_down_block_{}_maxp'.format(len(block_channels)-i-1)],
                                        inputs['prev_down_block_{}_maxp'.format(len(block_channels)-i-1)],
                                        up])

                        up = set_or_get_conv2dtranspose(layer_name_convt, up_block_channels[i])(up)
                        up = set_or_get_BN(name=layer_name_BN)(up)
                        if padding_H[i] == True and padding_W[i] == True:
                            up = ZeroPadding2D(padding=((0,1),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                        elif padding_H[i] == True and padding_W[i] == False:
                            up = ZeroPadding2D(padding=((0,1),(0,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                        elif padding_H[i] == False and padding_W[i] == True:
                            up = ZeroPadding2D(padding=((0,0),(1,0)),name='up_block_'+str(i)+'_zeropadd')(up)
                        else:
                            pass

                    else:
                        up = set_or_get_conv2d(layer_name, up_block_channels[i])(up)
                        up = set_or_get_BN(name=layer_name_BN)(up)
        return up

    if n == 3:
        input_img_prev = Input(shape=(H, W, channels), name="prev")
        input_img_curr = Input(shape=(H, W, channels), name="curr")
        input_img_next = Input(shape=(H, W, channels), name="next")
        def buildEncoder_with_prev(inputs1, inputs2, inputs3, block_conv, block_channels, dropout_rate=.25):
            with tf.variable_scope(name_or_scope='down_blocks', reuse=tf.AUTO_REUSE):
                for i in range(len(block_channels)):
                    for j in range(block_conv):
                        p_layer_name = '{}_down_block_{}_conv_{}'.format("prev",i,j)
                        p_layer_name_BN = '{}_down_block_{}_BN_{}'.format("prev",i,j)
                        c_layer_name = '{}_down_block_{}_conv_{}'.format("curr",i,j)
                        c_layer_name_BN = '{}_down_block_{}_BN_{}'.format("curr",i,j)
                        n_layer_name = '{}_down_block_{}_conv_{}'.format("next",i,j)
                        n_layer_name_BN = '{}_down_block_{}_BN_{}'.format("next",i,j)
                        if i==0 and j == 0:
                            pconv = set_or_get_conv2d(p_layer_name, block_channels[0])(inputs1)
                            pconv = set_or_get_BN(name=p_layer_name_BN)(pconv)

                            conv = set_or_get_conv2d(c_layer_name, block_channels[0])(inputs2)
                            conv = set_or_get_BN(name=c_layer_name_BN)(conv)

                            nconv = set_or_get_conv2d(n_layer_name, block_channels[0])(inputs3)
                            nconv = set_or_get_BN(name=n_layer_name_BN)(nconv)
                        elif i!=0 and j==0:
                            pconv = set_or_get_conv2d(p_layer_name, block_channels[i])(enc_layer(i-1, "prev_"))
                            pconv = set_or_get_BN(name=p_layer_name_BN)(pconv)

                            conv = set_or_get_conv2d(c_layer_name, block_channels[i])(enc_layer(i-1))
                            conv = set_or_get_BN(name=c_layer_name_BN)(conv)

                            nconv = set_or_get_conv2d(n_layer_name, block_channels[i])(enc_layer(i-1, "next_"))
                            nconv = set_or_get_BN(name=n_layer_name_BN)(nconv)
                        else:
                            pconv = set_or_get_conv2d(p_layer_name, block_channels[i])(pconv)
                            pconv = set_or_get_BN(name=p_layer_name_BN)(pconv)

                            conv = set_or_get_conv2d(c_layer_name, block_channels[i])(conv)
                            conv = set_or_get_BN(name=c_layer_name_BN)(conv)

                            nconv = set_or_get_conv2d(n_layer_name, block_channels[i])(nconv)
                            nconv = set_or_get_BN(name=n_layer_name_BN)(nconv)

                    pmaxp = set_or_get_maxPool(name='prev_down_block_{}_maxp'.format(i))(pconv)
                    pmaxp = set_or_get_dp(name='prev_down_block_{}_dropout'.format(i), rate=dropout_rate)(pmaxp)

                    maxp = set_or_get_maxPool(name='curr_down_block_{}_maxp'.format(i))(conv)
                    maxp = set_or_get_dp(name='curr_down_block_{}_dropout'.format(i), rate=dropout_rate)(maxp)

                    nmaxp = set_or_get_maxPool(name='next_down_block_{}_maxp'.format(i))(nconv)
                    nmaxp = set_or_get_dp(name='next_down_block_{}_dropout'.format(i), rate=dropout_rate)(nmaxp)


                    encoder_layers['curr_down_block_{}_maxp'.format(i)] = maxp
                    encoder_layers['prev_down_block_{}_maxp'.format(i)] = pmaxp
                    encoder_layers['next_down_block_{}_maxp'.format(i)] = nmaxp

            return encoder_layers
        encoder_outputs = buildEncoder_with_prev(input_img_prev, input_img_curr, input_img_next, block_conv, block_channels)
        decoder_output = buildDecoder_with_prev(encoder_outputs, block_conv, block_channels, n=3, connected=connected)
        unet_output = output_layer(decoder_output)
        model = Model(inputs=[input_img_prev, input_img_curr, input_img_next], outputs=unet_output)
    else: # assume n == 2
        input_img_prev = Input(shape=(H, W, channels), name="prev")
        input_img_curr = Input(shape=(H, W, channels), name="curr")
        def buildEncoder_with_prev(inputs1, inputs2, block_conv, block_channels, dropout_rate=.25):
            with tf.variable_scope(name_or_scope='down_blocks', reuse=tf.AUTO_REUSE):
                #for img_index in range(num_frame):
                for i in range(len(block_channels)):
                    for j in range(block_conv):
                        p_layer_name = '{}_down_block_{}_conv_{}'.format("prev",i,j)
                        p_layer_name_BN = '{}_down_block_{}_BN_{}'.format("prev",i,j)
                        c_layer_name = '{}_down_block_{}_conv_{}'.format("curr",i,j)
                        c_layer_name_BN = '{}_down_block_{}_BN_{}'.format("curr",i,j)
                        if i==0 and j == 0:
                            pconv = set_or_get_conv2d(p_layer_name, block_channels[0])(inputs1)
                            pconv = set_or_get_BN(name=p_layer_name_BN)(pconv)

                            conv = set_or_get_conv2d(c_layer_name, block_channels[0])(inputs2)
                            conv = set_or_get_BN(name=c_layer_name_BN)(conv)
                        elif i!=0 and j==0:
                            pconv = set_or_get_conv2d(p_layer_name, block_channels[i])(enc_layer(i-1, "prev_"))
                            pconv = set_or_get_BN(name=p_layer_name_BN)(pconv)

                            conv = set_or_get_conv2d(c_layer_name, block_channels[i])(enc_layer(i-1))
                            conv = set_or_get_BN(name=c_layer_name_BN)(conv)
                        else:
                            pconv = set_or_get_conv2d(p_layer_name, block_channels[i])(pconv)
                            pconv = set_or_get_BN(name=p_layer_name_BN)(pconv)

                            conv = set_or_get_conv2d(c_layer_name, block_channels[i])(conv)
                            conv = set_or_get_BN(name=c_layer_name_BN)(conv)

                    pmaxp = set_or_get_maxPool(name='prev_down_block_{}_maxp'.format(i))(pconv)
                    pmaxp = set_or_get_dp(name='prev_down_block_{}_dropout'.format(i), rate=dropout_rate)(pmaxp)

                    maxp = set_or_get_maxPool(name='curr_down_block_{}_maxp'.format(i))(conv)
                    maxp = set_or_get_dp(name='curr_down_block_{}_dropout'.format(i), rate=dropout_rate)(maxp)


                    encoder_layers['curr_down_block_{}_maxp'.format(i)] = maxp
                    encoder_layers['prev_down_block_{}_maxp'.format(i)] = pmaxp

            return encoder_layers

        encoder_outputs = buildEncoder_with_prev(input_img_prev, input_img_curr, block_conv, block_channels)
        decoder_output = buildDecoder_with_prev(encoder_outputs, block_conv, block_channels, connected=connected)
        unet_output = output_layer(decoder_output)
        model = Model(inputs=[input_img_prev, input_img_curr], outputs=unet_output)
    model_summary(model, model_dest)

    return model
    pass


# if __name__ == '__main__':
#     filters(3)
