import numpy as np
from keras.layers.convolutional import Conv2D, Conv2DTranspose
from keras.layers import BatchNormalization, MaxPooling2D, Dropout
from util.data_parser import *
from PIL import Image
import sys
def crnn_gen_shuffle(x_set, batch_size, args, n):
    if n == 2:
        case_list = x_set.copy()
        np.random.shuffle(case_list)
        x_set = create_crnn_gen_file_list(case_list, args.training_path, args,n=n)
        steps = int(np.floor(len(x_set) / float(batch_size)))
        while True:
            for i in range(steps):
                batch_x = x_set[i * batch_size:(i + 1) * batch_size]
                batch_X_0, batch_X_1, batch_Y, batch_Y_right = [], [], [], []
                # print(batch_x)
                for idx in range(len(batch_x)):
                    tmp_x, tmp_y, tmp_hist_list = create_small_input_array(batch_x[idx], args)
                    tmp_x = kw_preprocessing(np.array(tmp_x), args)
                    if not args.reverse:
                        batch_X_0.append(np.array(tmp_x[0]))
                        batch_X_1.append(np.array(tmp_x[1]))
                        batch_Y.append(np.array(tmp_y[1]))
                    else:
                        batch_X_0.append(np.array(tmp_x[1]))
                        batch_X_1.append(np.array(tmp_x[0]))
                        batch_Y.create_small_input_array(np.array(tmp_y[0]))
                # if np.sum(batch_Y)==0:
                #     yield [np.array(batch_X_0), np.array(batch_X_1)], np.array(batch_Y)
                yield [np.array(batch_X_0), np.array(batch_X_1)], np.array(batch_Y)

    elif n == 3:
        case_list = x_set.copy()
        np.random.shuffle(case_list)
        x_set = create_crnn_gen_file_list(case_list, args.training_path, args,n=n)
        steps = int(np.floor(len(x_set) / float(batch_size)))

        def create_small_input3_array(list_of_img_path, args):
            train_list, target_list = list(), list()
            for img_path in list_of_img_path:
                tmp_X, tmp_y, _ = load_one_data(img_path, img_path.replace("OR", "GT"), args)
                
                if args.add_feature != None:
                    feature = scipy.misc.imread(img_path.replace("OR", args.add_feature),
                        flatten=False, mode='L').reshape(args.H, args.W,1).astype('float32')/255
                    tmp_X = np.dstack((tmp_X, feature))
                    tmp_X = np.array(tmp_X)

                train_list.append(tmp_X);target_list.append(tmp_y)           
            return train_list, target_list

        while True:
            using_batch = []
            for i in range(steps):
                using_batch.append(x_set[i * batch_size:(i + 1) * batch_size])
            np.random.shuffle(using_batch)

            for batch_x in using_batch:

                batch_X_0, batch_X_1, batch_X_2, batch_Y = [], [], [], []
                for idx in range(len(batch_x)):
                    tmp_x, tmp_y = create_small_input3_array(batch_x[idx], args)
                    batch_X_0.append(np.array(tmp_x[0]))
                    batch_X_1.append(np.array(tmp_x[1]))
                    batch_X_2.append(np.array(tmp_x[2]))
                    batch_Y.append(np.array(tmp_y[1]))
                    
                # if np.sum(batch_Y)==0:
                #     yield [np.array(batch_X_0), np.array(batch_X_1), np.array(batch_X_2)], np.array(batch_Y)
                #     yield [np.array(batch_X_0), np.array(batch_X_1), np.array(batch_X_2)], np.array(batch_Y)                                        
                yield [np.array(batch_X_0), np.array(batch_X_1), np.array(batch_X_2)], np.array(batch_Y)
            
    else:
        print("still support n = 2 or 3")


def crnn_gen(x_set, batch_size, args, n):
    steps = int(np.floor(len(x_set) / float(batch_size)))
    if n == 2:
        while True:
            for i in range(steps):
                batch_x = x_set[i * batch_size:(i + 1) * batch_size]
                batch_X_0, batch_X_1, batch_Y = [], [], []
                pair = []
                for idx in range(len(batch_x)):
                    tmp_x, tmp_y, tmp_hist_list = create_small_input_array(batch_x[idx], args)
                    tmp_x = kw_preprocessing(np.array(tmp_x), args)
                    # yield [np.array([tmp_x[0]]), np.array([tmp_x[1]])] , np.array([tmp_y[0]])#[np.array([tmp_y[0]]), np.array([tmp_y[1]])]
                    batch_X_0.append(np.array(tmp_x[0]))
                    batch_X_1.append(np.array(tmp_x[1]))
                    # pair.append(np.array[tmp_x])
                    batch_Y.append(np.array(tmp_y[1]))
                yield [np.array(batch_X_0), np.array(batch_X_1)], np.array(batch_Y)
    elif n == 3:
        while True:
            for i in range(steps):
                batch_x = x_set[i * batch_size:(i + 1) * batch_size]
                for idx in range(len(batch_x)):
                    tmp_x, tmp_y, tmp_hist_list = create_small_input_array(batch_x[idx], args)
                    tmp_x = kw_preprocessing(np.array(tmp_x), args)
                    yield [np.array([tmp_x[0]]), np.array([tmp_x[1]]), np.array([tmp_x[2]])], np.array([tmp_y[1]])
    else:
        print("still support n = 2 or 3")

def large_dataset_gen(x_set, batch_size, args):
    steps = int(np.floor(len(x_set) / float(batch_size)))
    while True:
        for i in range(steps):
            batch_x = x_set[i * batch_size:(i + 1) * batch_size]
            X, Y = [], []
            for idx in range(len(batch_x)):
                tmp_x, tmp_y, tmp_hist_list = create_small_input_array([batch_x[idx]], args)
                tmp_x = kw_preprocessing(np.array(tmp_x), args)
                X.append(tmp_x[0]);
                Y.append(np.array(tmp_y[0]))
            yield np.array(X), np.array(Y)
        np.random.shuffle(x_set)
        

def create_caselist(args):
    df = pd.read_csv(args.index)
    # case_list = os.listdir(args.training_path)
    # num_case = len(case_list)
    # split_num = [int(np.round(num_case*.6)),int(np.round(num_case*.8))] # train:valid:test = 6:2:2
    train = df['train'].dropna().tolist()
    valid = df['validation'].dropna().tolist()
    test  = df['test'].dropna().tolist()
    
    return train, valid, test

def create_gen_file_list(case_list, case_path_root):
    out_x = []
    for case in case_list:
        img_list = create_img_path_list(case_path_root + case)
        out_x += img_list
    return out_x

def create_crnn_gen_file_list(case_list, case_path_root, args,  n=2):
    out_x = []
    for case in case_list:
        img_list = create_img_path_list(case_path_root + case)
        out_x += [img_list[i:i + n] for i in range(0, len(img_list) - n + 1)]
    return out_x



