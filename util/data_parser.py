import numpy as np
import pandas as pd
import scipy.misc
import os, cv2, random, time
import matplotlib.pyplot as plt

def create_small_input_array(list_of_img_path, args):
    """
    list_of_img_path: list of training image and corresponding target image path
		e.g. ["train_im_1_OR.png","train_im_2_OR.png",]
	"""
    train_list, target_list, hist_list = list(), list(), list()
    for img_path in list_of_img_path:
        tmp_X, tmp_y, tmp_hist_list = load_one_data(img_path,
                                                    img_path.replace("OR", "GT"), args)
        if args.add_feature != None:
            feature = scipy.misc.imread(img_path.replace("OR", args.add_feature),
                flatten=False, mode='L').reshape(args.H,args.W,1).astype('float32')/255
            tmp_X = np.dstack((tmp_X, feature))
            tmp_X = np.array(tmp_X)
        train_list.append(tmp_X);target_list.append(tmp_y)
        if tmp_hist_list != None:
            hist_list.append(tmp_hist_list)
    return train_list, target_list, hist_list

# def create_GT_input_array(list_of_img_path, args):
#     target_list = list()
#     H, W = args.H, args.W
#     for img_path in list_of_img_path:
#         tmp_y = scipy.misc.imread(img_path.replace("wholeliver", "Right"), flatten=False, mode='L').reshape(H,W,1).astype('float32')/255
#         tmp_y = np.array(tmp_y)
#         target_list.append(tmp_y)
#     return target_list

def create_img_path_list(root_path):
    img_list = os.listdir(root_path)
    img_list = sorted(img_list, key=lambda x: int(os.path.splitext(x)[0][1:]))
    return [root_path+"/"+i for i in img_list]

def kw_preprocessing(X, args, detail=False):
    if  args.using_input_hist and args.gradient_preprocess and args.blur:
        X_grad = gradient_input(X[:,:,:,0:2].reshape(
            len(X), X.shape[1], X.shape[2], 2),
                                ksize=5,grad_type=args.grad_type)
        X = np.concatenate([X_grad,X[:,:,:,2].reshape(
            len(X), X.shape[1], X.shape[2], 1)], axis=-1)
        del X_grad

        if detail:
            print("Adding Hist, gradient_preprocess and blur to new channel")
            print('Input shape:{} :'.format(X.shape))
    elif args.gradient_preprocess and args.blur:
        X = gradient_input(X,ksize=5,grad_type=args.grad_type)
        if detail:
            print("Adding gradient_preprocess and blur to new channel")
            print('Input shape:{} :'.format(X.shape))
    else:
        pass
    return X


def load_one_data(training_path, target_path, args):
    H, W = args.H, args.W
    sigma = args.sigma
    nbins = 256
    blur = args.blur
    bin_range = np.linspace(0, 255, nbins)
    input_hist = args.calculate_hist
    blur_kernel_shape = args.blur_kernel_shape
    blur_kernel_size = (blur_kernel_shape,blur_kernel_shape)

    img =  scipy.misc.imread(training_path,
            flatten=False, mode='L').reshape(H,W,1).astype('float32')
    target =  scipy.misc.imread(target_path,
            flatten=False, mode='L').reshape(H,W,1).astype('float32')/255
    if input_hist:
        hist = cv2.calcHist([img],[0],None,[nbins],[0,256])
        hist_norm = hist.ravel()/np.sum(hist)
        hist_map = np.zeros(img.shape)
        for i in [x for x in range(nbins)][1:]:
            if i==nbins-1:
                hist_map[img>=bin_range[i]]=hist_norm[i]
            else:
                hist_map[np.logical_and(img>=bin_range[i],img<bin_range[i+1])]=hist_norm[i]
        hist_map = (hist_map-np.min(hist_map))/(np.max(hist_map)-np.min(hist_map))

    if blur:
        img_filter_list = list()
        img_filter_list.append(((img-np.min(img))/(np.max(img)-np.min(img))).reshape(H,W))
        for s in sigma:
            tmp = cv2.GaussianBlur(img.reshape(H,W),blur_kernel_size, s)
            tmp = (tmp-np.min(tmp))/(np.max(tmp)-np.min(tmp))
            img_filter_list.append(tmp)
        img_filter_list = np.transpose(np.array(img_filter_list),[1,2,0])
        img = img_filter_list
    else:
        img = (img-np.min(img))/(np.max(img)-np.min(img))
    X, y = np.array(img), np.array(target)

    if input_hist:
        hist_norm = np.array(hist_norm)
        hist_map = np.array(hist_map)
        X = np.concatenate([X,hist_map],axis=-1)
        return X.astype('float32'), y, hist_norm
    return X.astype('float32'), y , None


def load_data(training_path,target_path,index_path,input_shape,input_hist,
            shuffle,nbins,blur,blur_kernel_shape,sigma):
    H, W = input_shape[0], input_shape[1]
    start_time = time.time()
    img_list, target_list = list(), list()
    hist_map_list, hist_list = list(), list()
    training_files = os.listdir(training_path)
    target_files = os.listdir(training_path)
    bin_range = np.linspace(0, 255, nbins)

    sigma = sigma
    blur_kernel_size = (blur_kernel_shape,blur_kernel_shape)

    if len(training_files)==len(target_files):
        num = len(training_files)
    else: return

    for i in range(num):
        img =  scipy.misc.imread(training_path+'/'+str(i+1)+'.png',
                flatten=False, mode='L').reshape(H,W,1).astype('float32')
        target =  scipy.misc.imread(target_path+'/'+str(i+1)+'.png',
                flatten=False, mode='L').reshape(H,W,1).astype('float32')/255

        if input_hist:
            hist = cv2.calcHist([img],[0],None,[nbins],[0,256])
            hist_norm = hist.ravel()/np.sum(hist)
            hist_map = np.zeros(img.shape)
            hist_list.append(hist_norm)
            for i in [x for x in range(nbins)][1:]:
                if i==nbins-1:
                    hist_map[img>=bin_range[i]]=hist_norm[i]
                else:
                    hist_map[np.logical_and(img>=bin_range[i],img<bin_range[i+1])]=hist_norm[i]
            hist_map = (hist_map-np.min(hist_map))/(np.max(hist_map)-np.min(hist_map))
            hist_map_list.append(hist_map)
        if blur:
            img_filter_list = list()
            img_filter_list.append(((img-np.min(img))/(np.max(img)-np.min(img))).reshape(H,W))
            for s in sigma:
                tmp = cv2.GaussianBlur(img.reshape(H,W),blur_kernel_size, s)
                tmp = (tmp-np.min(tmp))/(np.max(tmp)-np.min(tmp))
                img_filter_list.append(tmp)
            img_filter_list = np.transpose(np.array(img_filter_list),[1,2,0])
            img_list.append(img_filter_list)
        else:
            img = (img-np.min(img))/(np.max(img)-np.min(img))
            img_list.append(img)
        target_list.append(target)

    img_list, target_list = np.array(img_list), np.array(target_list)

    index = [x for x in range(num)]
    if shuffle:
        random.shuffle(index)
        pd.DataFrame(index).to_csv('./data/all_index.csv')
    else:
        index = pd.read_csv(index_path,sep=',',
                        names =['x','y']).as_matrix()[1:,1].astype('int')
        # index = sorted(index)

    X = np.array(img_list)[index]
    y = np.array(target_list)[index]
    if input_hist:
        hist_list = np.array(hist_list)[index]
        hist_map_list = np.array(hist_map_list)[index]
        X = np.concatenate([X,hist_map_list],axis=-1)
        return X.astype('float32'),y,hist_list
    print("--- %s seconds ---" % (time.time() - start_time))
    return X.astype('float32'), y , None

def gradient_input(X,ksize=5,grad_type=0):
    shape = X.shape
    output_list = list()
    # print(shape)
    # gradient channel : sobel & laplacian
    if grad_type == 0:
        # gradient calculated from original image and output original image + ori_grad ; 3 channels
        channel_list = [0]
    elif grad_type == 1:
        # gradient calculated from blurred image and output original image + blur + blur_grad ; 4 channels
         channel_list = [1]
    else:
        # gradient calculated from blurred image and original image  , output original image + ori_grad + blur + blur_grad ; 6 channels
        channel_list = [0,1]

    for x in X:
        for i in channel_list:
            laplacian = cv2.Laplacian(x[:,:,i],cv2.CV_32F,ksize = ksize)
            laplacian = ((laplacian-np.min(laplacian))/(np.max(laplacian)-np.min(laplacian))).reshape(shape[1],shape[2],1)
            sobelx = cv2.Sobel(x[:,:,i],cv2.CV_32F,1,0,ksize=ksize)
            sobely = cv2.Sobel(x[:,:,i],cv2.CV_32F,0,1,ksize=ksize)
            sobel = np.maximum(np.abs(sobelx),np.abs(sobely))
            sobel = ((sobel-np.min(sobel))/(np.max(sobel)-np.min(sobel))).reshape(shape[1],shape[2],1)

            tmp = np.concatenate([sobel,laplacian],axis=-1)
            if len(channel_list)==1:
                grad_channels = tmp
            else:
                if i == 0:
                    grad_channels = tmp
                else:
                    grad_channels = np.concatenate([grad_channels,tmp],axis=-1)


        output_list.append(grad_channels)
    output_list = np.array(output_list).reshape(shape[0],shape[1],shape[2],len(channel_list)*2)


    if grad_type == 0:
        channel_list = [0]
        output_list = np.concatenate([X[:,:,:,0].reshape(shape[0],shape[1],shape[2],1),output_list],axis=-1)
        return output_list
    elif grad_type == 1:
         channel_list = [1]
         output_list = np.concatenate([X,output_list],axis=-1)
         return output_list
    else:
        channel_list = [0,1]
        output_list = np.concatenate([X,output_list],axis=-1)
        return output_list

def check_channel(args, img_path=None):
    if img_path == None:
        X, _, _ = load_one_data(
            args.training_path+"/1.png",
            args.target_path+"/1.png", args)
    else:
        X, _, _ = load_one_data(img_path[0],img_path[1], args)

    if  args.using_input_hist and args.gradient_preprocess and args.blur:
        X_grad = gradient_input(X[:,:,:,0:2].reshape(len(X),
                                                     X.shape[1],
                                                     X.shape[2],
                                                     2),
                                ksize=5,grad_type=args.grad_type)
        X = np.concatenate([X_grad,X[:,:,:,2].reshape(len(X),
                                                     X.shape[1],
                                                     X.shape[2],
                                                     1)], axis=-1)
        del X_grad
    elif args.gradient_preprocess and args.blur:
        X = gradient_input(np.array([X]),ksize=5,grad_type=args.grad_type)[0]

    else:
        pass
    return np.array([X]).shape[3]

if __name__ == '__main__':
    X,y,hist = load_data(training_path='../data/all/training',
                        target_path='../data/all/train_target',
                        index_path='../data/all_index.csv',
                        input_shape=[512,512],
                        input_hist=True,
                        shuffle=False,
                        nbins=256,
                        blur=True,
                        blur_kernel_shape=7,
                        sigma=[2])
