import argparse, sys, os, time, ast, distutils.util
import matplotlib.image as mpimg
def arg_parser():
    parser = argparse.ArgumentParser()
    #--environment setting--
    parser.add_argument("-gpu",
                        default='0',type=str,
                        help="Using which GPU device \
    Check infomation of your GPU by \
    >> from tensorflow.python.client import device_lib \
    >> print(device_lib.list_local_devices()) \
    ")
    #---model structure---
    parser.add_argument("-blocks",
                        default='5',type=int,
                        help="Number of down sampling layers")
    parser.add_argument("-block_conv",
                        default='3',type=int,
                        help="Number of convolution layers in block")
    parser.add_argument("-block_channels",
                        default='[4,8,16,32,64]',type=str,
                        help="Number of convolution layers in block")
    parser.add_argument("-dropout_rate",
                        default='0',type=float,
                        help="Drop out rate between each down sampling blocks")
    parser.add_argument("-conv_activation",
                        default='relu',
                        help="Activation of convolution layer")
    parser.add_argument("-output_activation",
                        default='sigmoid',
                        help="Activation of output convolution layer")
    parser.add_argument("-crnn",
                        default=False, type=distutils.util.strtobool,
                        help="model with concurrent NN")
    parser.add_argument("-Unet",
                        default=False, type=distutils.util.strtobool,
                        help="Using U-net model")
    parser.add_argument("-large_dataset",
                        default=False, type=distutils.util.strtobool,
                        help="Using for training large dataset")
    parser.add_argument("-normalization",
                        default=False, type=distutils.util.strtobool,
                        help="Using for data normalization")
    parser.add_argument("-connected",
                        default=1, type=int,
                        help="Connected crnn block from the smallest block")
    parser.add_argument("-consecutive",
                        default=2, type=int,
                        help="Number of image for consecutive model")
    parser.add_argument("-reverse",
                        default=False, type=distutils.util.strtobool,
                        help="Reverse image for 2 consecutive model input")
    parser.add_argument("-transfer",
                        default=None, type=str,
                        help="Second stage model")
    parser.add_argument("-add_feature",
                        default=None, type=str,
                        help="Adding feature to second stage model")
    

    # parser.add_argument("-input_shape",
    #                     default='512', type=int,
    #                     help="Input image width and height")
    parser.add_argument("-channels",
                        default='1', type=int,
                        help="Number of input channels")
    parser.add_argument("-num_nontrainable_conv",
                        default='0', type=int,
                        help="Number of non-trainable convolution layers")
    parser.add_argument("-num_gaussian_filter_block",
                        default='0', type=int,
                        help="Number of trainable gaussian filters layers")
    parser.add_argument("-trainable_gaussian_kernel_shape",
                        default='7', type=int,
                        help="blur kernel size")
    parser.add_argument("-using_filter",
                        default=False, type=distutils.util.strtobool,
                        help="Using non-trainable filters")

    #---training arguement
    parser.add_argument("-epochs",
                        default='100', type=int,
                        help="Number of training epochs")
    parser.add_argument("-batch_size",
                        default='10', type=int,
                        help="Number of training batch size")
    parser.add_argument("-loss",
                        default='DL', type=str,
                        help="loss function: CE,DL,SS,WDL,WSS,WCE")
    parser.add_argument("-model_select",
                        default='loss', type=str,
                        help="model selection: loss,om")
    parser.add_argument("-continue_train",
                        default=False, type=distutils.util.strtobool,
                        help="Using for latested model to train")
    parser.add_argument("-loss_ratio",
                        default=2, type=float,
                        help="The ratio for consecutive image model.")
                        

    #---data parser---
    parser.add_argument("-using_data",
                        default=None,
                        help="Directory name contained forder of \
                        training_path and target_path")
    parser.add_argument("-model_dest",
                        default='./model',
                        help="Directory path to model")
    parser.add_argument("-pred_dest",
                        default=None,
                        help="Directory path to prediction")
    parser.add_argument("-training_path",
                        default='./data/all/training',
                        help="Directory path to training data")
    parser.add_argument("-target_path",
                        default='./data/all/train_target',
                        help="Directory path to target")
    parser.add_argument("-index",
                        default='./data/CT/all_index.csv',
                        help="Directory path to data shuffle index")
    parser.add_argument("-num_train",
                        default=None,
                        help="Setting num. of training data in using data")
    parser.add_argument("-num_valid",
                        default=None,
                        help="Setting num. of validation data in using data")
    parser.add_argument("-num_test",
                        default=None,
                        help="Setting num. of testing data in using data")
    parser.add_argument("-column_name",
                        default="['Acc','DL','OM','TP','FP','Spec', 'Sens', 'FPR', 'Dice_ratio', 'WithoutLiver']", type=str,
                        help="Column name for evaluating index")
    

    #---preprocess---
    parser.add_argument("-blur",
                        default=False, type=distutils.util.strtobool,
                        help="Using gaussian filter input")
    parser.add_argument("-blur_kernel_shape",default='5', type=int,
                        help="blur kernel size")
    parser.add_argument("-sigma",
                        default='[1,2,3]', type=str,
                        help="gaussian sigma")
    parser.add_argument("-using_input_hist",
                        default=False, type=distutils.util.strtobool,
                        help="Frequency map as input channels")
    parser.add_argument("-calculate_hist",
                        default=False, type=distutils.util.strtobool,
                        help="Calculate histogram")
    parser.add_argument("-gradient_preprocess",
                        default=False, type=distutils.util.strtobool,
                        help="Using as gradient detector as preprocess")
    parser.add_argument("-input_with_blur_hist",
                        default=False, type=distutils.util.strtobool,
                        help="gradient and blur")
    parser.add_argument("-grad_type",
                        default='0', type=int,
                        help=
                        "type0: gradient calculated from original image , output original image + ori_grad ; 3 channels \
                         type1: gradient calculated from blurred image , output original image + blur + blur_grad ; 4 channels \
                         type2: gradient calculated from blurred image and original image  , output original image + ori_grad + blur + blur_grad ; 6 channels")

    #---evaluation---
    parser.add_argument("-plot",
                        default=False, type=distutils.util.strtobool,
                        help="Evaluation plot")

    #---purpose---
    parser.add_argument("-train",
                        default=False,type=distutils.util.strtobool,
                        help="Train network")
    parser.add_argument("-evaluate",
                        default=False,type=distutils.util.strtobool,
                        help="Evaluate performance")


    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    # from tensorflow.python.client import device_lib;print(device_lib.list_local_devices())
    # fool proof
    # if args.num_train == None:
    #     print("You need to set num of training data. e.g. -num_train 100")
    # if args.num_valid == None:
    #     print("You need to set num of validation data. e.g. -num_valid 100")
    # if args.num_test == None:
    #     print("You need to set num of testing data. e.g. -num_test 100")


    # common using
    if args.using_data != None:
        args.training_path = "./data/{}/all/training".format(args.using_data)
        args.target_path = "./data/{}/all/train_target".format(args.using_data)
        args.index = "./data/{}/all_index.csv".format(args.using_data)
    else:
        pass # 這邊要增加 try catch of No such file

    if args.evaluate == True and args.pred_dest == None:
        args.pred_dest = args.model_dest + "/prediction"
    
    if args.using_data == "CT":
        args.num_train = 150
        args.num_valid = args.num_train + 30
        args.num_test = args.num_valid + 35

    if args.using_data == "US":
        args.num_train = 700
        args.num_valid = args.num_train + 200
        args.num_test = args.num_valid + 218

    if args.using_data == "wholeliver":
        args.training_path = "./data/wholeliver/OR/"
        args.target_path = "./data/wholeliver/GT/"
        args.index = "None"

    if args.using_data == "left":
        args.training_path = "./data/Left/OR/"
        args.target_path = "./data/Left/GT/"
        args.index = "None"

    if args.using_data == "right":
        args.training_path = "./data/Right/OR/"
        args.target_path = "./data/Right/GT/"
        args.index = "None"


    args.block_channels = ast.literal_eval(args.block_channels)
    args.sigma = ast.literal_eval(args.sigma)
    args.column_name = ast.literal_eval(args.column_name)
    args.blocks = len(args.block_channels)
    # print(os.path.exists(args.training_path+"/1.png"))
    if args.large_dataset or args.crnn or args.add_feature:
        caseList = os.listdir(args.training_path)
        casePath = os.path.join(args.training_path, caseList[0])
        imgList = [file for file in os.listdir(casePath) if file.endswith('.png')]
        using_shape = mpimg.imread(os.path.join(casePath, os.listdir(casePath)[0]))
        
    else:
        using_shape = mpimg.imread(args.training_path+"/1.png")
    using_shape = str(using_shape.shape[0:2])
    H = int(using_shape[1:-1].split(",")[0])
    W = int(using_shape[1:-1].split(",")[1])

    # for arg in vars(args):
    #     print (arg,":", getattr(args, arg))
    args.H, args.W = H, W

    # print("+"*50,"\n")

    # create using folder
    if not os.path.exists(args.model_dest):
        os.makedirs(args.model_dest)
    
    if args.large_dataset:
        if args.pred_dest != None and not os.path.exists(args.pred_dest + '/test/'):
            for i in ["train","test","validation"]:
                os.makedirs("{}/{}".format(args.pred_dest,i))
            
    else:
        if args.pred_dest != None and not os.path.exists(args.pred_dest + '/test/grid/input'):
            for i in ["train","test","validation"]:
                for j in ["input","prediction","target"]:
                    os.makedirs("{}/{}/grid/{}".format(args.pred_dest,i,j))

    if args.using_input_hist:
        args.calculate_hist = True

    return args
