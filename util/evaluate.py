import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.misc
import tensorflow as tf
from keras import backend as K
from keras.models import load_model
from os import path, makedirs
from PIL import Image
from os.path import join, splitext
from util.loss import *
from util.activation import *
from util.data_parser import load_one_data, gradient_input
from util.layers.dynamic_gaussian import Gaussian_filter
from util.layers.trainable_gradient import Gradient_filter
from util.crnn_util import *
plt.style.use('ggplot')
np.set_printoptions(threshold=np.inf)

def eval_intersection(pred, gt):
    return np.sum(pred * gt)

def eval_sumPred(pred, gt):
    return np.sum(pred)

def eval_sumGT(pred, gt):
    return np.sum(gt)

def eval_TNandFP(pred, gt):
    return np.sum(np.abs(1-gt))

def eval_TN(pred, gt):
    return np.sum(np.abs(1-pred)*np.abs(1-gt))

# def eval_error_rate(pred, gt):
#     if np.sum(gt) == 0:
#         return np.nan
#     else:
#         return np.mean(pred==gt)

def eval_sensitivity(pred, gt):
    if np.sum(gt) == 0:
        return np.nan
    else:
        inter = np.sum(pred * gt)
        return inter/np.sum(gt)

def eval_specifisity(pred, gt):
    if np.sum(gt) == 0:
        return np.nan
    else:
        TNandFP = np.sum(np.abs(1-gt))
        TN = np.sum(np.abs(1-pred)*np.abs(1-gt))
        return TN/TNandFP

def eval_fp_ansen(pred, gt):
    if np.sum(gt) == 0:
        return np.nan
    else:
        return (np.sum(pred)/np.sum(gt))-eval_sensitivity(pred, gt)

# def eval_falsePositiveRatio(pred, gt):
#     if np.sum(gt) == 0:
#         return np.nan
#     else:
#         return 1 - eval_specifisity(pred, gt)

# def eval_diceLoss(pred, gt):
#     if np.sum(gt) == 0:
#         return np.nan
#     else:
#         inter = np.sum(pred * gt)
#         dl = 1-(inter/np.sum(pred+gt))
#         dl -= (np.sum((1-pred)*(1-gt)))/np.sum(2-pred-gt)
#         return dl

# def eval_diceRatio(pred, gt):
#     if np.sum(gt) == 0:
#         return np.nan
#     else:
#         inter = np.sum(pred * gt)
#         return 2*inter/(np.sum(pred) + np.sum(gt))

def eval_IoU(pred, gt):
    if np.sum(gt) == 0:
        return np.nan
    else:
        inter = np.sum(pred * gt)
        return inter/(np.sum(pred) + np.sum(gt) - inter)

# def eval_WithoutLiver(pred, gt):
#     #TP = np.sum(np.logical_and(pred == 1, gt == 1))
#     TN = np.sum(np.logical_and(pred == 0, gt == 0))
#     FP = np.sum(np.logical_and(pred == 1, gt == 0))
#     FN = np.sum(np.logical_and(pred == 0, gt == 1))
#     NPV = TN / (TN + FN)
#     spec = TN / (TN + FP)
#     return 2*spec*NPV/(NPV+spec)

def plot_result(img, y, pred):
    H, W = img.shape[0], img.shape[1]
    fig, ax = plt.subplots(2, 2,figsize=(24,14))
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    gt = y*(np.array([255]*(H*W)).reshape(H,W,1))
    ms = pred*(np.array([255]*(H*W)).reshape(H,W,1))
    zero = np.array([0]*(H*W)).reshape(H,W,1)
    light_blue = pred*np.array([150]*(H*W)).reshape(H,W,1)
    gt = np.concatenate([gt,zero,zero],-1)
    ms = np.concatenate([zero,light_blue,ms],-1)
    ax[0,0].imshow(img.reshape(H,W),'gray')
    ax[0,0].set_title('Input image', fontsize=20);ax[0,0].axis('off')
    ax[0,1].imshow(gt/255)
    ax[0,1].set_title('Target(GT)', fontsize=20);ax[0,1].axis('off')
    ax[1,0].imshow((gt+ms)/255)
    ax[1,0].set_title('Overlap', fontsize=20);ax[1,0].axis('off')
    ax[1,1].imshow(ms/255)
    ax[1,1].set_title('Prediction(MS)', fontsize=20);ax[1,1].axis('off')
    return fig

def plot_adding_title(fig, title):
    fig.suptitle(title, fontsize=30)
    return fig

def save_plot_result(fig, img, y, pred, index, pred_dest):
    fig.savefig(pred_dest + '/' + str(index + 1)+'.png')
    plt.close(fig)
    H, W = img.shape[0], img.shape[1]
    scipy.misc.imsave(pred_dest + '/input/' + str(index + 1) + '.png',
                        img.reshape(H,W))
    scipy.misc.imsave(pred_dest + '/target/' + str(index + 1) + '.png',
                        y.reshape(H,W))
    scipy.misc.imsave(pred_dest + '/prediction/' + str(index + 1)+'.png',
                        pred.reshape(H,W))

def check_and_create_folder(folder_path):
    if not path.exists(folder_path):
        makedirs(folder_path)
    pass

# def save_plot_case_result(fig, img, y, pred, pred_dest,file_name):
def save_plot_case_result(img, y, pred, pred_dest,file_name):
    # fig.savefig(pred_dest+"/"+file_name)
    check_and_create_folder(pred_dest+ '/input/')
    check_and_create_folder(pred_dest+ '/target/')
    check_and_create_folder(pred_dest+ '/prediction/')
    # plt.close(fig)
    H, W = img.shape[0], img.shape[1]
    scipy.misc.imsave(pred_dest+ '/input/'+file_name,img.reshape(H,W))
    scipy.misc.imsave(pred_dest+ '/target/'+file_name,y.reshape(H,W))
    scipy.misc.imsave(pred_dest+ '/prediction/'+file_name,pred.reshape(H,W))
    

def pred(X, y, pred_dest, model_dest, select_type, plot,
         shape, loss, hist_list, original_X,
         conv_activation, output_activation):
    model = load_model(model_dest+'/model_'+select_type+'.h5',
                        {
                            loss_arg(loss)[0]:loss_arg(loss)[1],
                            customized_activation(output_activation)[0]:customized_activation(output_activation)[1],
                            'binary_accuracy':binary_accuracy,
                            'om':om,
                            'tf':tf,
                            'Gaussian_filter':Gaussian_filter,
                            'Gradient_filter':Gradient_filter
                        })
    pred = model.predict(X, batch_size=10, verbose=1)
    # np.save(pred_dest+'/prediction.npy', pred)
    # print("Predict data shape",pred.shape)
    err, Dice_ratio, Spec, Sens = list(), list(), list(), list()
    OM, TP, FP, FPR = list(), list(), list(), list()
    size, pred_size, DL = list(), list(), list()
    axis_x = np.linspace(0, 255,256)
    H, W = shape[0], shape[1]
    for i in range(len(X)):
        pred[i]=np.round(pred[i])

        if plot:
            fig = plot_result(original_X[i], y[i], pred[i])

        inter = np.sum(pred[i]*y[i])
        error_rate = np.mean(pred[i]==y[i])
        sens = inter/np.sum(y[i])
        fp = (np.sum(pred[i])/np.sum(y[i]))-sens
        fpr = (np.sum(pred[i])-inter)/(y[i].shape[0]*y[i].shape[1]-(np.sum(pred[i]) + np.sum(y[i]) - inter))
        dr = 2*inter/(np.sum(pred[i]) + np.sum(y[i]))
        omm = inter/(np.sum(pred[i]) + np.sum(y[i]) - inter)
        spec = np.sum(np.abs(1-pred[i])*np.abs(1-y[i]))/np.sum(np.abs(1-y[i]))
        dl = 1-(inter/np.sum(pred[i]+y[i]))
        dl -= (np.sum((1-pred[i])*(1-y[i])))/np.sum(2-pred[i]-y[i])
        if np.sum(y[i]) != 0:
            DL.append(dl)
            Dice_ratio.append(dr)
            OM.append(omm)
            TP.append(sens)
            FP.append(fp)
            FPR.append(fpr)
            Spec.append(spec)
            Sens.append(sens)
            err.append(error_rate)
            size.append(np.sum(y[i]))
            pred_size.append(np.sum(pred[i]))

        if plot:
            fig = plot_adding_title(fig,
                        'Index:' + str(i + 1) +\
                        ' DL:' + str(round(dl,2)) +\
                        ' OM: ' + str(round(omm,2)) +\
                        ' TP:' + str(round(sens,2)) +\
                        ' FP:' + str(round(fp,2)) +\
                        ' Spec:' + str(round(spec,2)) +\
                        ' MS/GT:' + str(round(np.sum(pred[i])/np.sum(y[i]),2)))
            save_plot_result(fig, original_X[i], y[i], pred[i], i, pred_dest)

    print('-'*18,model_dest,'-'*18)
    print(av_st(err))
    print('DL:{}\nDice ratio:{}\nOverlap metric:{}\nTP:{}\nFP:{}\nSpec:{}'\
            .format(av_st(DL), av_st(Dice_ratio), av_st(OM),
                     av_st(TP), av_st(FP), av_st(Spec)))
    # print('-'*18,model_dest,'-'*18)
    # print("error : ", av_st(err))
    # print('DL:{}\nDice ratio:{}\nOverlap metric:{}\nTP:{}\nFP:{}\nSpec:{}'\
    #         .format(av_st(DL), av_st(Dice_ratio), av_st(OM),
    #                  av_st(TP), av_st(FP), av_st(Spec)))
    # om_per = percentile_list(OM)
    # y_per = percentile_list(y)
    # print('OM:',om_per[0], om_per[1], om_per[2], om_per[3], om_per[4])
    # print('y:', np.mean(np.mean(np.array(y),axis=(1,2))),
    #             np.std(np.mean(np.array(y),axis=(1,2))),
    #             y_per[0], y_per[1], y_per[2], y_per[3], y_per[4])
    print('OM:', np.percentile(np.array(OM), 0, axis=0),
                 np.percentile(np.array(OM), 25, axis=0),
                 np.percentile(np.array(OM), 50, axis=0),
                 np.percentile(np.array(OM), 75, axis=0),
                 np.percentile(np.array(OM), 100, axis=0))
    print('y:', np.mean(np.mean(np.array(y),axis=(1,2))),
                np.std(np.mean(np.array(y),axis=(1,2))),
                np.percentile(np.mean(np.array(y),axis=(1,2)), 0, axis=0),
                np.percentile(np.mean(np.array(y),axis=(1,2)), 25, axis=0),
                np.percentile(np.mean(np.array(y),axis=(1,2)), 50, axis=0),
                np.percentile(np.mean(np.array(y),axis=(1,2)), 75, axis=0),
                np.percentile(np.mean(np.array(y),axis=(1,2)), 100, axis=0))
    print('------------R square-----------')
    print('----------',(np.corrcoef(size, pred_size)[0,1])**2,'----------')
    if np.all(hist_list!=None):
        d = {
                'OM' : np.array(OM),
                'TP' : np.array(TP),
                'FP' : np.array(FP),
                'FPR' : np.array(FPR),
                'SPEC' : np.array(Spec),
                'DL' : np.array(DL),
                'FPR' : np.array(FPR),
                'ACC' : np.array(err),
                'size' : np.array(size),
                'DR' : np.array(Dice_ratio)
            }
        df1 = pd.DataFrame.from_dict(d)
        df2 = pd.DataFrame(np.array(hist_list))
        df = pd.concat([df1,df2],axis=1)
        df.to_csv(pred_dest+'/sample_performance.csv', index=False)

    return np.array([
        [av_st(err, 0), av_st(DL, 0), av_st(OM, 0),
         av_st(TP, 0), av_st(FP, 0),  av_st(Spec, 0), av_st(Sens, 0), av_st(FPR, 0), av_st(Dice_ratio, 0)],
        [av_st(err, 1), av_st(DL, 1), av_st(OM, 1),
         av_st(TP, 1), av_st(FP, 1),  av_st(Spec, 1), av_st(Sens, 1), av_st(FPR, 1), av_st(Dice_ratio, 1)]
        ])

def batch_eval(model, pred_dest, file_list, gt_volume, args):
    X, y  = [],[]
    if args.crnn and not args.add_feature != None:
        target_list = [i.replace("OR","GT") for i in file_list]
        for file_name in target_list:
            tmp_x, tmp_y, _ = load_one_data(file_name.replace("GT","OR"),file_name,args)
            X.append(tmp_x);y.append(tmp_y)
    elif args.add_feature != None:
        for file_name in file_list:
            tmp_X, tmp_y, tmp_hist_list = load_one_data(file_name,file_name.replace("OR","GT"),args)
            feature = scipy.misc.imread(file_name.replace("OR", args.add_feature),
                flatten=False, mode='L').reshape(args.H, args.W,1).astype('float32')/255
            tmp_X = np.dstack((tmp_X, feature))
            tmp_X = np.array(tmp_X)
            X.append(tmp_X);y.append(tmp_y)
            
    else:
        for file_name in file_list:
            tmp_X, tmp_y, _ = load_one_data(file_name,file_name.replace("OR","GT"),args)
            X.append(tmp_X);y.append(tmp_y)
    X = np.array(X);y = np.array(y);
    original_X = X[...,0]

    n = args.consecutive
    if args.crnn:
        a = np.asarray(X)
        if args.consecutive == 3:
            if a.shape[0] == 1:
                b = a; c = a
            else:
                b = np.insert(a[1:], -1, np.array(a[-1]), 0)
                c = np.insert(b[1:], -1, np.array(a[-1]), 0)
            pred = model.predict([a,b,c], batch_size=10, verbose=0)
        elif args.consecutive == 2:
            b = a if a.shape[0] == 1 else np.insert(a[1:], -1, np.array(a[-1]), 0)
            pred = model.predict([a,b], batch_size=10, verbose=0)
        else:
            print("Consecutive model only support 2 or 3")
            sys.exit()
    else:
        pred = model.predict(X, batch_size=10, verbose=0)
    pred_size = []
    # err, DL, OM, TP, FP, Spec, FPR, Dice_ratio, withoutLiver
    # f_list = [eval_error_rate, eval_diceLoss, eval_IoU, eval_sensitivity, eval_fp_ansen, 
    #         eval_specifisity, eval_falsePositiveRatio, eval_diceRatio, eval_WithoutLiver]
    f_list = [eval_sumGT, eval_sumPred, eval_intersection]
    eval_buf = [[] for i in range(len(f_list))]
    case_folder = path.basename(path.dirname(file_list[0]))
    evaluate_len = len(X)

    for i in range(evaluate_len):
        pred[i]=np.round(pred[i])
        gt_area = np.sum(y[i])
        pred_size.append(np.sum(pred[i]))
        if gt_area != 0:
            for buf, f in zip(eval_buf, f_list):
                # buf.append(f(pred[i], y[i])*(gt_area/gt_volume[0]))
                # OM, TP, FP : 2/(0+1-2), 2/0, (1-2)/0
                buf.append(f(pred[i], y[i]))
        else:
            for buf in eval_buf:
                buf.append(np.nan)
        
        # args.plot = False
        if args.plot:
            # fig = plot_result(original_X[i], y[i], pred[i])
            file_name = path.basename(file_list[i])
            save_folder = pred_dest+"/"+case_folder

            if not path.exists(save_folder):
                makedirs(save_folder)
            # if gt_area != 0:
            #     fig.suptitle(
            #     ' OM: ' + str(round(eval_buf[2][-1]*(gt_volume[0]/gt_area),2)) +\
            #     ' TP:'  + str(round(eval_buf[3][-1]*(gt_volume[0]/gt_area),2)) +\
            #     ' FP:'  + str(round(eval_buf[4][-1]*(gt_volume[0]/gt_area),2)) +\
            #     ' Spec:'+ str(round(eval_buf[5][-1]*(gt_volume[0]/gt_area),2))
            #     , fontsize=30)
            save_plot_case_result(original_X[i], y[i], pred[i], save_folder,file_name)
    return eval_buf, pred



def get_sum(img_list, return_max_slice=True):
    pixel_sum = 0
    max_slice_area, max_slice_path = 0, None
    for im in img_list:
        img = Image.open(im)
        tmp = np.array(img)/255
        if len(np.shape(tmp)) != 2:
            tmp = tmp[...,0]
        pixel_sum += np.sum(tmp)
        # print(im, np.sum(tmp), max_slice_area)
        if np.sum(tmp)>=max_slice_area:
            max_slice_area = np.sum(tmp)
            max_slice_path = im
        img.close()
    return pixel_sum, max_slice_area#, max_slice_path

def evaluate_case_list(model, case_list, pred_dest, args):
    num_eval_index = 3
    total_eval = []
    for case in case_list:
        # if case == "V88700":
        #     continue
        case_result = [[],[]] # mean, std
        pred = []
        img_list = create_img_path_list(args.training_path + case)
        print("predict case : {}({} slices) using:".format(case, len(img_list)), end=" ")
        start = time.time()
        n = args.batch_size # decide each train need how much image i.e. chunks
        gt_w_volume, gt_max_slice = get_sum([i.replace("OR", "GT")for i in img_list])
        pred_w_volume = 0
        img_list = [img_list[i:i + n] for i in range(0, len(img_list), n)]

        tmp = [[] for i in range(num_eval_index)]
        for batch_list in img_list:
            tmp_eval, b_pred = batch_eval(model, pred_dest, batch_list, [gt_w_volume, gt_max_slice], args)
            # pred_w_volume += b_p_size
            for i in b_pred:
                pred.append(i)
            for i in range(np.shape(tmp_eval)[0]):
                tmp[i] += tmp_eval[i]
        tmp = np.array(tmp)
        tmp = np.nansum(tmp, axis=1)
        # OM, TP, FP : 2/(0+1-2), 2/0, (1-2)/0
        threeDimResult = []
        threeDimResult.append(tmp[2]/(tmp[0]+tmp[1]-tmp[2]))
        threeDimResult.append(tmp[2]/tmp[0])
        threeDimResult.append((tmp[1]-tmp[2])/tmp[0])
        tmp = threeDimResult
        pixel_change =  [np.sum(np.abs(i)) for i in np.diff(pred, axis=0)]
        pred_w_volume = np.sum(pred)
        volume_ratio = gt_w_volume/pred_w_volume
        # print(gt_w_volume, pred_w_volume)
        for i in tmp:# case result
            case_result[0].append(np.nansum(i))
            # case_result[1].append(np.nanstd(i))
            case_result[1].append(np.nansum(i))
        conti = np.sum(pixel_change)/(2*gt_max_slice)
        # print(conti, conti*volume_ratio, gt_max_slice)
        case_result[0].append(conti)
        case_result[0].append(volume_ratio)
        case_result[1].append(conti)
        case_result[1].append(volume_ratio)
        total_eval.append(case_result)
        # show case result
        # print(np.array2string(total_eval, formatter={'float_kind':'{0:.3f}'.format}))
        end = time.time()
        print(np.round(end - start,2), "sec")
     
    total_eval = np.array(total_eval)
    return total_eval 

def recordEvaluateResult(model, caseSet, writer, sheet_name, args, showCaseResult=False):
    # eval_cols = ["err", "DL", "OM", "TP", "FP", "Spec", "FPR",
    #             "Dice_ratio", "withoutLiver", "CI", "CI_vol"]
    eval_cols = ["OM", "TP", "FP", "CI", "CI_vol"]                
    caseEval = []
    pred_dest = args.pred_dest + '/' + sheet_name
    print("starting predict {} data".format(sheet_name))
    start = time.time()
    totalEval = evaluate_case_list(model, caseSet, pred_dest, args)
    end = time.time()
    with open(args.model_dest+"/time.txt","a+") as f:
        f.write("\nEvaluation {} case, ploting is {}: {} sec".format(sheet_name, args.plot, end - start))
    caseEval = np.nanmean(totalEval, axis=0)
    
    for i in range(len(caseEval[-1])):
        caseEval[-1, i] = np.std(totalEval[:,-1,i])    
    caseResult = pd.DataFrame(totalEval[:,0,:], index=caseSet, columns=eval_cols)
    caseResult.to_excel(writer, sheet_name=sheet_name)
    if showCaseResult:
        print("{:>10s}{:>10s}{:>10s}{:>10s}".format("Case","OM", "TP", "FP"))
        for i in range(len(totalEval)):
            print('{:>10s}{:>10.4f}{:>10.4f}{:>10.4f}'.format(caseSet[i],
                    totalEval[i][0, 0], totalEval[i][0, 1], totalEval[i][0, 2]))
    return caseEval

def evaluateAllData(model, args):
    train_case, valid_case, test_case = create_caselist(args)
    # test_case.remove("V88700")
    writer = pd.ExcelWriter(args.pred_dest+"/case_result.xlsx")
    train_eval = recordEvaluateResult(model, train_case, writer, "train", args)
    valid_eval = recordEvaluateResult(model, valid_case, writer, "validation", args)
    test_eval = recordEvaluateResult(model, test_case,  writer, "test", args, True)
    writer.save()
    return np.concatenate([train_eval, valid_eval, test_eval], axis=1)