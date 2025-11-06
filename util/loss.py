import tensorflow as tf
import keras.backend as K
import numpy as np


def binary_cross_entropy(y_true, y_pred):
    loss = (1-y_true)*K.log(1-y_pred+K.epsilon())+y_true*K.log(y_pred+K.epsilon())
    loss = K.mean(loss, axis=[1,2,3])
    return -K.mean(loss)
    pass

def Dice_loss(y_true,y_pred):
	loss = 1-((K.sum(y_true*y_pred,axis=[1,2])+K.epsilon())/(K.sum(y_true+y_pred,axis=[1,2])+K.epsilon()))-((K.sum((1-y_true)*(1-y_pred),axis=[1,2])+K.epsilon())/(K.sum((2-y_true-y_pred),axis=[1,2])+K.epsilon()))
	loss = K.mean(loss,-1)
	return K.mean(loss)
	pass

def weightedConsecutiveLoss(args):
    def DL(y_true,y_pred):
	    return 1-((K.sum(y_true*y_pred,axis=[1,2])+K.epsilon())/(K.sum(y_true+y_pred,axis=[1,2])+K.epsilon()))-((K.sum((1-y_true)*(1-y_pred),axis=[1,2])+K.epsilon())/(K.sum((2-y_true-y_pred),axis=[1,2])+K.epsilon()))
    def weightedConsecutiveDiceLoss(y_true, y_pred):
        if args.loss_ratio != None and args.loss_ratio != 0:
            if args.consecutive == 2:
                currentRatio = ( args.loss_ratio / ( args.loss_ratio + 1 ) )
                loss_1 = currentRatio * K.mean( DL( y_true, y_pred), 0 )
                anotherRatio = ( 1 / (args.loss_ratio + 1 ) )
                loss_2 = anotherRatio * K.mean( DL( y_true[:-1], y_pred[1:] ), 0 )
                print("Using ratio [prev: curr]=[{:.2f},{:.2f}]".format(anotherRatio, currentRatio) )
                return K.mean(tf.concat([loss_1,loss_2], 0), 0)
            else: # args.consecutive == 3
                currentRatio = ( args.loss_ratio * 2 / ( args.loss_ratio * 2 + 2 ) )
                lossCenter = currentRatio * K.mean( DL( y_true, y_pred), 0 )
                anotherRatio = ( 1 / ( args.loss_ratio * 2 + 2 ) )
                lossLeft  = anotherRatio * K.mean( DL( y_true[:-1], y_pred[1:] ), 0 )
                lossRight = anotherRatio * K.mean( DL( y_true[1:], y_pred[:-1] ), 0 )
                print("Using ratio [prev: curr: next]=[{:.2f},{:.2f},{:.2f}]".format(anotherRatio,
                                                            currentRatio, anotherRatio) )
                res = K.mean(tf.concat([lossLeft, lossCenter, lossRight], 0), 0)
                return res
        elif args.loss_ratio == 0:
            # dynamic weight
            if args.consecutive == 3:
                print("dynamic weight")
                Y = y_true
                Y = K.concatenate([K.expand_dims(Y[0],0), Y, K.expand_dims(Y[-1],0)], axis=0)
                prevCurrDiff = K.sum(K.abs(Y[1:]-Y[:-1]), axis=(1,2,3))
                prevCurrDiffDivideSum = prevCurrDiff / K.sum(Y[:-1], axis=(1,2,3))*120
                prevCurrDiffDivideSum = K.tf.where(K.tf.is_nan(prevCurrDiffDivideSum), K.zeros_like(prevCurrDiffDivideSum), prevCurrDiffDivideSum)
                const = 2
                mask = K.equal(prevCurrDiffDivideSum, K.zeros_like(prevCurrDiffDivideSum)) 
                mask = K.cast(mask, dtype='float32')
                centerWeight = (const - 1) * mask + prevCurrDiffDivideSum
                batchWeight = K.concatenate([K.expand_dims(centerWeight[1:]),
                            K.expand_dims(K.tf.multiply(centerWeight[1:], centerWeight[:-1])),
                            K.expand_dims(centerWeight[:-1])], axis=1)
                denominator = K.sum(batchWeight, axis=1)


                currentRatio = K.expand_dims(K.tf.multiply(centerWeight[1:], centerWeight[:-1])/ denominator)
                currentRatio = K.tf.where(K.tf.is_nan(currentRatio), K.ones_like(currentRatio)/3, currentRatio)
                prevRatio = K.expand_dims(centerWeight[1:] / denominator)
                prevRatio = K.tf.where(K.tf.is_nan(prevRatio), K.ones_like(prevRatio)/3, prevRatio)
                nextRatio = K.expand_dims(centerWeight[:-1] / denominator)
                nextRatio = K.tf.where(K.tf.is_nan(nextRatio), K.ones_like(nextRatio)/3, nextRatio)

                lossCenter = K.mean(currentRatio * DL( Y[1:-1], y_pred), 0 )
                lossLeft  = K.mean(prevRatio * DL( Y[:-2], y_pred ), 0 )
                lossRight = K.mean(nextRatio * DL( Y[2:], y_pred ), 0 )


                res = K.mean(tf.concat([lossLeft, lossCenter, lossRight], 0), 0)
                return res#K.mean(tf.concat([lossLeft, lossCenter, lossRight], 0), 0)
            else:
                print("not for 2")
                # sys.exit()
    weightedConsecutiveDiceLoss.__name__ = "weightedConsecutiveDiceLoss"
    return weightedConsecutiveDiceLoss



# def consecutive_Dice_loss(y_true, y_pred, args):
#     loss = 1-((K.sum(y_true*y_pred,axis=[1,2])+K.epsilon())/(K.sum(y_true+y_pred,axis=[1,2])+K.epsilon()))-((K.sum((1-y_true)*(1-y_pred),axis=[1,2])+K.epsilon())/(K.sum((2-y_true-y_pred),axis=[1,2])+K.epsilon()))
#     loss_1 = 0.75*K.mean(loss,0)
#     # loss_1 = (5/6)*K.mean(loss,0)
#     y_true = y_true[:-1]
#     y_pred = y_pred[1:]
#     loss = 1-((K.sum(y_true*y_pred,axis=[1,2])+K.epsilon())/(K.sum(y_true+y_pred,axis=[1,2])+K.epsilon()))-((K.sum((1-y_true)*(1-y_pred),axis=[1,2])+K.epsilon())/(K.sum((2-y_true-y_pred),axis=[1,2])+K.epsilon()))
#     loss_2 = 0.25*K.mean(loss,0)
#     # loss_2 = (1/6)*K.mean(loss,0)
#     return K.mean(tf.concat([loss_1,loss_2], 0), 0)
#     pass

def consecutive_Dice_loss3(y_true, y_pred):
    loss = 1-((K.sum(y_true*y_pred,axis=[1,2])+K.epsilon())/(K.sum(y_true+y_pred,axis=[1,2])+K.epsilon()))-((K.sum((1-y_true)*(1-y_pred),axis=[1,2])+K.epsilon())/(K.sum((2-y_true-y_pred),axis=[1,2])+K.epsilon()))
    loss_c = (4/6)*K.mean(loss,0)
    # loss_c = (10/12)*K.mean(loss,0)

    loss = 1-((K.sum(y_true[:-1]*y_pred[1:],axis=[1,2])+K.epsilon())/(K.sum(y_true[:-1]+y_pred[1:],axis=[1,2])+K.epsilon()))-((K.sum((1-y_true[:-1])*(1-y_pred[1:]),axis=[1,2])+K.epsilon())/(K.sum((2-y_true[:-1]-y_pred[1:]),axis=[1,2])+K.epsilon()))
    loss_p = (1/6)*K.mean(loss,0)
    # loss_p = (1/12)*K.mean(loss,0)

    loss = 1-((K.sum(y_true[1:]*y_pred[:-1],axis=[1,2])+K.epsilon())/(K.sum(y_true[1:]+y_pred[:-1],axis=[1,2])+K.epsilon()))-((K.sum((1-y_true[1:])*(1-y_pred[:-1]),axis=[1,2])+K.epsilon())/(K.sum((2-y_true[1:]-y_pred[:-1]),axis=[1,2])+K.epsilon()))
    loss_n = (1/6)*K.mean(loss,0)
    # loss_n = (1/12)*K.mean(loss,0)
    return K.mean(tf.concat([loss_p, loss_c, loss_n], 0), 0)
    pass

def Sensitivity_Specificty(y_true, y_pred):
    lambd = 0.5
    loss = lambd*((K.sum(K.pow(y_true-y_pred,2)*y_true,axis=[1,2]))/(K.sum(y_true,axis=[1,2])+K.epsilon()))+(1-lambd)*((K.sum(K.pow(y_true-y_pred,2)*(1-y_true),axis=[1,2]))/(K.sum(1-y_true,axis=[1,2])+K.epsilon()))
    loss = K.mean(loss,-1)
    return K.mean(loss)
    pass

def weighted_CE(y_true, y_pred):
    loss = (1-y_true)*K.log(1-y_pred+K.epsilon())+y_true*K.log(y_pred+K.epsilon())
    loss = -K.mean(loss, axis=[1,2,3])
    overlap_metric = K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    overlap_metric = tf.reciprocal(K.mean(overlap_metric,axis=-1)+K.epsilon())
    overlap_metric = overlap_metric/K.sum(overlap_metric)
    loss = loss*overlap_metric
    return K.sum(loss)
    pass

def weighted_DL(y_true, y_pred):
    loss = 1-((K.sum(y_true*y_pred,axis=[1,2])+K.epsilon())/(K.sum(y_true+y_pred,axis=[1,2])+K.epsilon()))-((K.sum((1-y_true)*(1-y_pred),axis=[1,2])+K.epsilon())/(K.sum((2-y_true-y_pred),axis=[1,2])+K.epsilon()))
    loss = K.mean(loss,-1)
    overlap_metric = K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    overlap_metric = tf.reciprocal(K.mean(overlap_metric,axis=-1)+K.epsilon())
    overlap_metric = overlap_metric/K.sum(overlap_metric)
    loss = loss*overlap_metric
    return K.sum(loss)
    pass

def weighted_SS(y_true, y_pred):
    lambd = 0.5
    loss = lambd*((K.sum(K.pow(y_true-y_pred,2)*y_true,axis=[1,2]))/(K.sum(y_true,axis=[1,2])+K.epsilon()))+(1-lambd)*((K.sum(K.pow(y_true-y_pred,2)*(1-y_true),axis=[1,2]))/(K.sum(1-y_true,axis=[1,2])+K.epsilon()))
    loss = K.mean(loss,-1)
    overlap_metric = K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    overlap_metric = tf.reciprocal(K.mean(overlap_metric,axis=-1)+K.epsilon())
    overlap_metric = overlap_metric/K.sum(overlap_metric)
    loss = loss*overlap_metric
    return K.sum(loss)
    pass

def binary_accuracy(y_true, y_pred):
    return K.mean(K.equal(y_true, K.round(y_pred)), axis=[1,2])
    pass

def om(y_true, y_pred):
    overlap_metric = K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    return K.mean(overlap_metric)
    pass

def dice_score(y_true, y_pred):
    overlap_metric = 2*K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    return K.mean(overlap_metric)

def TP(y_true, y_pred):
    tp = K.sum(y_true*K.round(y_pred),axis=[1,2])/K.sum(y_true,axis=[1,2])
    return K.mean(tp)

def FP(y_true, y_pred):
    fp = (K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))/K.sum(y_true,axis=[1,2])
    return K.mean(fp)
    pass

def FPR(y_true, y_pred):
    numer = K.sum(K.round(y_pred),axis=[1,2]) - K.sum(y_true*K.round(y_pred),axis=[1,2])
    denom = K.sum(K.ones(shape=K.shape(y_true)), axis=[1,2]) - K.sum(y_true,axis=[1,2])
    return K.mean(numer/denom)

def weight(y_true, y_pred):
    overlap_metric = K.sum(y_true*K.round(y_pred),axis=[1,2])/(K.sum(y_true,axis=[1,2])+K.sum(K.round(y_pred),axis=[1,2])-K.sum(y_true*K.round(y_pred),axis=[1,2]))
    overlap_metric = tf.reciprocal(K.mean(overlap_metric,axis=-1)+K.epsilon())
    overlap_metric = overlap_metric/K.sum(overlap_metric)
    return overlap_metric

def loss_arg(loss, args=None):
    if loss == 'CE': return 'binary_cross_entropy', binary_cross_entropy
    if loss == 'DL': return 'Dice_loss', Dice_loss
    if loss == 'mDL': return 'multi_frame_Dice_loss', multi_frame_Dice_loss
    if loss == 'cDL': return 'consecutive_Dice_loss', weightedConsecutiveLoss(args)#consecutive_Dice_loss
    if loss == 'cDL3': return 'consecutive_Dice_loss3', weightedConsecutiveLoss(args)#consecutive_Dice_loss3
    if loss == 'SS': return 'Sensitivity_Specificty', Sensitivity_Specificty
    if loss == 'WCE': return 'weighted_CE', weighted_CE
    if loss == 'WDL': return 'weighted_DL', weighted_DL
    if loss == 'WSS': return 'weighted_SS', weighted_SS
    if loss == 'weightedCDL': return 'weightedConsecutiveDiceLoss', weightedConsecutiveLoss(args)
    return None

def av_st(valueList, using=2):
    if using == 2:
        return np.nanmean(np.array(valueList)),np.nanstd(np.array(valueList))
    elif using == 0:
        return np.nanmean(np.array(valueList))
    elif using == 1:
        return np.nanstd(np.array(valueList))

def percentile_list(value_list):
    return [np.percentile(np.array(value_list), 0, axis=0),
            np.percentile(np.array(value_list), 25, axis=0),
            np.percentile(np.array(value_list), 50, axis=0),
            np.percentile(np.array(value_list), 75, axis=0),
            np.percentile(np.array(value_list), 100, axis=0)]

if __name__ == '__main__':

    y_true = np.array([
    [[[1],[0]],
    [[1],[0]]],
    [[[1],[0]],
    [[1],[0]]]
    ])
    print(y_true.shape)
    y_true = tf.convert_to_tensor(y_true,tf.float32)

    y_pred = np.array([
    [[[1],[1]],
    [[1],[0]]],
    [[[0],[1]],
    [[1],[0]]]
    ])
    print(y_pred.shape)
    y_pred = tf.convert_to_tensor(y_pred,tf.float32)

    with tf.Session() as sess:
        K.set_epsilon(1e-7)
        entropy = binary_cross_entropy(y_true, y_pred)
        DL = Dice_loss(y_true, y_pred)
        SS = Sensitivity_Specificty(y_true, y_pred)

        WCE = weighted_CE(y_true, y_pred)
        WDL = weighted_DL(y_true, y_pred)
        WSS = weighted_SS(y_true, y_pred)

        acc = binary_accuracy(y_true, y_pred)
        omm = om(y_true, y_pred)
        tp = TP(y_true, y_pred)
        fp = FP(y_true, y_pred)

        w = weight(y_true, y_pred)

        print(K.epsilon())
        print('Entropy',entropy.eval())
        print('DL',DL.eval())
        print('SS',SS.eval())
        print('WCE',WCE.eval())
        print('WDL',WDL.eval())
        print('WSS',WSS.eval())
        # print('acc',acc.eval())
        print('omm',omm.eval())
        # print('tp',tp.eval())
        # print('fp',fp.eval())
        print('weight',w.eval())
