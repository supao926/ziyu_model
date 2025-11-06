import argparse, sys, os, time, ast, distutils.util, time
from util.build_graph import *
from util.train import *
from util.data_parser import *
from util.evaluate import *
from util.argument_parser import *
from util.crnn_util import *
from util.customized_fit import *
import pandas as pd
import matplotlib.image as mpimg
import sys, gc

if __name__ == '__main__':
    args = arg_parser()
    config = K.tf.ConfigProto()
    config.gpu_options.allow_growth = True
    session = K.tf.Session(config=config)
    # gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=0.333)
    np.random.seed(19950304)
    # Start : create model
    description = '-'*32+'FCN {}graph {}build'+'-'*32
    if args.train:
        # Create Model Architecture
        if args.crnn: # Ziyu's Model
            channels = 1 if args.add_feature == None else 2
            print("Input channels is ",channels)
            print(description.format("with Consecutive NN cell", ""))
            model = concurrent_fcn_graph(args.blocks,
                              args.block_conv,
                              args.block_channels,
                              args.dropout_rate,
                              (args.H, args.W),
                              channels,args.model_dest,
                              n=args.consecutive,
                              connected=args.connected)
        elif args.Unet:
            channels = 1 if args.add_feature == None else 2           
            model = U_net(channels, args)
        else: # Ansen's Model
            channels = check_channel(args)
            if args.using_filter:
                if args.using_input_hist:
                    print(description.format("with non-trainable ", "with frequency map input"))
                else:
                    print(description.format("with non-trainable ", ""))
                model = customized_num_filter_graph(args.blocks,
                                                    args.block_conv,
                                                    args.block_channels,
                                                    args.dropout_rate,
                                                    (args.H, args.W),
                                                    channels,
                                                    args.model_dest,
                                                    args.num_nontrainable_conv)
            elif args.num_gaussian_filter_block > 0:
                if args.using_input_hist:
                    print(description.format("with trainable gaussian ", "with frequency map input"))
                else:
                    print(description.format("with trainable gaussian ", ""))
                model = gaussian_filter_graph(args.blocks,
                                              args.block_conv,
                                              args.block_channels,
                                              args.dropout_rate,
                                              (args.H, args.W),
                                              channels,
                                              args.model_dest,
                                              args.num_gaussian_filter_block,
                                              args.trainable_gaussian_kernel_shape,
                                              args.conv_activation,
                                              args.output_activation)
            else:
                if args.using_input_hist:
                    print(description.format("","with frequency map input "))
                else:
                    print(description.format("", ""))
                model = fcn_graph(args.blocks,
                                  args.block_conv,
                                  args.block_channels,
                                  args.dropout_rate,
                                  (args.H, args.W),
                                  channels,args.model_dest)

        print('-'*32+'input channels:',channels,''+'-'*32)
        #　Define training method
        if args.large_dataset:
            if args.crnn:
                args.loss = "weightedCDL"
            print("Using Loss:", loss_arg(args.loss)[0])
            call_backs = create_callbacksForBatch(args.model_dest, all_use='loss')
            bs = args.batch_size
            train_case, valid_case, test_case = create_caselist(args)
            model.compile(loss=loss_arg(args.loss, args)[1], optimizer='adam')
            
            if args.crnn:
                n = args.consecutive
                train_filename_x = create_crnn_gen_file_list(train_case, args.training_path, args, n=n)
                valid_filename_x = create_crnn_gen_file_list(valid_case, args.training_path, args, n=n)
                training_generator = crnn_gen_shuffle(train_case, bs, args, n)
                validation_generator = crnn_gen_shuffle(valid_case, bs, args, n)
            else:
                train_case, valid_case, test_case = create_caselist(args)
                train_filename_x = create_gen_file_list(train_case, args.training_path)
                valid_filename_x = create_gen_file_list(valid_case, args.training_path)
                training_generator = large_dataset_gen(train_filename_x, bs, args)
                validation_generator = large_dataset_gen(valid_filename_x, bs, args)


            history = model.fit_generator(generator=training_generator,
                    validation_data=validation_generator,
                    steps_per_epoch=len(train_filename_x)//bs,
                    validation_steps=len(valid_filename_x)//bs, epochs=args.epochs, verbose=1,
                    callbacks=call_backs)
            save_history(history, args.model_dest+'/history.npy')
            with open(args.model_dest+"/time.txt","w+") as f:
                f.write(str(call_backs[-1].times))

        else: # small data set can using fit
            num_train, num_valid, num_test = args.num_train, args.num_valid, args.num_test
            X, y, hist_list = load_data(training_path=args.training_path,
                                        target_path=args.target_path,
                                        index_path=args.index,
                                        input_shape=(args.H, args.W),
                                        input_hist=args.calculate_hist,
                                        shuffle=False,
                                        nbins=256,
                                        blur=args.blur,
                                        blur_kernel_shape=args.blur_kernel_shape,
                                        sigma=args.sigma)

            if args.calculate_hist:
                hist_list_train = hist_list[: num_train]
                hist_list_val = hist_list[num_train : num_valid]
                hist_list_test = hist_list[num_valid : num_test]
            else:
                hist_list_train = hist_list_val = hist_list_test = None
            print('Original data :\n X shape:{} Y shape:'.format(X.shape, y.shape))

            if  args.using_input_hist and args.gradient_preprocess and args.blur:
                X_grad = gradient_input(X[:, :, :, 0:2].reshape(len(X),
                                                             X.shape[1],
                                                             X.shape[2],
                                                             2),
                                        ksize=5,grad_type=args.grad_type)
                X = np.concatenate([X_grad,X[:, :, :, 2].reshape(len(X),
                                                             X.shape[1],
                                                             X.shape[2],
                                                             1)], axis=-1)
                del X_grad
                print("Adding Hist, gradient_preprocess and blur to new channel")
                print('X shape:{} Y shape:'.format(X.shape, y.shape))
            elif args.gradient_preprocess and args.blur:
                X = gradient_input(X, ksize=5, grad_type=args.grad_type)
                print("Adding gradient_preprocess and blur to new channel")
                print('X shape:{} Y shape:'.format(X.shape, y.shape))
            else:
                pass

            X_train, y_train = X[ : num_train], y[ : num_train]
            X_val, y_val = X[num_train : num_valid], y[num_train : num_valid]
            X_test, y_test = X[num_valid : num_test], y[num_valid : num_test]
            fit_training(X_train, y_train, X_val, y_val, model, args)


    if args.evaluate:
        if args.large_dataset or args.crnn or args.second_stage:
            if args.crnn:
                args.loss = "weightedCDL"
            num_train, num_valid, num_test = args.num_train, args.num_valid, args.num_test
            o_act = args.output_activation
            print(loss_arg(args.loss)[0])
            model = load_model(
                args.model_dest+'/model_'+args.model_select+'.h5',
                {
                    loss_arg("DL")[0]:loss_arg("DL")[1],
                    loss_arg("cDL")[0]:loss_arg(args.loss, args)[1],
                    loss_arg("cDL3")[0]:loss_arg(args.loss, args)[1],
                    loss_arg(args.loss)[0]:loss_arg(args.loss, args)[1],
                    
                    customized_activation(o_act)[0]:customized_activation(o_act)[1],
                    'binary_accuracy':binary_accuracy,
                    'om':om,
                    'tf':tf,
                    'Gaussian_filter':Gaussian_filter,
                    'Gradient_filter':Gradient_filter
                })
            
            prediction = evaluateAllData(model, args)

        else: # here is ansen's model evaluate
            num_train, num_valid, num_test = args.num_train, args.num_valid, args.num_test
            X, y, hist_list = load_data(training_path=args.training_path,
                                        target_path=args.target_path,
                                        index_path=args.index,
                                        input_shape=(args.H, args.W),
                                        input_hist=args.calculate_hist,
                                        shuffle=False,
                                        nbins=256,
                                        blur=args.blur,
                                        blur_kernel_shape=args.blur_kernel_shape,
                                        sigma=args.sigma)

            if args.calculate_hist:
                hist_list_train = hist_list[: num_train]
                hist_list_val = hist_list[num_train : num_valid]
                hist_list_test = hist_list[num_valid : num_test]
            else:
                hist_list_train = hist_list_val = hist_list_test = None
            print('Original data :\n X shape:{} Y shape:'.format(X.shape, y.shape))

            if  args.using_input_hist and args.gradient_preprocess and args.blur:
                X_grad = gradient_input(X[:, :, :, 0:2].reshape(len(X),
                                                             X.shape[1],
                                                             X.shape[2],
                                                             2),
                                        ksize=5,grad_type=args.grad_type)
                X = np.concatenate([X_grad,X[:, :, :, 2].reshape(len(X),
                                                             X.shape[1],
                                                             X.shape[2],
                                                             1)], axis=-1)
                del X_grad
                print("Adding Hist, gradient_preprocess and blur to new channel")
                print('X shape:{} Y shape:'.format(X.shape, y.shape))
            elif args.gradient_preprocess and args.blur:
                X = gradient_input(X, ksize=5, grad_type=args.grad_type)
                print("Adding gradient_preprocess and blur to new channel")
                print('X shape:{} Y shape:'.format(X.shape, y.shape))
            else:
                pass

            X_train, y_train = X[ : num_train], y[ : num_train]
            X_val, y_val = X[num_train : num_valid], y[num_train : num_valid]
            X_test, y_test = X[num_valid : num_test], y[num_valid : num_test]



            original_X = load_data(training_path=args.training_path,
                                   target_path=args.target_path,
                                   index_path=args.index,
                                   input_shape=(args.H, args.W),
                                   input_hist=args.calculate_hist,
                                   shuffle=False,
                                   nbins=256,
                                   blur=args.blur,
                                   blur_kernel_shape=args.blur_kernel_shape,
                                   sigma=args.sigma)[0][:, :, :, 0]

            original_X_train = original_X[:num_train]
            original_X_val = original_X[num_train:num_valid]
            original_X_test = original_X[num_valid:num_test]
            prediction = pred(X=X_train, y=y_train,
                                pred_dest=args.pred_dest+'/train/grid',
                                model_dest=args.model_dest,
                                select_type=args.model_select,
                                plot=args.plot,
                                shape=(args.H, args.W),
                                loss=args.loss,
                                hist_list=hist_list_train,
                                original_X=original_X_train,
                                conv_activation=args.conv_activation,
                                output_activation=args.output_activation)
            tmp = pred(X=X_val, y=y_val,
                                pred_dest=args.pred_dest+'/validation/grid',
                                model_dest=args.model_dest,
                                select_type=args.model_select,
                                plot=args.plot,
                                shape=(args.H, args.W),
                                loss=args.loss,
                                hist_list=hist_list_val,
                                original_X=original_X_val,
                                conv_activation=args.conv_activation,
                                output_activation=args.output_activation)
            prediction = np.concatenate([prediction, tmp], axis=1)
            tmp = pred(X=X_test, y=y_test,
                                pred_dest=args.pred_dest+'/test/grid',
                                model_dest=args.model_dest,
                                select_type=args.model_select,
                                plot=args.plot,
                                shape=(args.H, args.W),
                                loss=args.loss,
                                hist_list=hist_list_test,
                                original_X=original_X_test,
                                conv_activation=args.conv_activation,
                                output_activation=args.output_activation)
            prediction = np.concatenate([prediction, tmp],axis=1)
        
        df = pd.DataFrame(prediction)
        df.to_csv(args.pred_dest+'/Performance_' + args.model_select+'.csv')
        df = df.values
        idx = df.shape[1] // 3
        df_train = pd.DataFrame(np.concatenate([[df[0][:idx]], [df[1][:idx]]]))
        df_valid = pd.DataFrame(np.concatenate([[df[0][idx:idx*2]], [df[1][idx:idx*2]]]))
        df_test = pd.DataFrame(np.concatenate([[df[0][idx*2:idx*3]], [df[1][idx*2:idx*3]]]))
        df = pd.concat([df_train, df_valid, df_test])
        tmp = df.values
        res1, res2, res3 = [], [], []
        for avg1, std1, avg2, std2, avg3, std3 in zip(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5]):
            res1.append("{:0<6}\n({:0<7})".format(np.round(avg1, 4), np.round(std1, 5)))
            res2.append("{:0<6}\n({:0<7})".format(np.round(avg2, 4), np.round(std2, 5)))
            res3.append("{:0<6}\n({:0<7})".format(np.round(avg3, 4), np.round(std3, 5)))
        df_column_name = args.column_name
        result = pd.DataFrame(np.array([res1, res2, res3]), columns=df.columns, index=["Training", "Validation", "Testing"])
        result.to_excel(args.pred_dest+"/DataSetResult.xlsx")
