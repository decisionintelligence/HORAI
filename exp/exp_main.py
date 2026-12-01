from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from horai.modeling_horai import HORAIForPrediction
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric
from einops import rearrange

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler 

import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')

class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_path = self.args.model_path
        model = HORAIForPrediction.from_pretrained(model_path)

        # # 冻结所有参数
        # for param in model.parameters():
        #     param.requires_grad = False
        #
        #
        # # 对Decoder解冻
        # for param in model.ts_dec_layers.parameters():
        #     param.requires_grad = True
        #
        #
        # # 单独解冻预测头
        # for param in model.forecast_head.parameters():
        #     param.requires_grad = True

        # ##解冻embedding
        # if hasattr(model, 'embed_layer'):
        #     for param in model.embed_layer.parameters():
        #         param.requires_grad = True

        # # 添加参数量统计
        # embed_params = sum(p.numel() for p in self.text_embedding_layer.parameters())
        # print(f"Text embedding layer parameters: {embed_params:,} ({(embed_params / 1e6):.1f}M)")

        # 添加参数量统计
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型总参数量: {total_params:,} | 可训练参数量: {trainable_params:,}")

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    # def vali(self, vali_data, vali_loader, criterion):
    #     self.model.eval()
    #     trues = []
    #     preds = []
    #     with torch.no_grad():
    #         for i, (batch_x, batch_y, text, image) in enumerate(vali_loader):
    #             batch_x = batch_x.float().to(self.device)
    #             # batch_y = batch_y.float().to(self.device)
    #             text = text.to(self.device)
    #             image = image.to(self.device)
    #
    #             n_vars = batch_x.shape[-1]
    #             batch_x = rearrange(batch_x, "b l c -> (b c) l")
    #
    #             _, output = self.model.generate(inputs=batch_x, text_inputs=text, image_inputs=image, max_output_length=self.args.pred_len,
    #                                                  inference_token_len=self.args.inference_token_len)
    #
    #             ###output舍弃最后一个token， batch_x 舍弃第一个token
    #             batch_x = batch_x[:, self.args.inference_token_len:]
    #             output = output[:, :-self.args.inference_token_len]
    #
    #             preds.append(output.detach().cpu().numpy())
    #             trues.append(batch_x.detach().cpu().numpy())
    #         preds = np.concatenate(preds, axis=0)
    #         trues = np.concatenate(trues, axis=0)
    #         mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
    #     self.model.train()
    #     return mse, mae


    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()
        trues = []
        preds = []
        with torch.no_grad():
            for i, (batch_x, batch_y, text, image) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                text = text.to(self.device)
                image = image.to(self.device)

                ##计算需要生成的轮次
                num_steps = self.args.pred_len // self.args.inference_token_len
                dis = self.args.pred_len - num_steps * self.args.inference_token_len
                if dis != 0:
                    num_steps += 1
                pred_y = []

                n_vars = batch_x.shape[-1]
                input = rearrange(batch_x, "b l c -> (b c) l")

                # print("----------------")
                # print(num_steps)

                for i in range(num_steps):
                    _, current_output = self.model.generate(inputs=input, text_inputs=text, image_inputs=image,
                                                            max_output_length=self.args.pred_len,
                                                            inference_token_len=self.args.inference_token_len)
                    ##取最后一个token长度
                    pred_y.append(current_output[:, -self.args.inference_token_len:])

                    input = torch.cat([input, current_output[:, -self.args.inference_token_len:]], dim=1)

                output = torch.cat(pred_y, dim=1)
                ##向前取预测长度
                output = output[:, :self.args.pred_len]
                output = rearrange(output, "(b c) l -> b l c", c=n_vars)

                preds.append(output.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())

            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)


            # for i, (batch_x, batch_y, text, image) in enumerate(vali_loader):
            #     batch_x = batch_x.float().to(self.device)
            #     # batch_y = batch_y.float().to(self.device)
            #     text = text.to(self.device)
            #     image = image.to(self.device)
            #
            #     n_vars = batch_x.shape[-1]
            #     batch_x = rearrange(batch_x, "b l c -> (b c) l")
            #
            #     _, output = self.model.generate(inputs=batch_x, text_inputs=text, image_inputs=image, max_output_length=self.args.pred_len,
            #                                          inference_token_len=self.args.inference_token_len)
            #
            #     ###output舍弃最后一个token， batch_x 舍弃第一个token
            #     batch_x = batch_x[:, self.args.inference_token_len:]
            #     output = output[:, :-self.args.inference_token_len]
            #
            #     preds.append(output.detach().cpu().numpy())
            #     trues.append(batch_x.detach().cpu().numpy())
            # preds = np.concatenate(preds, axis=0)
            # trues = np.concatenate(trues, axis=0)
            # mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        self.model.train()
        return mse, mae


    def train(self, setting):
        train_data, train_loader = self._get_data(flag='fewshot')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            # epoch_time = time.time()
            for i, (batch_x, batch_y, text, image) in enumerate(
                    train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                text = text.to(self.device)
                image = image.to(self.device)
                n_vars = batch_x.shape[-1]
                batch_x = rearrange(batch_x, "b l c -> (b c) l")
                batch_y = rearrange(batch_y, "b l c -> (b c) l")

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.train_task == 'finetune':
                            outputs = self.model(input_ids=batch_x, labels=batch_y, text_input_ids=text, pixel_values=image, max_output_length=self.args.pred_len,
                                                         inference_token_len=self.args.inference_token_len, task='Forecast')
                            loss = outputs.loss
                            train_loss.append(loss.item())
                        elif self.args.train_task == "pretrain":
                            outputs = self.model(input_ids=batch_x, labels=batch_x, text_input_ids=text,
                                                 pixel_values=image, max_output_length=self.args.pred_len,
                                                 inference_token_len=self.args.inference_token_len, task='Forecast')
                            loss = outputs.loss
                            train_loss.append(loss.item())
                else:
                    if self.args.train_task == 'finetune':
                        outputs = self.model(input_ids=batch_x, labels=batch_y, text_input_ids=text, pixel_values=image,max_output_length=self.args.pred_len,
                                                     inference_token_len=self.args.inference_token_len, task='Forecast')
                        loss = outputs.loss
                        train_loss.append(loss.item())
                    elif self.args.train_task == 'pretrain':
                        outputs = self.model(input_ids=batch_x, labels=batch_x, text_input_ids=text,
                                             pixel_values=image, max_output_length=self.args.pred_len,
                                             inference_token_len=self.args.inference_token_len, task='Forecast')
                        loss = outputs.loss
                        train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            # print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss, _ = self.vali(vali_data, vali_loader, criterion)
            test_mse, test_mae = self.vali(test_data, test_loader, criterion)
            self.model.train()

            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test MSE: {4:.7f} Test MAE: {5:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_mse, test_mae))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, None, epoch + 1, self.args)


        self.model.load_state_dict(early_stopping.ckpt)

        return self.model



    def test(self, setting):

        test_data, test_loader = self._get_data(flag='test')

        preds = []
        trues = []
        self.model.eval()
        counts=0
        start_time = time.time()
        for j, (batch_x, batch_y, text, image) in enumerate(test_loader):
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)
            text = text.to(self.device)
            image = image.to(self.device)

            ##计算需要生成的轮次
            num_steps = self.args.pred_len // self.args.inference_token_len
            dis = self.args.pred_len - num_steps * self.args.inference_token_len
            if dis != 0:
                num_steps += 1
            pred_y = []


            n_vars = batch_x.shape[-1]
            input = rearrange(batch_x, "b l c -> (b c) l")



            for i in range(num_steps):
                _, current_output = self.model.generate(inputs=input, text_inputs=text, image_inputs=image, max_output_length=self.args.pred_len,
                                                     inference_token_len=self.args.inference_token_len)
                ##取最后一个token长度
                pred_y.append(current_output[:, -self.args.inference_token_len:])

                input = torch.cat([input, current_output[:, -self.args.inference_token_len:]], dim=1)

            output = torch.cat(pred_y, dim=1)
            ##向前取预测长度
            output = output[:, :self.args.pred_len]
            output = rearrange(output, "(b c) l -> b l c", c=n_vars)

            preds.append(output.detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())
            counts = j

            # if j == 20:
        # end_time = time.time()
        # all_time = end_time-start_time
        # print('time:{}'.format(all_time/counts))




        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        # 创建存储目录
        save_path = os.path.join("./test_results/"+self.args.data+str(self.args.pred_len)+"/")
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 保存预测结果和真实值
        np.save(os.path.join(save_path, "preds.npy"), preds)
        np.save(os.path.join(save_path, "trues.npy"), trues)

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('mse:{}, mae:{}, rmse:{}'.format(mse, mae, rmse))
