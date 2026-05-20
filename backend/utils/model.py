import torch.nn as nn
from torchvision import models

'''
  File name: model.py

'''
# 这段代码定义了一个用于人群计数的深度学习模型 -- CSRNet。CSRNet 是
# Crowd Scene Counting Network 的简称，
# 是一种基于卷积神经网络的用于人群计数的模型。
# 这个模型主要包含两部分，前端的特征提取部分和后端的密度图生成部分。
# 前端的特征提取部分使用了 VGG16 网络的前几层，用于从原始输入图像中提取特征。
# 如果在训练模式下，这部分的层的权重会从预训练的 VGG16 模型中加载。
# 后端的密度图生成部分是一堆卷积和激活层的序列，用于将前端提取的特征转化为密度图。
# make_layers 函数用于根据给定的配置生成一系列的层，可以选择是否使用批标准化和空洞卷积。
# 空洞卷积可以在不增加计算复杂度的情况下增加感受野。
# _initialize_weights 方法用于初始化模型的权重，
# 如果是卷积层则权重使用均值为0标准差为0.01的正态分布来初始化，如果有偏置则偏置初始化为0；
# 如果是批标准化层，则权重初始化为1，偏置初始化为0。
# 这个模型的最终输出是一个和输入图像同样大小的密度图。在处理人群计数问题时，
# 模型的目标是使得密度图的和尽可能接近于真实的人数。
# 将密度图的和计算出来就是对应于输入图像的人群数量的预测值。
# 如果你要查看模型的结构，可以运行最后的 main 函数。
class CSRNet(nn.Module):

    def __init__(self, training=True):
        super().__init__()

        # Define layer configuration
        # M stands for MaxPooling2D
        self.frontend_feats = [
            64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
        self.backend_feats = [512, 512, 512, 256, 128, 64]

        # Define block of layers
        self.frontend = make_layers(self.frontend_feats)
        self.backend = make_layers(
            self.backend_feats, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        # Load weights for training phase
        if training:
            vgg16 = models.vgg16(pretrained=True)
            self._initialize_weights()

            # Fetch part of pretrained model
            vgg16_dict = vgg16.state_dict()
            fronted_dict = self.frontend.state_dict()
            transfer_dict = {}

            for name, weights in vgg16_dict.items():
                common_op = '.'.join(name.split('.')[1:])
                if common_op in fronted_dict.keys() and 'features' in name:
                    transfer_dict[common_op] = weights

            # Transfer weights
            self.frontend.load_state_dict(transfer_dict)

            # Check transfer was indeed achieved
            # for name, weights in transfer_dict.items():
            #     assert torch.all(torch.eq(vgg16_dict['features.' + name], weights))

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def make_layers(config, in_channels=3, batch_norm=False, dilation=False, dropout=False):
    d_rate = 2 if dilation else 1
    layers = []

    for filters in config:
        if filters == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            continue

        conv2d = nn.Conv2d(in_channels, filters,
                           kernel_size=3, padding=d_rate, dilation=d_rate)
        if batch_norm:
            layers += [conv2d, nn.BatchNorm2d(filters), nn.ReLU(inplace=True)]
        else:
            layers += [conv2d, nn.ReLU(inplace=True)]

        if dropout:
            layers += [nn.Dropout2d(0.5)]

        in_channels = filters
    return nn.Sequential(*layers)


if __name__ == '__main__':
    model = CSRNet(training=False)
    print(model)
