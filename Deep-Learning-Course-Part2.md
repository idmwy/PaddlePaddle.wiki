# 卷积神经网络基础
## 计算机视觉的发展历程
1. 生物视觉的起源
2. 人类视觉感知
3. 计算机视觉
   
    (a) Image Classification： 图像分类，用于识别图像中物体的类别（如：bottle、cup、cube）。

    (b) Object Localization： 目标检测，用于检测图像中每个物体的类别，并准确标出它们的位置。

    (c) Semantic Segmentation： 图像语义分割，用于标出图像中每个像素点所属的类别，属于同一类别的像素点用一个颜色标识。

    (d) Instance Segmentation： 实例分割，值得注意的是，（b）中的目标检测任务只需要标注出物体位置，而（d）中的实例分割任务不仅要标注出物体位置，还需要标注出物体的外形轮廓。

4. 早期的图像分类任务
5. 早期的卷积神经网络处理图像

## 卷积神经网络
全连接层的特征提取存在如下两个问题:
1. 输入数据的空间信息被丢失。
2. 模型参数过多，容易发生过拟合。

一个典型的卷积神经网络结构，多层卷积和池化层组合作用在输入图片上，在网络的最后通常会加入一系列全连接层，ReLU激活函数一般加在卷积或者全连接层的输出上，网络中通常还会加入Dropout来防止过拟合。


### 卷积（Convolution）
 *   卷积计算
 *   填充（padding）
 *   步幅（stride）
 *   感受野（Receptive Field）
 *   多输入通道、多输出通道和批量操作
 *   飞桨卷积API介绍
 *   卷积算子应用举例
     1. 案例1——简单的黑白边界检测
     2. 案例2——图像中物体边缘检测
     3. 案例3——图像均值模糊


### 池化（Pooling）

   通常有两种方法，平均池化和最大池化。

### 激活函数
 * Sigmoid函数
 * ReLU 函数


### 批归一化（Batch Normalization）

批归一化方法方法（Batch Normalization，BatchNorm）是由Ioffe和Szegedy于2015年提出的，已被广泛应用在深度学习中，其目的是对神经网络中间层的输出进行标准化处理，使得中间层的输出更加稳定。BatchNorm能够使神经网络中间层的输出变得更加稳定，并有如下三个优点：

  *  使学习快速进行（能够使用较大的学习率）
  *  降低模型对初始值的敏感性
  *  从一定程度上抑制过拟合

1. 计算mini-batch内样本的均值
2. 计算mini-batch内样本的方差
3. 计算标准化之后的输出

预测时使用BatchNorm

### 丢弃法（Dropout）

丢弃法（Dropout）是深度学习中一种常用的抑制过拟合的方法，其做法是在神经网络学习过程中，随机删除一部分神经元。训练时，随机选出一部分神经元，将其输出设置为0，这些神经元将不对外传递信号。
飞桨支持如下两种方法：
* downgrade_in_infer
* upscale_in_train

***

# 作业


## 1 计算卷积中一共有多少次乘法和加法操作

输入数据形状是[10, 3, 224, 224]，卷积核 k<sub>h</sub> = k<sub>w</sub> = 3 ，输出通道数为 64 ，步幅 stride=1 ，填充 p<sub>h</sub> = p<sub>w</sub> = 1。

则完成这样一个卷积，一共需要做多少次乘法和加法操作？

- 提示

先看输出一个像素点需要做多少次乘法和加法操作，然后再计算总共需要的操作次数。

***


首先先看输出一个像素点需要做多少次乘法和加法操作:
因为卷积核大小 k<sub>h</sub> &times; k<sub>w</sub> = 3 &times; 3, 所以乘法操作为 n = 9 次, 而加法操作也为 n = 9 次(包括1次加上偏置项的操作)

当宽和高方向的步幅分别为 s<sub>h</sub> 和s<sub>w</sub> 时，输出特征图尺寸的计算公式是：

<a href="https://www.codecogs.com/eqnedit.php?latex=H_{out}&space;=&space;\frac{H&space;&plus;&space;2p_h&space;-&space;k_h}{s_h}&space;&plus;&space;1" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_{out}&space;=&space;\frac{H&space;&plus;&space;2p_h&space;-&space;k_h}{s_h}&space;&plus;&space;1" title="H_{out} = \frac{H + 2p_h - k_h}{s_h} + 1" /></a>

<a href="https://www.codecogs.com/eqnedit.php?latex=W_{out}&space;=&space;\frac{W&space;&plus;&space;2p_w&space;-&space;k_w}{s_w}&space;&plus;&space;1" target="_blank"><img src="https://latex.codecogs.com/gif.latex?W_{out}&space;=&space;\frac{W&space;&plus;&space;2p_w&space;-&space;k_w}{s_w}&space;&plus;&space;1" title="W_{out} = \frac{W + 2p_w - k_w}{s_w} + 1" /></a>

假设输入图片尺寸是 H &times; W = 224 &times; 224 ，卷积核大小k<sub>h</sub> &times; k<sub>w</sub> = 3 &times; 3，填充 p<sub>h</sub> = p<sub>w</sub> = 1，步幅为 s<sub>h</sub> = s<sub>w</sub> = 1，则输出特征图的尺寸为：

<a href="https://www.codecogs.com/eqnedit.php?latex=H_{out}&space;=&space;\frac{224&space;&plus;&space;2&space;-&space;3}{1}&space;&plus;&space;1&space;=&space;224" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_{out}&space;=&space;\frac{224&space;&plus;&space;2&space;-&space;3}{1}&space;&plus;&space;1&space;=&space;224" title="H_{out} = \frac{224 + 2 - 3}{1} + 1 = 224" /></a>


<a href="https://www.codecogs.com/eqnedit.php?latex=W_{out}&space;=&space;\frac{224&space;&plus;&space;2&space;-&space;3}{1}&space;&plus;&space;1&space;=&space;224" target="_blank"><img src="https://latex.codecogs.com/gif.latex?W_{out}&space;=&space;\frac{224&space;&plus;&space;2&space;-&space;3}{1}&space;&plus;&space;1&space;=&space;224" title="W_{out} = \frac{224 + 2 - 3}{1} + 1 = 224" /></a>

一般来说，卷积操作的输出特征图也会具有多个通道 C<sub>out</sub> ，输出特征图的维度是  N &times; C<sub>out</sub> &times; H<sub>out</sub> &times; W<sub>out</sub>, 这里  N = 10 , C<sub>out</sub> = 64, C<sub>in</sub> = 3, 

乘法: N &times; C<sub>out</sub>  &times; C<sub>in</sub> &times; H<sub>out</sub> &times; W<sub>out</sub> &times; n = 10 &times; 64 &times; 3 &times; 224 &times; 224 &times; 9 = 867,041,280

加法: N &times; C<sub>out</sub>  &times; C<sub>in</sub> &times; H<sub>out</sub> &times; W<sub>out</sub> &times; n = 10 &times; 64 &times; 3 &times; 224 &times; 224 &times; 9 = 867,041,280



## 2 计算网络层的输出数据和参数的形状


网络结构定义如下面的代码所示，输入数据形状是[10, 3, 224, 224]，

请分别计算每一层的输出数据形状，以及各层包含的参数形状



     # 定义 SimpleNet 网络结构
     import paddle
     import paddle.fluid as fluid
     from paddle.fluid.dygraph.nn import Conv2D, Pool2D, Linear

    class SimpleNet(fluid.dygraph.Layer):
        def __init__(self, num_classes=1):
            #super(SimpleNet, self).__init__(name_scope)
            self.conv1 = Conv2D(num_channels=3, num_filters=6, filter_size=5, stride=1, padding=2, act='relu')
            self.pool1 = Pool2D(pool_size=2, pool_stride=2, pool_type='max')
            self.conv2 = Conv2D(num_channels=6, num_filters=16, filter_size=5, stride=1, padding=2, act='relu')
            self.pool2 = Pool2D(pool_size=2, pool_stride=2, pool_type='max')
            self.fc1 = Linear(input_dim=50176, output_dim=64, act='sigmoid')
            self.fc2 = Linear(input_dim=64, output_dim=num_classes)        

        def forward(self, x):
            x = self.conv1(x)
            x = self.pool1(x)
            x = self.conv2(x)
            x = self.pool2(x)
            x = fluid.layers.reshape(x, [x.shape[0], -1])
            x = self.fc1(x)
            x = self.fc2(x)
            return x

***


- 第一层卷积 _conv1_，

      self.conv1 = Conv2D(num_channels=3, num_filters=6, filter_size=5, stride=1, padding=2, act='relu')

各项参数如下：

C<sub>in</sub> = 3, C<sub>out</sub> = 6, k<sub>h</sub> = k<sub>w</sub> = 5, p<sub>h</sub> = p<sub>w</sub> = 2, stride = 1

则卷积核权重参数 _w_ 的形状是： [C<sub>out</sub>, C<sub>in</sub>, k<sub>h</sub>, k<sub>w</sub>] = [6, 3, 5, 5]，个数 6 &times; 3 &times; 5 &times; 5 = 450

偏置参数 _b_ 的形状是：[C<sub>out</sub>]，偏置参数的个数是6

输出特征图的大小是：

H<sub>out</sub> = 224 + 2 &times; 2 - 5 + 1 = 224 

W<sub>out</sub> = 224 + 2 &times; 2 - 5 + 1 = 224

输出特征图的形状是[N, C<sub>out</sub>, H<sub>out</sub>, W<sub>out</sub>] = [10, 6, 224, 224]



- 第一层池化 _pool1_ ,
                 
      self.pool1 = Pool2D(pool_size=2, pool_stride=2, pool_type='max')

各项参数如下：

在卷积神经网络中，通常使用 2 &times; 2 大小的池化窗口，步幅也使用2，填充为0，则输出特征图的尺寸为：

<a href="https://www.codecogs.com/eqnedit.php?latex={H}_{out}=&space;\frac{H}{2}=\frac{224}{2}=&space;112" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{H}_{out}=&space;\frac{H}{2}=\frac{224}{2}=&space;112" title="{H}_{out}= \frac{H}{2}=\frac{224}{2}= 112" /></a>

<a href="https://www.codecogs.com/eqnedit.php?latex={W}_{out}=&space;\frac{W}{2}=\frac{224}{2}=&space;112" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{W}_{out}=&space;\frac{W}{2}=\frac{224}{2}=&space;112" title="{W}_{out}= \frac{W}{2}=\frac{224}{2}= 112" /></a>

通过这种方式的池化，输出特征图的高和宽都减半，但通道数不会改变, [N, C<sub>out</sub>, H<sub>out</sub>, W<sub>out</sub>] = [10, 6, 112, 112]。


- 第二层卷积 _conv2_ ，

      self.conv2 = Conv2D(num_channels=6, num_filters=16, filter_size=5, stride=1, padding=2, act='relu')

各项参数如下：

C<sub>in</sub> = 6, C<sub>out</sub> = 16, k<sub>h</sub> = k<sub>w</sub> = 5, p<sub>h</sub> = p<sub>w</sub> = 2, stride = 1

则卷积核权重参数 _w_ 的形状是：[C<sub>out</sub>, C<sub>in</sub>, k<sub>h</sub>, k<sub>w</sub>] = [16, 3, 5, 5]，个数 6 &times; 16 &times; 5 &times; 5 = 2400


偏置参数 _b_ 的形状是：[C<sub>out</sub>]，偏置参数的个数是 16

输出特征图的大小是：

H<sub>out</sub> = 112 + 2 &times; 2 - 5 + 1 = 112 

W<sub>out</sub> = 112 + 2 &times; 2 - 5 + 1 = 112


输出特征图的形状是 [N, C<sub>out</sub>, H<sub>out</sub>, W<sub>out</sub>] = [10, 16, 112, 112]。



- 第二层池化 _pool2_ ，

      self.pool2 = Pool2D(pool_size=2, pool_stride=2, pool_type='max')


各项参数如下：

在卷积神经网络中，通常使用 2 &times; 2 大小的池化窗口，步幅也使用2，填充为0，则输出特征图的尺寸为：

<a href="https://www.codecogs.com/eqnedit.php?latex={H}_{out}=&space;\frac{H}{2}=\frac{112}{2}=&space;56" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{H}_{out}=&space;\frac{H}{2}=\frac{112}{2}=&space;56" title="{H}_{out}= \frac{H}{2}=\frac{112}{2}= 56" /></a>

<a href="https://www.codecogs.com/eqnedit.php?latex={W}_{out}=&space;\frac{W}{2}=\frac{112}{2}=&space;56" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{W}_{out}=&space;\frac{W}{2}=\frac{112}{2}=&space;56" title="{W}_{out}= \frac{W}{2}=\frac{112}{2}= 56" /></a>

通过这种方式的池化，输出特征图的高和宽都减半，但通道数不会改变, [N, C<sub>out</sub>, H<sub>out</sub>, W<sub>out</sub>] = [10, 16, 56, 56]。


- 第一层全连接层 _fc1_ ，

      self.fc1 = Linear(input_dim=50176, output_dim=64, act='sigmoid')


各项参数如下：

C<sub>in</sub> = 50176, C<sub>out</sub> = 64

则卷积核权重参数 _w_ 的形状是：[C<sub>out</sub>, C<sub>in</sub>] = [64, 50176] , 个数 64 &times; 50176 = 3,211,264

偏置参数 _b_ 的形状是：[C<sub>out</sub>]，偏置参数的个数是 64

输出特征图的形状是[N, C<sub>out</sub>] = [10, 64]


- 第二层全连接层 _fc2_ ，

      self.fc2 = Linear(input_dim=64, output_dim=num_classes)        

各项参数如下：

C<sub>in</sub> = 64, C<sub>out</sub> = num_classes = 1


则卷积核权重参数 _w_ 的形状是：[C<sub>out</sub>, C<sub>in</sub>] = [1, 64]  , 个数 1 &times; 64 = 64

偏置参数 _b_ 的形状是：[C<sub>out</sub>] ，偏置参数的个数是 1

输出特征图的形状是 [N, C<sub>out</sub>] = [10, 1]


请将下面的表格补充完整：

| 名称 | w形状 | w参数个数 | b形状 | b参数个数 | 输出形状 |
| :------: | :------: | :-----: | :-----: | :----: | :----: |
| conv1 | [6,3,5,5] | 450  | [6] | 6 | [10, 6, 224, 224] |
| pool1 | 无 | 无  | 无 | 无 | [10, 6, 112, 112] |
| conv2 | [16,3,5,5]  |  2400  |  [16] | 16  |  [10, 16, 112, 112] |
| pool2 | 无 | 无  | 无 | 无 |  [10, 16, 56, 56] |
| fc1 | [64, 50176]  |  3,211,264  | [64]  |  64 |  [10,64] |
| fc2 | [1,64]  |  64  | [1]  | 1  | [10,1]  |