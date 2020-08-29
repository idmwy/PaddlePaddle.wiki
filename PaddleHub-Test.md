# PaddleHub 肺炎CT影像分析

肺炎CT影像分析模型（Pneumonia-CT-LKM-PP）可以高效地完成对患者CT影像的病灶检测识别、病灶轮廓勾画，通过一定的后处理代码，可以分析输出肺部病灶的数量、体积、病灶占比等全套定量指标。值得强调的是，该系统采用的深度学习算法模型充分训练了所收集到的高分辨率和低分辨率的CT影像数据，能极好地适应不同等级CT影像设备采集的检查数据，有望为医疗资源受限和医疗水平偏低的基层医院提供有效的肺炎辅助诊断工具。

### 一、定义待预测数据

以本示例中dcm_data文件夹下demo.dcm医学影像为例。

关于dcm医学影像参考：https://baike.baidu.com/item/DICOM/2171358?fr=aladdin

下面左图为正常的肺，右图则是有感染的肺。

<img src="https://github.com/idmwy/PaddlePaddle/blob/master/n1.png" width="250"/>
<img src="https://github.com/idmwy/PaddlePaddle/blob/master/i1.png" width="250"/>

### 二、加载预训练模型
PaddleHub提供了病灶分析和肺部分割的Module，即Pneumonia_CT_LKM_PP，包含病灶分割和肺部分割2个模块，都是基于UNet进行一系列优化。

### 三、预测
PaddleHub对于支持一键预测的module，可以调用module的相应预测API，完成预测功能。

### 四、 后处理
通过一定的后处理，将肺部分割结果映射到原图上，再将病灶分割和肺部分割融合到一张图上可视化。

<img src="https://github.com/idmwy/PaddlePaddle/blob/master/i2.png"/>

融合肺部分割结果和病灶分割结果

<img src="https://github.com/idmwy/PaddlePaddle/blob/master/i3.png"/>

最后打印一下被感染的肺的各项指标, 'lung_l'为左肺，'lung_r'为右肺， 'lung_all'为两个肺。

    病灶个数 {'lung_l': 3, 'lung_r': 1, 'lung_all': 4}
    病灶体积 {'lung_l': 986.136631, 'lung_r': 7942.30895, 'lung_all': 8928.445581}
    病灶占比 {'lung_l': 0.1, 'lung_r': 0.62199, 'lung_all': 0.05188}


## 小结
因时间有限，目前只显示了一张肺部CT的片子受感染的情况，预计要显示一个人所有的片子，而且可以进行交互，如果能显示成3D模型会更好，不知道PaddleHub是否有这个资源。

开源代码： https://aistudio.baidu.com/aistudio/projectdetail/780422