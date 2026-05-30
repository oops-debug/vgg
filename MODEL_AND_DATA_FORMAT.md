# TinyCIFAR10_5x5 模型与数据格式说明

本文档对应以下脚本：

- `train_cifar10_5x5.py`：CIFAR-10 训练脚本
- `export_pth_to_memh.py`：将 `.pth` checkpoint 按 tensor 导出为 `.memh`

## 1. 模型目标

`TinyCIFAR10_5x5` 是一个尽量少层数的 CIFAR-10 分类 CNN。输入为 CIFAR-10 的 RGB 图像，输出为 10 类 logits。

设计约束：

- 数据集：CIFAR-10
- 输入尺寸：`3 x 32 x 32`
- 卷积核：全部使用 `5 x 5`
- 网络层数：尽量少
- 分类类别数：10

## 2. 网络结构

模型定义位于 `train_cifar10_5x5.py` 中的 `TinyCIFAR10_5x5`。

| 顺序 | PyTorch 层名 | 层类型 | 参数 | 输入 shape | 输出 shape |
|---:|---|---|---|---|---|
| 1 | `features.0` | Conv2d | `3 -> 32`, kernel `5x5`, stride `1`, padding `2`, bias `False` | `N x 3 x 32 x 32` | `N x 32 x 32 x 32` |
| 2 | `features.1` | BatchNorm2d | 32 channels | `N x 32 x 32 x 32` | `N x 32 x 32 x 32` |
| 3 | `features.2` | ReLU | inplace | `N x 32 x 32 x 32` | `N x 32 x 32 x 32` |
| 4 | `features.3` | MaxPool2d | kernel `2x2`, stride `2` | `N x 32 x 32 x 32` | `N x 32 x 16 x 16` |
| 5 | `features.4` | Conv2d | `32 -> 64`, kernel `5x5`, stride `1`, padding `2`, bias `False` | `N x 32 x 16 x 16` | `N x 64 x 16 x 16` |
| 6 | `features.5` | BatchNorm2d | 64 channels | `N x 64 x 16 x 16` | `N x 64 x 16 x 16` |
| 7 | `features.6` | ReLU | inplace | `N x 64 x 16 x 16` | `N x 64 x 16 x 16` |
| 8 | `features.7` | MaxPool2d | kernel `2x2`, stride `2` | `N x 64 x 16 x 16` | `N x 64 x 8 x 8` |
| 9 | `classifier.0` | AdaptiveAvgPool2d | output `1x1` | `N x 64 x 8 x 8` | `N x 64 x 1 x 1` |
| 10 | `classifier.1` | Flatten | start dim 1 | `N x 64 x 1 x 1` | `N x 64` |
| 11 | `classifier.2` | Linear | `64 -> 10`, bias `True` | `N x 64` | `N x 10` |

总参数量：`54,442`。

## 3. CIFAR-10 数据格式

原始 CIFAR-10 样本格式：

- 图像尺寸：`32 x 32`
- 通道数：3，RGB
- 类别数：10
- 标签范围：`0..9`

训练脚本使用 `torchvision.datasets.CIFAR10` 读取数据。默认下载地址改为国内镜像：

```text
https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
```

可通过命令行覆盖：

```bash
python train_cifar10_5x5.py --cifar10-url https://your-mirror/cifar-10-python.tar.gz
```

## 4. 数据预处理

训练集预处理：

```text
RandomCrop(32, padding=4)
RandomHorizontalFlip()
ToTensor()
Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
```

测试集预处理：

```text
ToTensor()
Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
```

`ToTensor()` 会将图像从 `uint8 [0, 255]` 转为 `float32 [0.0, 1.0]`，随后按通道执行：

```text
x_norm = (x - mean) / std
```

## 5. Checkpoint 格式

训练脚本保存最佳模型到：

```text
checkpoint/tiny_cifar10_5x5.pth
```

保存内容为一个 Python dict：

```python
{
    "model": model.state_dict(),
    "best_acc": best_acc,
    "epoch": epoch,
    "model_name": "TinyCIFAR10_5x5",
}
```

其中 `model` 是 PyTorch `state_dict`，包含可训练参数和 BatchNorm buffer。

## 6. state_dict Tensor 列表

默认 checkpoint 中会包含以下 tensor：

| Tensor 名 | Shape | 说明 |
|---|---:|---|
| `features.0.weight` | `[32, 3, 5, 5]` | 第 1 层 5x5 卷积权重 |
| `features.1.weight` | `[32]` | 第 1 个 BN 的 gamma |
| `features.1.bias` | `[32]` | 第 1 个 BN 的 beta |
| `features.1.running_mean` | `[32]` | 第 1 个 BN 的运行均值 |
| `features.1.running_var` | `[32]` | 第 1 个 BN 的运行方差 |
| `features.1.num_batches_tracked` | `[]` | 第 1 个 BN 的计数器 |
| `features.4.weight` | `[64, 32, 5, 5]` | 第 2 层 5x5 卷积权重 |
| `features.5.weight` | `[64]` | 第 2 个 BN 的 gamma |
| `features.5.bias` | `[64]` | 第 2 个 BN 的 beta |
| `features.5.running_mean` | `[64]` | 第 2 个 BN 的运行均值 |
| `features.5.running_var` | `[64]` | 第 2 个 BN 的运行方差 |
| `features.5.num_batches_tracked` | `[]` | 第 2 个 BN 的计数器 |
| `classifier.2.weight` | `[10, 64]` | 全连接层权重 |
| `classifier.2.bias` | `[10]` | 全连接层偏置 |

卷积权重的 PyTorch 存储顺序是：

```text
[out_channels, in_channels, kernel_height, kernel_width]
```

线性层权重的 PyTorch 存储顺序是：

```text
[out_features, in_features]
```

## 7. `.memh` 导出方式

导出脚本：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_layers
```

默认会把 checkpoint 中每个 tensor 导出为一个单独的 `.memh` 文件，并生成 `manifest.json`。

文件名规则：

- 原 tensor 名中的 `.` 会替换为 `_`
- 例如 `features.0.weight` 导出为 `features_0_weight.memh`

默认导出目录示例：

```text
memh_layers/
├─ features_0_weight.memh
├─ features_1_weight.memh
├─ features_1_bias.memh
├─ features_1_running_mean.memh
├─ features_1_running_var.memh
├─ features_1_num_batches_tracked.memh
├─ features_4_weight.memh
├─ features_5_weight.memh
├─ features_5_bias.memh
├─ features_5_running_mean.memh
├─ features_5_running_var.memh
├─ features_5_num_batches_tracked.memh
├─ classifier_2_weight.memh
├─ classifier_2_bias.memh
└─ manifest.json
```

如果只导出可训练参数，跳过 BatchNorm running stats 和计数器：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_params --params-only
```

推理部署时可以把 BatchNorm 融合到前一层卷积：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_layers_fused --fuse-bn
```

融合后会导出：

- `features_0_weight.memh`
- `features_0_bias.memh`
- `features_4_weight.memh`
- `features_4_bias.memh`
- `classifier_2_weight.memh`
- `classifier_2_bias.memh`

BatchNorm 的 `weight`、`bias`、`running_mean`、`running_var`、`num_batches_tracked` 不再单独导出。

## 8. `.memh` 数值编码

默认格式：`float32`。

每个 float32 数值按 IEEE754 单精度编码为 8 个十六进制字符，每行一个 scalar。例如：

```text
3f800000
bf800000
00000000
```

对应：

```text
1.0
-1.0
0.0
```

可选导出格式：

| 参数 | 每个数宽度 | 编码说明 |
|---|---:|---|
| `--dtype float32` | 32 bit | IEEE754 单精度，8 hex 字符 |
| `--dtype float16` | 16 bit | IEEE754 半精度，4 hex 字符 |
| `--dtype int8` | 8 bit | 有符号补码，2 hex 字符 |
| `--dtype uint8` | 8 bit | 无符号整数，2 hex 字符 |
| `--dtype int16` | 16 bit | 有符号补码，4 hex 字符 |

`--values-per-line` 可以把多个 scalar 拼到一行。例如：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_pack4 --values-per-line 4
```

这会让每行包含 4 个连续 scalar 的十六进制编码。对于 `float32`，每行宽度为 `4 x 32 = 128 bit`，即 32 个 hex 字符。

## 9. int 量化导出

导出 int 格式时，脚本会执行：

```text
q = round(x / scale + zero_point)
q = clamp(q, qmin, qmax)
```

若未提供 `--scale`，默认对每个 tensor 使用 per-tensor max-abs scale：

```text
scale = max(abs(x)) / max(abs(qmin), abs(qmax))
```

示例：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_int8 --dtype int8
```

使用固定 scale：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_int8_s --dtype int8 --scale 0.01
```

量化信息会写入 `manifest.json`，包括 `scale`、`zero_point`、`qmin`、`qmax`。

## 10. manifest.json 格式

`manifest.json` 记录导出元信息，结构如下：

```json
{
  "source_pth": ".../checkpoint/tiny_cifar10_5x5.pth",
  "checkpoint_meta": {
    "best_acc": 0.0,
    "epoch": 0,
    "model_name": "TinyCIFAR10_5x5",
    "state_dict_key": "model"
  },
  "tensor_count": 14,
  "tensors": [
    {
      "name": "features.0.weight",
      "file": "features_0_weight.memh",
      "shape": [32, 3, 5, 5],
      "numel": 2400,
      "source_dtype": "torch.float32",
      "export_dtype": "float32",
      "values_per_line": 1,
      "is_buffer": false
    }
  ]
}
```

硬件侧读取 `.memh` 时，建议优先使用 `manifest.json` 确认原始 tensor 名、shape 和导出格式。

## 11. 常用命令

训练：

```bash
python train_cifar10_5x5.py
```

启用 cuDNN 训练：

```bash
python train_cifar10_5x5.py --enable-cudnn
```

导出 float32 `.memh`：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_layers
```

导出 int8 `.memh`：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_int8 --dtype int8
```

导出融合 BatchNorm 的 float32 `.memh`：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_layers_fused --fuse-bn
```

导出每行 4 个 float32 的 `.memh`：

```bash
python export_pth_to_memh.py checkpoint/tiny_cifar10_5x5.pth --out-dir memh_pack4 --values-per-line 4
```

测试集推理：

```bash
python infer_cifar10_5x5.py --checkpoint checkpoint/tiny_cifar10_5x5.pth --no-download
```

测试集推理，并在 PyTorch 中先融合 BatchNorm：

```bash
python infer_cifar10_5x5.py --checkpoint checkpoint/tiny_cifar10_5x5.pth --fuse-bn --no-download
```

单张图片推理：

```bash
python infer_cifar10_5x5.py --checkpoint checkpoint/tiny_cifar10_5x5.pth --image your_image.png
```

## 12. INT8 pow2 融合导出与推理

导出 BatchNorm 融合后的 INT8 硬件参数，所有量化 scale 都约束为 `2^exp`：

```bash
python export_cifar10_int8_pow2_fused.py --checkpoint checkpoint/tiny_cifar10_5x5.pth --out-dir cifar10_int8_pow2_fused
```

导出目录包含：

```text
cifar10_int8_pow2_fused/
├─ conv1_weight_i8.memh
├─ conv1_bias_acc_i32.memh
├─ conv2_weight_i8.memh
├─ conv2_bias_acc_i32.memh
├─ fc_weight_i8.memh
├─ fc_bias_acc_i32.memh
└─ manifest.json
```

量化规则：

```text
q = clamp(round(x * 2^exp), -127, 127)
```

每层后处理规则：

```text
acc = dot(input_q, weight_q)
acc_bias = acc + bias_acc
q_out = clamp(acc_bias >> requant_shift, -128, 127)
```

如果 `requant_shift < 0`，表示左移 `-requant_shift` 位。`conv1` 和 `conv2` 后接 ReLU，`fc` 不接 ReLU，直接 argmax。

导出 CIFAR-10 test 图片的 INT8 输入数据：

```bash
python export_cifar10_image_int8.py --asset-dir cifar10_int8_pow2_fused --data-dir data --index 0 --out-dir cifar10_image_int8
```

批量导出多张 test 图片：

```bash
python export_cifar10_image_int8.py --asset-dir cifar10_int8_pow2_fused --data-dir data --start-index 0 --count 10 --out-dir cifar10_image_int8
```

导出单张 RGB 图片的 INT8 输入数据：

```bash
python export_cifar10_image_int8.py --asset-dir cifar10_int8_pow2_fused --image your_image.png --out-dir cifar10_image_int8
```

用导出的融合 INT8 权重和导出的 INT8 图片数据做 numpy 推理：

```bash
python infer_cifar10_int8_pow2_fused.py --asset-dir cifar10_int8_pow2_fused --image-int8-dir cifar10_image_int8
```

推理 `cifar10_image_int8/manifest.json` 中的第 0 张图片：

```bash
python infer_cifar10_int8_pow2_fused.py --asset-dir cifar10_int8_pow2_fused --image-int8-dir cifar10_image_int8 --image-index 0
```

直接指定单个 INT8 图片 `.memh`：

```bash
python infer_cifar10_int8_pow2_fused.py --asset-dir cifar10_int8_pow2_fused --image-int8 cifar10_image_int8/test_00000_nchw_i8.memh
```

图片 INT8 文件格式：

```text
layout: CHW_RGB
shape: 3 x 32 x 32
dtype: int8, two's-complement hex, one scalar per line
order: R channel 32x32, then G channel 32x32, then B channel 32x32
```
