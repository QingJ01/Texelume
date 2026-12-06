# Texelume 后训练

在仓库根目录运行。照片底座、文字、降噪、人脸和场景选择器均有相应训练入口。已测环境为 Apple M1、Python 3.12、PyTorch 2.15、NumPy 2.5 和 Pillow 13。文字选模与训练样本的 OCR 目标生成需要 macOS Vision 和 Swift 命令行工具。评测阈值与权重选择记录在 evidence 目录。

## 数据与依赖

```sh
python -m pip install -r training/requirements.txt
gh release download v0.0.1 --repo QingJ01/Texelume --pattern 'Texelume-*-Data.zip' --dir datasets
(cd datasets && shasum -a 256 -c ../training/DATA.sha256)
unzip -q datasets/Texelume-Base-Data.zip -d datasets/base
unzip -q datasets/Texelume-Round2-Data.zip -d datasets/round2
python training/fetch_teachers.py text datasets/base/data/teachers
```

两个数据包包括实际配对图、固定分片、转录、训练掩膜、数据来源与校验记录。训练文字时从 EasyOCR 下载识别教师，训练人脸时从 OpenCV Zoo 下载 SFace。下载脚本按固定 SHA-256 校验。图像和教师模型适用各自来源条款。

## 复训第二轮文字与选择器

```sh
python code/retrain_round.py --old datasets/base/data --added datasets/round2/data --output runs/text-round2 --device mps
```

使用新的输出目录。脚本从 Texelume 照片底座执行 360 步文字微调和另一组 240 步蒸馏，用 130 条验证文字选模，然后重训场景选择器。新权重目录可直接传给 `code/enhance.py --weights`。文字训练数据合计 528 条。六个原始训练快照及上一轮文字教师位于 checkpoints 目录，均为后训练权重。

仅重训选择器时使用仓库内的 2,064 条训练记录和 358 条验证记录即可。

```sh
mkdir -p runs/selector
python code/fit_policy.py training/train-actions.json training/val-actions.json runs/selector/Texelume-Selector.json runs/selector/validation.json
```

## 照片底座、降噪与人脸

```sh
python training/photo/quality_train.py datasets/base/data/prior/data training/checkpoints/Texelume-Init-Step980.pth runs/photo --objective raw --device mps
```

早期从上游初始化的训练实现位于 `training/initial/train.py`，其 `upstream` 参数接收用户提供的 WDN 权重。照片实验版从已完成后训练的第 980 步权重出发，选择 raw 目标的第 640 步输出。降噪训练额外使用原始 WDN 参考教师。将自行准备的 WDN 路径作为第二个位置参数。本轮发布的降噪末层来自第 360 步。

```sh
python code/train.py weights/Texelume.pth /path/to/realesr-general-wdn-x4v3.pth datasets/base/data/prior/data/train datasets/base/data/replay/train datasets/base/data/masks runs/denoise --device mps
```

人脸训练使用 SFace 教师，并验证转换后的人脸识别网络。该入口额外需要 onnx 和 opencv-python。

```sh
python -m pip install onnx opencv-python
python training/fetch_teachers.py face datasets/base/data/teachers
python code/train_face.py datasets/base/data/prior/data/train weights datasets/base/data/masks datasets/base/data/teachers/sface.onnx runs/Texelume-Face.pth --device mps
```

可选的感知评测和标签重算工具 `code/label_actions.py` 使用 torchvision、lpips、SqueezeNet 主干和 LPIPS v0.1 的 SqueezeNet 线性权重。已发布的两份动作标签已完成编码、解码和度量，可直接用于选择器复训。
