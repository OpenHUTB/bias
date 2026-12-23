# 独立图像 NAS 演示
一个简单的NAS实现流程


数据集至少需要两个类别，每个类别至少有两张图片，目录示例：

```text
image_data/
└── train/
    ├── orange/
    │   ├── 001.jpg
    │   └── 002.jpg
    └── cat/
        ├── 001.jpg
        └── 002.jpg
```

传入 `image_data` 或其 `train` 目录均可；如果没有 `train` 层，也可以直接传入包含类别子目录的目录。图片须是 Pillow 支持的格式。  
  


## 1. 安装环境

以下命令以 Windows PowerShell、Conda 为例，先进入**复制后的**文件夹：

```powershell
cd "C:\你的路径\NAS demo"
conda create -n nas_demo python=3.9 -y
conda activate nas_demo
python -m pip install -r requirements.txt
python -c "import nni, torch, torchvision; print('NNI:', nni.__version__); print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

默认依赖可用于 CPU。需要 GPU 时，请按实验机 CUDA 环境安装与 `torch==2.0.1`、`torchvision==0.15.2` 匹配的 PyTorch 版本。CPU 下计算可能较慢。

## 2. 开始搜索

运行命令示例：

```powershell
python .\nas_demo.py `
  --dataset "C:\NAS_microsoft_nni\Project_Face_Origin\data3\image_data" `
  --target-class orange
```

`orange` 必须是数据集内真实存在、大小写完全一致的类别文件夹名。默认串行搜索 5 个结构，每类最多抽取 5 张图片，所有结构使用相同的样本和初始化种子。程序启动后，在**运行程序的机器**上打开终端显示的 `http://127.0.0.1:8080`，即可查看 NNI Manager 和各 trial。界面在搜索结束后保持打开；按 Enter 关闭。

端口被占用时可通过 `--port 8081` 指定其他端口。无人值守运行可加 `--no-wait`，搜索结束后自动关闭 Manager。

## 3. 查看结果

默认结果位于 `NAS demo` 文件夹的**同级目录** `nas_demo_results`：

```text
nas_demo_results/
├── best_<实验ID>.json
└── nni_experiments/
```

JSON 中包含最高有效评分、网络结构参数、目标类别、类别顺序、数据路径和随机种子。它不包含训练后的权重。NNI 日志保存在 `nni_experiments`。若所有结构的评分均无效，程序会报错而不写入最佳结构；可检查 Manager 的 trial 日志或增加搜索次数。

常用选项：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--trials` | 5 | 搜索结构数量 |
| `--samples-per-class` | 5 | 每类最多抽取的图片数，至少为 2 |
| `--batch-size` | 8 | 评估批大小；显存不足时可降低 |
| `--seed` | 0 | 抽样及网络初始化种子 |
| `--port` | 8080 | NNI Manager 端口 |
| `--output` | 同级 `nas_demo_results` | 自定义结果目录 |

示例使用的小样本只用于演示流程。若用于实际研究，需要扩大样本并在独立数据上验证。

## 文件

- `nas_demo.py`：数据读取、NNI 启动、trial 执行和结果保存。
- `search_logic.py`：搜索空间和评分函数。
- `model.py`、`ops.py`：网络及算子定义。
- `requirements.txt`：Python 依赖。  
  

## 方法介绍  
https://openhutb.github.io/.github/tools/nas/

## 相关的文档  
https://github.com/microsoft/nni  
  

