# RAVDESS 音频情感四分类

将原始 RAVDESS Speech 和/或 Song 文件夹放在 `data/ravdess/` 下，程序会递归查找 WAV。当前目录已包含数据。

主要参数在 `config.yaml` 中修改；如移动数据，请修改 `data_dir`（相对于项目根目录）。

在 Conda 环境 `audioemotion` 中，从项目根目录运行：

```powershell
python src/train.py
```

程序按 Actor 划分训练、验证和测试集。训练结束后，最佳验证 Macro-F1 模型保存在 `outputs/best_model/`。
