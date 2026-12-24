# RAVDESS 抗噪语音情感五分类

将 RAVDESS Speech 文件夹放在 `data/ravdess/` 下，或修改 `config.yaml` 的 `data.ravdess_dir`。标签顺序为 Happy、Angry、Sad、Fearful、Neutral，Neutral 合并原始 Neutral 和 Calm。可选的 ESC-50 路径由 `noise.esc50_dir` 指定，目录应包含 `meta/esc50.csv` 和 `audio/`。

激活 `audioemotion` 后，从仓库根目录运行以下命令。

```powershell
python scripts/prepare_splits.py
python scripts/check_pipeline.py
python scripts/profile_models.py
python src/train.py --model all --config config.yaml --seed 42
python src/evaluate.py --config config.yaml
python scripts/plot_results.py
```

可用 `--model <name>` 训练单个模型，或用 `--epochs <N>` 覆盖默认轮数。最佳验证 Macro-F1 权重保存为 `outputs/checkpoints/<model>/best.pt`。逐轮日志和能耗数据位于 `outputs/logs/`，汇总结果和图表分别位于 `outputs/metrics/` 和 `outputs/figures/`。

## 旧版四分类网站导出

对于已有的 `outputs/best_model/` 四分类权重，运行 `python src/export_onnx.py` 导出并验证 `outputs/model.onnx`。网站需输入 16 kHz 单声道 `float32` 原始采样点，截断或补零至 **64000 点（4 秒）**，并直接传入波形。

ONNX 输出 `predicted_class` 为 `float32 [batch, 4]` one-hot：四个位置依次对应 happy（喜）、angry（怒）、sad（哀）、fearful（惧）。
