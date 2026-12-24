你正在协助完成课程设计《面向智能客服质检的抗噪声语音情感识别系统设计与实现》。
请严格遵守以下全局规则：

1. 运行环境：所有 Python 命令、依赖安装与脚本测试必须在名为 `audioemotion` 的 conda 环境中执行（使用 `conda run -n audioemotion ...` 或先 `conda activate audioemotion`）。如需补充轻量依赖（如 fastapi、uvicorn、pynvml、thop、matplotlib、seaborn、soundfile 等），请安装到该环境并同步更新 `requirements.txt`。
2. 复用优先：先阅读当前仓库（wys 分支）已有的 `config.yaml`、`src/dataset.py`、`src/train.py` 和 `requirements.txt`，在现有基础上演进，不要推倒重写已可用的逻辑。
3. 数据真实性：严禁伪造、硬编码或估算任何实验指标、日志、曲线或混淆矩阵。所有保存和展示的结果必须来自真实训练与评测运行。
4. 代码克制：保持目录与代码简洁清晰，禁止过度抽象、冗余文档和无用演示文件；仅保存必要结果（权重、指标 JSON/CSV、高清图表、数据库核心记录），不保存也不向前端暴露中间调试信息。
5. 验证闭环：每个阶段开发完成后，必须自行运行验证命令，修复报错直至验收标准全部通过，再汇报改动清单与实测输出。