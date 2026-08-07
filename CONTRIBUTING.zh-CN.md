# 贡献指南

[English](CONTRIBUTING.md) | 简体中文

感谢你关注 MiniMax H3 Stream Mac。

## 开始开发

```bash
git clone https://github.com/AIXF666/minimax-h3-stream-mac.git
cd minimax-h3-stream-mac
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
```

## 提交原则

- 不要提交模型权重、生成视频、运行检查点或个人环境文件；
- 不要提交 API key、访问令牌、Cookie 或其他秘密；
- 修改推理数学、张量布局、帧数或媒体封装时，请同时添加回归测试；
- 性能结论请注明芯片、统一内存、分辨率、帧数、步数和软件版本；
- 不要把单一设备上的结果描述为所有 Mac 的保证。

## Pull Request

提交 Pull Request 时请说明：

- 修改了什么；
- 为什么需要修改；
- 对用户或兼容性的影响；
- 使用了哪些测试和真实验证；
- 是否涉及 MiniMax H3、PipeNetwork 或其他第三方许可证。

## 模型与许可证

项目代码采用 MIT License，但 MiniMax H3 权重采用独立的 Community License Agreement。
贡献者不得把模型权重加入本仓库，也不得移除第三方版权、NOTICE 或修改说明。
