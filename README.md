# Yuanbo's Notes

源文件仓库：https://github.com/freemty/notes（由 selfOS 的 `labs/learning-notes/_build/publish.sh` 同步）

个人技术学习笔记。形式参考 [Purshow Notes](https://github.com/Purshow/Purshow_Notes)：一个主题一份中文笔记，Markdown 写、PDF 读。写作流程见 `.claude/skills/learning-note/`。

## 为什么写

最近有点不学无术：预训练、后训练、Computer-Use Agent 的技术演进、强化学习、环境构建，这些和研究直接相关的技术细节，很多我说不清。该重启学习了。

之前一直困扰我的是：从llm那里拿信息很容易，但不好好看。个人笔记是好形式——先用一张总览表把脉络摆清，再逐篇推公式、给结论。把做法沉淀成 skill。

## 规则

- 数字、公式、结论只来自本次实际读过的论文或官方报告，标出处；没核过的写 `[待核]`。
- `::: mine` 块只放我自己的复述，助手不代写。一节有了我的复述、自测答过，才算「已消化」。
- 不是 wiki 证据。要进 wiki 的结论，走 wiki ingest 重新落到原始来源。

## 目录

| 笔记 | 主题 | 状态 |
|:--|:--|:--|
| `Pretraining/` | 预训练：数据、Scaling、架构选择 | 计划中 |
| `Post_Training/` | 后训练：SFT、偏好优化、RLVR、蒸馏 | 计划中 |
| `RL_for_LLM/` | LLM 强化学习：PPO → GRPO 及其变体 | 计划中 |
| `CUA/` | Computer-Use Agent：演进、预训练、Benchmark、RL 与环境（之后可能拆分） | 起草中 |
| `CoT/` | Chain-of-Thought：prompting → 训练 → 思考模型；长短、忠实性、加密、工具调用 | 起草中 |
| `VLM/` | 视觉语言模型：编码器、像素与 grounding（从 CUA 拆出） | 起草中 |
| `Agent_Environments/` | 环境构建：Sandbox、Verifier、Benchmark | 计划中 |

状态：计划中 → 起草中（有总览表）→ 消化中（部分节有复述）→ 完成（全部节有复述，PDF 已编译）。

## 在线阅读

**https://freemty.github.io/notes/** —— 每篇笔记的主版本是网页（含交互动画），PDF 是打印版。

- [Computer-Use Agent：从 Prompting 到 RL](https://freemty.github.io/notes/CUA/)
- [视觉语言模型：编码器、像素与 grounding](https://freemty.github.io/notes/VLM/)
- [Chain-of-Thought：从 Prompting 到思考模型](https://freemty.github.io/notes/CoT/)

风格跟 FastRUA 主页一致，动画库在 `_build/web/anim.js`。

## 编译

```bash
bash build.sh <Topic>     # 读 <Topic>/<Topic>.md，输出 <Topic>/<Topic>.pdf 和 <Topic>/<Topic>.html
```

依赖：pandoc、xelatex（ctex、tcolorbox）、TeX Gyre 与 macOS 宋体/黑体。共用样式在 `_build/`。
