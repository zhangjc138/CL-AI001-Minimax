# CL-AI001-Minimax: 缠论+MiniMax AI共振策略

## 简介

CL-AI001-Minimax 是 CL+AI001 策略的增强版，使用真正的 MiniMax 大模型替代规则系统，实现更智能的AI信号生成。

## 核心特性

- **真正AI驱动**: 使用 MiniMax-M2.1 大模型
- **多维度分析**: 基本面 + 技术面 + 新闻 + 资金面
- **结构化输出**: JSON格式便于程序解析
- **成本可控**: 单次调用 $0.00019

## 策略表现

| 版本 | 收益率 | 胜率 | 盈亏比 | 最大回撤 |
|------|--------|------|--------|----------|
| 规则版 | -12.68% | 27.27% | 0.94 | 25.58% |
| **MiniMax版** | **-2.56%** | **30.00%** | **1.11** | **23.80%** |

MiniMax版全面优于规则版，亏损减少10%。

## 模块说明

| 文件 | 功能 |
|------|------|
| `chanlun_ai_minimax.py` | MiniMax AI分析器主模块 |
| `chanlun_ai_hybrid.py` | 共振策略整合（含MiniMax支持） |
| `examples_minimax_usage.py` | 使用示例 |
| `test_minimax.py` | 测试脚本 |
| `COST_ESTIMATION.md` | 成本估算 |
| `QUICKSTART.md` | 快速入门 |

## 快速开始

```bash
# 1. 设置API Key
export MINIMAX_API_KEY='your-api-key'

# 2. 运行测试
python3 test_minimax.py

# 3. 运行示例
python3 examples_minimax_usage.py
```

## API配置

- **URL**: https://api.minimax.chat/v1/text/chatcompletion_v2
- **Model**: MiniMax-M2.1
- **Cost**: ~$0.00019/次

## 作者

OpenClaw Trading System

## 日期

2026-02-19
