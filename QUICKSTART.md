# MiniMax AI 接入 CL+AI001 快速入门

## 🚀 快速开始

### 1. 获取 API Key

1. 访问 [MiniMax API 平台](https://api.minimax.chat)
2. 注册账号并登录
3. 创建 API Key
4. 复制 Key（格式: `sk-xxx...`）

### 2. 设置环境变量

```bash
export MINIMAX_API_KEY='your-api-key-here'
```

### 3. 运行示例

```bash
# 查看使用示例
python examples_minimax_usage.py --help

# 运行基本示例
python examples_minimax_usage.py --example 1

# 运行完整回测
python chanlun_ai_hybrid.py --minimax $MINIMAX_API_KEY
```

## 📁 文件说明

| 文件 | 说明 |
|------|------|
| `chanlun_ai_minimax.py` | MiniMax AI 分析器实现 |
| `chanlun_ai_hybrid.py` | 缠论混合策略（已支持 MiniMax） |
| `examples_minimax_usage.py` | 使用示例 |
| `COST_ESTIMATION.md` | 成本估算文档 |

## ⚡ 5 分钟教程

### 步骤 1: 验证安装

```python
from chanlun_ai_minimax import create_minimax_analyzer

print("✓ 模块导入成功")
```

### 步骤 2: 创建分析器

```python
import os
from chanlun_ai_minimax import create_minimax_analyzer

api_key = os.environ.get('MINIMAX_API_KEY')
analyzer = create_minimax_analyzer(api_key)
```

### 步骤 3: 分析市场

```python
price_data = {
    'current_price': 152.35,
    'change_pct': 1.25,
    'high': 153.80,
    'low': 150.20,
    'volume': 2850000,
    'vol_change_pct': 15.5,
    'recent_prices': [150.1, 150.5, 151.2, 151.8, 152.0, 151.5, 152.3, 151.9, 152.1, 152.35]
}

technical_indicators = {
    'ma5': 151.8,
    'ma20': 149.2,
    'rsi': 58.5,
    'macd': 0.45,
    'boll_upper': 154.2,
    'boll_lower': 147.8
}

signal = analyzer.analyze_market(
    symbol="600519",
    timeframe="日线",
    price_data=price_data,
    technical_indicators=technical_indicators
)

print(f"操作建议: {signal.action.value}")
print(f"置信度: {signal.confidence.value}")
```

### 步骤 4: 在策略中使用

```python
from chanlun_ai_hybrid import (
    ChanLunAnalyzer,
    AISignalSimulator,
    HybridSignalIntegrator,
    BacktestEngine
)

# 创建 MiniMax AI 模拟器
ai_simulator = AISignalSimulator(
    model_type="minimax",
    api_key=api_key,
    simulator_mode=False
)

# 创建其他组件
chanlun_analyzer = ChanLunAnalyzer(level="笔")
integrator = HybridSignalIntegrator()
backtest_engine = BacktestEngine()

# 运行回测
results = backtest_engine.run_backtest(
    df, chanlun_analyzer, ai_simulator, integrator, "hybrid",
    symbol="600519",
    timeframe="日线"
)
```

## 🔧 配置选项

### MiniMaxAIAnalyzer 配置

```python
analyzer = MiniMaxAIAnalyzer(
    api_key="your-api-key",
    max_retries=3,          # 最大重试次数
    timeout=30,             # 请求超时（秒）
    enable_caching=True,    # 启用缓存
    cache_ttl=300           # 缓存过期时间（秒）
)
```

### AISignalSimulator 配置

```python
ai_simulator = AISignalSimulator(
    model_type="minimax",    # 或 "hybrid"
    api_key="your-api-key",
    simulator_mode=False     # False=使用真实API, True=模拟
)
```

## 📊 输出格式

### AISignal 结构

```python
@dataclass
class AISignal:
    sentiment: SentimentType      # 情绪: 看多/中性/看空
    trend: TrendType              # 趋势: 上涨/震荡/下跌
    action: ActionType            # 操作: 买入/持有/卖出
    confidence: ConfidenceLevel   # 置信度: 高/中/低
    target_price: float           # 目标价
    stop_loss: float             # 止损价
    risk_level: str              # 风险等级
    reasoning: str               # 分析理由
    prompt_tokens: int           # 输入 tokens
    completion_tokens: int       # 输出 tokens
    api_latency_ms: float        # API 延迟
```

## ⚠️ 常见问题

### Q1: API 调用失败

```python
# 检查网络连接
# 检查 API Key 是否正确
# 检查是否有速率限制

analyzer = create_minimax_analyzer(api_key)
stats = analyzer.get_statistics()
print(stats)
```

### Q2: 响应格式错误

```python
# 确保设置了 response_format
payload = {
    "model": "MiniMax-M2.1",
    "response_format": {"type": "json_object"}
}
```

### Q3: 成本过高

```python
# 启用缓存
analyzer = create_minimax_analyzer(
    api_key,
    enable_caching=True,
    cache_ttl=300
)

# 精简 prompt
```

## 📈 最佳实践

1. **使用缓存**: 减少重复调用
2. **错误处理**: 实现重试机制
3. **监控成本**: 定期检查统计
4. **批量处理**: 减少 API 调用次数
5. **日志记录**: 记录每次调用

## 🔗 相关资源

- [MiniMax API 文档](https://api.minimax.chat/docs)
- [缠论介绍](https://zh.wikipedia.org/wiki/缠论)
- [项目 GitHub](https://github.com/your-repo)
