"""
MiniMax AI 缠论策略使用示例
============================

本文件展示如何：
1. 使用 MiniMax AI 进行市场分析
2. 在缠论混合策略中集成 MiniMax
3. 成本估算和优化

使用前准备：
1. 获取 MiniMax API Key: https://api.minimax.chat
2. 安装依赖: pip install requests pandas numpy
3. 设置 API Key

作者: OpenClaw Trading System
日期: 2026-02-19
"""

import sys
import os

# 添加工作目录到路径
sys.path.insert(0, '/home/zjc/.openclaw/workspace')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def check_api_key():
    """检查 API Key 是否已设置"""
    # 从环境变量获取
    api_key = os.environ.get('MINIMAX_API_KEY')
    
    if not api_key:
        print("\n" + "=" * 60)
        print("⚠️  API Key 未设置")
        print("=" * 60)
        print("\n请选择以下方式之一设置 API Key：")
        print("\n1. 环境变量方式（推荐）:")
        print("   export MINIMAX_API_KEY='your-api-key'")
        print("   python examples/minimax_usage.py")
        print("\n2. 直接在代码中设置:")
        print("   API_KEY = 'your-api-key'  # 替换为你的 Key")
        print("\n3. 通过命令行参数:")
        print("   python examples/minimax_usage.py --key your-api-key")
        print("\n获取 API Key: https://api.minimax.chat")
        print("=" * 60 + "\n")
        return None
    
    return api_key


def example_1_basic_minimax_analysis():
    """
    示例1: 基本的 MiniMax AI 市场分析
    """
    print("\n" + "=" * 60)
    print("示例1: 基本的 MiniMax AI 市场分析")
    print("=" * 60)
    
    api_key = check_api_key()
    if not api_key:
        return
    
    try:
        from chanlun_ai_minimax import create_minimax_analyzer, AISignal
        
        # 创建分析器
        analyzer = create_minimax_analyzer(api_key)
        print("✓ MiniMax AI 分析器创建成功")
        
        # 准备市场数据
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
        
        # 分析市场
        print("\n正在调用 MiniMax API...")
        signal = analyzer.analyze_market(
            symbol="600519",
            timeframe="日线",
            price_data=price_data,
            technical_indicators=technical_indicators
        )
        
        # 显示结果
        print("\n【分析结果】")
        print(f"  情绪评级: {signal.sentiment.value}")
        print(f"  趋势判断: {signal.trend.value}")
        print(f"  操作建议: {signal.action.value}")
        print(f"  置信度: {signal.confidence.value}")
        print(f"  目标价: {signal.target_price}")
        print(f"  止损价: {signal.stop_loss}")
        print(f"  风险等级: {signal.risk_level}")
        print(f"  分析理由: {signal.reasoning}")
        
        # 显示 Token 使用情况
        print(f"\n【API 使用统计】")
        print(f"  Prompt Tokens: {signal.prompt_tokens}")
        print(f"  Completion Tokens: {signal.completion_tokens}")
        print(f"  总 Tokens: {signal.total_tokens}")
        print(f"  API 延迟: {signal.api_latency_ms:.0f}ms")
        print(f"  使用模型: {signal.model_name}")
        
    except ImportError as e:
        print(f"✗ 导入错误: {e}")
        print("请确保 chanlun_ai_minimax.py 文件存在")
    except Exception as e:
        print(f"✗ 错误: {e}")


def example_2_hybrid_strategy_with_minimax():
    """
    示例2: 在缠论混合策略中使用 MiniMax
    """
    print("\n" + "=" * 60)
    print("示例2: 在缠论混合策略中使用 MiniMax")
    print("=" * 60)
    
    api_key = check_api_key()
    if not api_key:
        return
    
    try:
        from chanlun_ai_hybrid import (
            generate_sample_data,
            ChanLunAnalyzer,
            AISignalSimulator,
            HybridSignalIntegrator,
            BacktestEngine,
            run_comparison_backtest
        )
        
        print("\n策略配置:")
        print(f"  标的: 600519")
        print(f"  周期: 日线")
        print(f"  初始资金: 100,000")
        print(f"  策略模式: 共振策略 (Hybrid)")
        print(f"  AI模式: MiniMax 真实API")
        
        # 运行回测
        print("\n运行回测...")
        results = run_comparison_backtest(
            symbol="600519",
            timeframe="日线",
            api_key=api_key,
            use_minimax=True,
            start_date="2024-01-01",
            days=500
        )
        
        print("\n✓ 回测完成")
        
    except ImportError as e:
        print(f"✗ 导入错误: {e}")
    except Exception as e:
        print(f"✗ 错误: {e}")


def example_3_cost_estimation():
    """
    示例3: 成本估算
    """
    print("\n" + "=" * 60)
    print("示例3: 成本估算")
    print("=" * 60)
    
    try:
        from chanlun_ai_minimax import estimate_token_cost, MiniMaxAIAnalyzer
        
        print("\n【成本模型】")
        pricing = MiniMaxAIAnalyzer.TOKEN_PRICING
        print(f"  输入: ${pricing['input_tokens_per_million']} / 1M tokens")
        print(f"  输出: ${pricing['output_tokens_per_million']} / 1M tokens")
        
        print("\n【单次调用成本估算】")
        cost = estimate_token_cost(
            prompt_length=350,  # 约 140 tokens
            response_length=200  # 约 80 tokens
        )
        
        print(f"  Prompt Tokens: {cost['prompt_tokens_estimate']}")
        print(f"  Completion Tokens: {cost['completion_tokens_estimate']}")
        print(f"  总 Tokens: {cost['total_tokens_estimate']}")
        print(f"  输入成本: {cost['input_cost_usd']}")
        print(f"  输出成本: {cost['output_cost_usd']}")
        print(f"  单次调用成本: {cost['total_cost_usd']}")
        
        print("\n【批量调用成本】")
        print(f"  100次调用: ${float(cost['total_cost_usd'].strip('$')) * 100:.4f}")
        print(f"  1000次调用: {cost['cost_per_1000_calls']}")
        print(f"  10000次调用: ${float(cost['cost_per_1000_calls'].strip('$')) * 10:.2f}")
        
        print("\n【成本优化策略】")
        print("  1. 启用缓存（减少重复调用成本）")
        print("  2. 精简 prompt（只传递关键数据）")
        print("  3. 限制响应长度（max_tokens=500）")
        print("  4. 使用较低温度（temperature=0.3）")
        print("  5. 批量处理而非单条调用")
        
    except ImportError as e:
        print(f"✗ 导入错误: {e}")


def example_4_batch_analysis():
    """
    示例4: 批量分析
    """
    print("\n" + "=" * 60)
    print("示例4: 批量分析多个标的")
    print("=" * 60)
    
    api_key = check_api_key()
    if not api_key:
        return
    
    try:
        from chanlun_ai_minimax import create_minimax_analyzer
        
        # 创建分析器
        analyzer = create_minimax_analyzer(api_key)
        
        # 多个标的
        symbols = ["600519", "000001", "300750", "600036", "601398"]
        
        # 通用技术指标
        base_indicators = {
            'ma5': 150.0,
            'ma20': 148.0,
            'rsi': 55.0,
            'macd': 0.3,
            'boll_upper': 155.0,
            'boll_lower': 145.0
        }
        
        print(f"\n批量分析 {len(symbols)} 个标的...")
        print("-" * 40)
        
        results = {}
        for i, symbol in enumerate(symbols):
            # 模拟不同价格数据
            price_data = {
                'current_price': 150.0 + np.random.randn() * 10,
                'change_pct': np.random.uniform(-2, 2),
                'high': 155.0,
                'low': 145.0,
                'volume': np.random.randint(1000000, 10000000),
                'vol_change_pct': np.random.uniform(-20, 50),
                'recent_prices': [149 + np.random.randn() for _ in range(10)]
            }
            
            print(f"[{i+1}/{len(symbols)}] 分析 {symbol}...", end=" ")
            
            try:
                signal = analyzer.analyze_market(
                    symbol=symbol,
                    timeframe="日线",
                    price_data=price_data,
                    technical_indicators=base_indicators
                )
                
                results[symbol] = {
                    'action': signal.action.value,
                    'confidence': signal.confidence.value,
                    'sentiment': signal.sentiment.value
                }
                
                print(f"{signal.action.value} ({signal.confidence.value}置信度)")
                
                # 避免触发速率限制
                time.sleep(1)
                
            except Exception as e:
                print(f"✗ 失败: {e}")
                results[symbol] = {'action': '持有', 'error': str(e)}
        
        print("\n【汇总结果】")
        print("-" * 40)
        
        action_counts = {'买入': 0, '持有': 0, '卖出': 0}
        for symbol, result in results.items():
            action = result.get('action', 'N/A')
            action_counts[action] = action_counts.get(action, 0) + 1
            print(f"  {symbol}: {action}")
        
        print(f"\n  总计: 买入 {action_counts.get('买入', 0)} | "
              f"持有 {action_counts.get('持有', 0)} | "
              f"卖出 {action_counts.get('卖出', 0)}")
        
        # 显示统计
        stats = analyzer.get_statistics()
        print(f"\n【API 使用统计】")
        print(f"  总调用次数: {stats['total_calls']}")
        print(f"  成功次数: {stats['success_calls']}")
        print(f"  总成本: {stats['total_cost_usd']}")
        
    except ImportError as e:
        print(f"✗ 导入错误: {e}")


def example_5_real_data_integration():
    """
    示例5: 真实数据集成
    """
    print("\n" + "=" * 60)
    print("示例5: 真实数据集成")
    print("=" * 60)
    
    api_key = check_api_key()
    if not api_key:
        return
    
    print("""
    【真实数据集成说明】
    
    要使用真实市场数据，你可以：
    
    1. 使用 akshare 获取数据:
       import akshare as ak
       stock_df = ak.stock_zh_a_hist(symbol="600519", period="daily")
    
    2. 使用 tushare 获取数据:
       import tushare as ts
       pro = ts.pro_api()
       df = pro.daily(ts_code='600519.SH')
    
    3. 计算技术指标:
       from ta.trend import SMAIndicator, MACD
       from ta.momentum import RSIIndicator
       
       # 示例
       df['ma5'] = SMAIndicator(df['close'], window=5).sma_indicator()
       df['ma20'] = SMAIndicator(df['close'], window=20).sma_indicator()
       df['rsi'] = RSIIndicator(df['close'], window=14).rsi()
    
    4. 构建 price_data 和 technical_indicators:
       
       price_data = {
           'current_price': float(df['close'].iloc[-1]),
           'change_pct': float((df['close'].iloc[-1] - df['close'].iloc[-5]) / df['close'].iloc[-5] * 100),
           'high': float(df['high'].iloc[-1]),
           'low': float(df['low'].iloc[-1]),
           'volume': int(df['volume'].iloc[-1]),
           'vol_change_pct': float((df['volume'].iloc[-1] - df['volume'].iloc[-5:].mean()) / df['volume'].iloc[-5:].mean() * 100),
           'recent_prices': df['close'].iloc[-10:].tolist()
       }
       
       technical_indicators = {
           'ma5': float(df['ma5'].iloc[-1]),
           'ma20': float(df['ma20'].iloc[-1]),
           'rsi': float(df['rsi'].iloc[-1]),
           'macd': float(macd_line),
           'boll_upper': float(boll_upper),
           'boll_lower': float(boll_lower)
       }
    
    5. 调用 AI 分析:
       signal = analyzer.analyze_market(
           symbol="600519",
           timeframe="日线",
           price_data=price_data,
           technical_indicators=technical_indicators
       )
    """)


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("MiniMax AI 缠论策略使用示例")
    print("=" * 60)
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "--key":
            api_key = sys.argv[2] if len(sys.argv) > 2 else None
            if api_key:
                os.environ['MINIMAX_API_KEY'] = api_key
                print(f"✓ API Key 已设置")
            else:
                print("✗ 请提供 API Key")
                return
        elif sys.argv[1] == "--help":
            print("""
    使用方法:
      python examples/minimax_usage.py              # 运行所有示例
      python examples/minimax_usage.py --key xxx    # 设置 API Key
      python examples/minimax_usage.py --example 1  # 运行指定示例
      
    注意事项:
      1. 需要先获取 MiniMax API Key
      2. 确保已安装依赖: pip install requests pandas numpy
      3. 建议先测试模拟模式
            """)
            return
        elif sys.argv[1] == "--example":
            example_num = int(sys.argv[2]) if len(sys.argv) > 2 else 1
            examples = {
                1: example_1_basic_minimax_analysis,
                2: example_2_hybrid_strategy_with_minimax,
                3: example_3_cost_estimation,
                4: example_4_batch_analysis,
                5: example_5_real_data_integration
            }
            if example_num in examples:
                examples[example_num]()
            else:
                print(f"✗ 未找到示例 {example_num}")
            return
    
    # 运行所有示例
    print("\n可运行以下示例:")
    print("  1. 基本 MiniMax AI 分析")
    print("  2. 缠论混合策略集成")
    print("  3. 成本估算")
    print("  4. 批量分析")
    print("  5. 真实数据集成说明")
    
    print("\n运行单个示例:")
    print("  python examples/minimax_usage.py --example 1")
    
    # 检查是否设置了 API Key
    if not os.environ.get('MINIMAX_API_KEY'):
        print("\n⚠️  提示: 未设置 API Key，将跳过需要 API 的示例")
        print("   设置方式: export MINIMAX_API_KEY='your-key'\n")
    
    # 运行不需要 API 的示例
    example_3_cost_estimation()
    
    # 询问用户是否运行其他示例
    print("\n" + "=" * 60)
    choice = input("是否运行其他示例? (y/n): ")
    if choice.lower() == 'y':
        print("\n请选择示例编号 (1-5): ", end="")
        try:
            num = int(input())
            examples = {
                1: example_1_basic_minimax_analysis,
                2: example_2_hybrid_strategy_with_minimax,
                3: example_3_cost_estimation,
                4: example_4_batch_analysis,
                5: example_5_real_data_integration
            }
            if num in examples:
                examples[num]()
        except ValueError:
            print("✗ 无效输入")


if __name__ == "__main__":
    main()
