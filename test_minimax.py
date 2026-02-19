#!/usr/bin/env python3
"""
MiniMax AI 接入测试脚本
======================
验证所有组件是否正常工作

使用方法:
    python test_minimax.py [--key API_KEY]
"""

import sys
import os
sys.path.insert(0, '/home/zjc/.openclaw/workspace')

from datetime import datetime


def test_imports():
    """测试模块导入"""
    print("\n[1/5] 测试模块导入...")
    
    try:
        from chanlun_ai_minimax import (
            MiniMaxAIAnalyzer,
            create_minimax_analyzer,
            AISignal,
            SentimentType,
            TrendType,
            ActionType,
            ConfidenceLevel,
            estimate_token_cost
        )
        print("    ✓ chanlun_ai_minimax.py 导入成功")
    except ImportError as e:
        print(f"    ✗ chanlun_ai_minimax.py 导入失败: {e}")
        return False
    
    try:
        from chanlun_ai_hybrid import (
            ChanLunAnalyzer,
            AISignalSimulator,
            HybridSignalIntegrator,
            BacktestEngine,
            run_comparison_backtest
        )
        print("    ✓ chanlun_ai_hybrid.py 导入成功")
    except ImportError as e:
        print(f"    ✗ chanlun_ai_hybrid.py 导入失败: {e}")
        return False
    
    return True


def test_cost_estimation():
    """测试成本估算"""
    print("\n[2/5] 测试成本估算...")
    
    try:
        from chanlun_ai_minimax import estimate_token_cost
        
        cost = estimate_token_cost(prompt_length=350, response_length=200)
        
        assert 'total_tokens_estimate' in cost
        assert 'total_cost_usd' in cost
        assert 'cost_per_1000_calls' in cost
        
        print(f"    ✓ 成本估算功能正常")
        print(f"      单次调用: {cost['total_tokens_estimate']} tokens, {cost['total_cost_usd']}")
        print(f"      1000次: {cost['cost_per_1000_calls']}")
        
        return True
    except Exception as e:
        print(f"    ✗ 成本估算测试失败: {e}")
        return False


def test_data_structures():
    """测试数据结构"""
    print("\n[3/5] 测试数据结构...")
    
    try:
        from chanlun_ai_minimax import (
            AISignal,
            SentimentType,
            TrendType,
            ActionType,
            ConfidenceLevel
        )
        
        # 创建测试信号
        signal = AISignal(
            sentiment=SentimentType.BULLISH,
            trend=TrendType.UPTREND,
            action=ActionType.BUY,
            confidence=ConfidenceLevel.HIGH,
            target_price=155.0,
            stop_loss=148.0,
            risk_level="中等",
            reasoning="测试信号",
            prompt_tokens=140,
            completion_tokens=80,
            total_tokens=220,
            api_latency_ms=150.5
        )
        
        # 验证属性
        assert signal.sentiment == SentimentType.BULLISH
        assert signal.trend == TrendType.UPTREND
        assert signal.action == ActionType.BUY
        assert signal.confidence == ConfidenceLevel.HIGH
        assert signal.total_tokens == 220
        
        # 测试 to_dict
        signal_dict = signal.to_dict()
        assert 'sentiment' in signal_dict
        assert 'token_usage' in signal_dict
        
        print("    ✓ 数据结构测试通过")
        return True
        
    except Exception as e:
        print(f"    ✗ 数据结构测试失败: {e}")
        return False


def test_simulator_mode():
    """测试模拟模式"""
    print("\n[4/5] 测试模拟模式...")
    
    try:
        import pandas as pd
        import numpy as np
        from chanlun_ai_hybrid import AISignalSimulator
        from chanlun_ai_hybrid import (
            SentimentType, TrendType, ActionType, ConfidenceLevel
        )
        
        # 创建模拟器（模拟模式 - 默认）
        simulator = AISignalSimulator(model_type="hybrid")
        
        # 生成测试数据
        np.random.seed(42)
        dates = pd.date_range(start="2024-01-01", periods=100, freq='D')
        close_prices = 100 + np.cumsum(np.random.normal(0, 1, 100))
        
        df = pd.DataFrame({
            'open': close_prices,
            'high': close_prices * 1.02,
            'low': close_prices * 0.98,
            'close': close_prices,
            'volume': np.random.randint(1000000, 10000000, 100)
        }, index=dates)
        
        # 分析市场
        signal = simulator.analyze_market(df, "600519", "日线")
        
        # 验证结果
        assert signal.sentiment in [SentimentType.BULLISH, SentimentType.NEUTRAL, SentimentType.BEARISH]
        assert signal.trend in [TrendType.UPTREND, TrendType.SIDEWAYS, TrendType.DOWNTREND]
        assert signal.action in [ActionType.BUY, ActionType.HOLD, ActionType.SELL]
        assert signal.confidence in [ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM, ConfidenceLevel.LOW]
        
        print("    ✓ 模拟模式测试通过")
        print(f"      情绪: {signal.sentiment.value}, 趋势: {signal.trend.value}")
        print(f"      操作: {signal.action.value}, 置信度: {signal.confidence.value}")
        
        return True
        
    except Exception as e:
        print(f"    ✗ 模拟模式测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_minimax_mode():
    """测试 MiniMax 模式（需要 API Key）"""
    print("\n[5/5] 测试 MiniMax 模式...")
    
    api_key = os.environ.get('MINIMAX_API_KEY')
    
    if not api_key:
        print("    ⚠ 跳过（MINIMAX_API_KEY 未设置）")
        print("    设置方式: export MINIMAX_API_KEY='your-key'")
        return None
    
    try:
        from chanlun_ai_hybrid import AISignalSimulator
        
        # 创建模拟器（真实 MiniMax 模式）
        simulator = AISignalSimulator(
            model_type="minimax",
            api_key=api_key,
            simulator_mode=False
        )
        
        # 检查统计信息
        stats = simulator.get_statistics()
        print(f"    ✓ MiniMax 分析器初始化成功")
        print(f"      模式: {stats.get('mode', 'unknown')}")
        
        return True
        
    except Exception as e:
        print(f"    ✗ MiniMax 模式测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("=" * 60)
    print("MiniMax AI 接入测试")
    print("=" * 60)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = []
    
    # 运行测试
    results.append(("模块导入", test_imports()))
    results.append(("成本估算", test_cost_estimation()))
    results.append(("数据结构", test_data_structures()))
    results.append(("模拟模式", test_simulator_mode()))
    results.append(("MiniMax 模式", test_minimax_mode()))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    passed = 0
    failed = 0
    skipped = 0
    
    for name, result in results:
        if result is True:
            status = "✓ 通过"
            passed += 1
        elif result is False:
            status = "✗ 失败"
            failed += 1
        else:
            status = "⚠ 跳过"
            skipped += 1
        print(f"  {name:<20} {status}")
    
    print("-" * 60)
    print(f"  总计: {passed} 通过, {failed} 失败, {skipped} 跳过")
    
    if failed == 0:
        print("\n✓ 所有测试通过！")
        return 0
    else:
        print(f"\n✗ {failed} 项测试失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
