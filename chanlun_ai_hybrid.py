"""
缠论 + AI共振策略框架
=====================
实现"两者共振时入场"的交易逻辑，结合缠论技术分析与AI情绪/趋势判断

核心思想：
- 当缠论信号与AI信号一致时，产生强共振信号，入场
- 当两者不一致时，过滤信号或谨慎操作
- 当AI高置信时，放大仓位

支持两种AI模式：
1. AISignalSimulator - 基于规则的模拟AI信号
2. MiniMaxAIAnalyzer - 基于真实MiniMax大模型的AI信号

作者: OpenClaw Trading System
日期: 2026-02-19
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Union

# 导入 MiniMax AI 模块（如果可用）
try:
    from chanlun_ai_minimax import (
        MiniMaxAIAnalyzer, 
        create_minimax_analyzer,
        AISignal as MiniMaxAISignal,
        SentimentType,
        TrendType,
        ActionType,
        ConfidenceLevel
    )
    MINIMAX_AVAILABLE = True
except ImportError:
    MINIMAX_AVAILABLE = False
    MiniMaxAIAnalyzer = None
    create_minimax_analyzer = None

# ============== 基础枚举和类定义 ==============

class SignalDirection(Enum):
    """交易信号方向"""
    LONG = "多"      # 买入/做多
    SHORT = "空"     # 卖空/做空
    NEUTRAL = "中立"  # 不操作


class ConfidenceLevel(Enum):
    """置信度级别"""
    HIGH = "高"
    MEDIUM = "中"
    LOW = "低"


class TrendType(Enum):
    """趋势类型"""
    UPTREND = "上涨"
    SIDEWAYS = "震荡"
    DOWNTREND = "下跌"


class SentimentType(Enum):
    """市场情绪"""
    BULLISH = "看多"
    NEUTRAL = "中性"
    BEARISH = "看空"


class ActionType(Enum):
    """操作建议"""
    BUY = "买入"
    HOLD = "持有"
    SELL = "卖出"


# ============== AI信号结构定义 ==============

@dataclass
class AISignal:
    """AI分析信号"""
    sentiment: SentimentType      # 情绪评级
    trend: TrendType              # 趋势判断
    action: ActionType            # 操作建议
    confidence: ConfidenceLevel   # 置信度
    
    # 额外信息
    target_price: Optional[float] = None   # 目标价
    stop_loss: Optional[float] = None   # 止损价
    risk_level: str = "中等"           # 风险等级
    reasoning: str = ""                # 分析理由
    
    def to_dict(self) -> Dict:
        return {
            "sentiment": self.sentiment.value,
            "trend": self.trend.value,
            "action": self.action.value,
            "confidence": self.confidence.value,
            "target_price": self.target_price,
            "stop_loss": self.stop_loss,
            "risk_level": self.risk_level,
            "reasoning": self.reasoning
        }


@dataclass  
class ChanLunSignal:
    """缠论信号"""
    direction: SignalDirection     # 买卖方向
    level: str = "笔"               # 分析级别：笔/线段/中枢
    pattern: str = ""               # 具体形态
    entry_point: Optional[float] = None   # 建议入场点
    stop_loss: Optional[float] = None     # 止损点
    take_profit: Optional[float] = None    # 止盈点
    score: float = 0.5             # 信号强度 0-1
    bi_count: int = 0              # 笔数
    is_confirmed: bool = False     # 是否确认
    
    def to_dict(self) -> Dict:
        return {
            "direction": self.direction.value,
            "level": self.level,
            "pattern": self.pattern,
            "entry_point": self.entry_point,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "score": self.score,
            "bi_count": self.bi_count,
            "is_confirmed": self.is_confirmed
        }


@dataclass
class HybridSignal:
    """共振混合信号"""
    direction: SignalDirection
    confidence: ConfidenceLevel
    resonance_score: float              # 0-1 共振强度
    source: str                   # 信号来源描述
    position_size: float          # 建议仓位 0-1
    risk_adjusted: bool           # 是否经过风险调整
    
    # 组成信号
    chanlun_signal: Optional[ChanLunSignal] = None
    ai_signal: Optional[AISignal] = None
    
    def to_dict(self) -> Dict:
        return {
            "direction": self.direction.value,
            "confidence": self.confidence.value,
            "resonance_score": self.resonance_score,
            "source": self.source,
            "position_size": self.position_size,
            "risk_adjusted": self.risk_adjusted,
            "chanlun_signal": self.chanlun_signal.to_dict() if self.chanlun_signal else None,
            "ai_signal": self.ai_signal.to_dict() if self.ai_signal else None
        }


# ============== 缠论分析模块 ==============

class ChanLunAnalyzer:
    """
    缠论技术分析器
    实现笔、线段、中枢的识别和信号生成
    """
    
    def __init__(self, level: str = "笔"):
        """
        初始化
        
        Args:
            level: 分析级别 ('笔', '线段', '中枢')
        """
        self.level = level
    
    def calculate_ma(self, df: pd.DataFrame, period: int = 5) -> pd.Series:
        """计算移动平均线"""
        return df['close'].rolling(window=period).mean()
    
    def identify_bi(self, df: pd.DataFrame) -> List[Dict]:
        """
        识别笔
        笔的定义：相邻的顶分型和底分型之间构成一笔
        """
        highs = df['high'].values
        lows = df['low'].values
        
        bi_list = []
        for i in range(2, len(df) - 2):
            is_top = (highs[i] > highs[i-1] and highs[i] > highs[i+1] and
                     lows[i] > lows[i-1] and lows[i] > lows[i+1])
            is_bottom = (lows[i] < lows[i-1] and lows[i] < lows[i+1] and
                        highs[i] < highs[i-1] and highs[i] < highs[i+1])
            
            if is_top:
                bi_list.append({'type': 'top', 'index': i, 'price': highs[i]})
            elif is_bottom:
                bi_list.append({'type': 'bottom', 'index': i, 'price': lows[i]})
        
        return bi_list
    
    def calculate_trend(self, df: pd.DataFrame) -> TrendType:
        """判断趋势方向"""
        if len(df) < 20:
            return TrendType.SIDEWAYS
        
        ma5 = self.calculate_ma(df, 5)
        ma20 = self.calculate_ma(df, 20)
        
        current_close = df['close'].iloc[-1]
        current_ma20 = ma20.iloc[-1]
        ma20_slope = (ma20.iloc[-1] - ma20.iloc[-10]) / 10
        
        if current_close > current_ma20 and ma20_slope > 0:
            return TrendType.UPTREND
        elif current_close < current_ma20 and ma20_slope < 0:
            return TrendType.DOWNTREND
        else:
            return TrendType.SIDEWAYS
    
    def generate_signal(self, df: pd.DataFrame) -> ChanLunSignal:
        """生成缠论交易信号"""
        if len(df) < 30:
            return ChanLunSignal(
                direction=SignalDirection.NEUTRAL,
                level=self.level,
                pattern="数据不足"
            )
        
        trend = self.calculate_trend(df)
        bi_list = self.identify_bi(df)
        
        close = df['close'].values
        
        # 计算RSI
        delta = np.diff(close)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-14:])
        avg_loss = np.mean(loss[-14:])
        rs = avg_gain / avg_loss if avg_loss != 0 else 50
        rsi = 100 - (100 / (1 + rs))
        
        # 动量
        momentum = (close[-1] - close[-5]) / close[-5] * 100
        
        # 信号生成
        direction = SignalDirection.NEUTRAL
        pattern = ""
        score = 0.5
        
        if trend == TrendType.UPTREND:
            if rsi < 40:
                direction = SignalDirection.LONG
                pattern = "底背离+上涨趋势"
                score = 0.8
            elif rsi < 60:
                direction = SignalDirection.LONG
                pattern = "趋势回调"
                score = 0.7
        elif trend == TrendType.DOWNTREND:
            if rsi > 60:
                direction = SignalDirection.SHORT
                pattern = "顶背离+下跌趋势"
                score = 0.8
            elif rsi > 40:
                direction = SignalDirection.SHORT
                pattern = "趋势反弹做空"
                score = 0.7
        else:
            if rsi < 30:
                direction = SignalDirection.LONG
                pattern = "震荡区间下沿"
                score = 0.6
            elif rsi > 70:
                direction = SignalDirection.SHORT
                pattern = "震荡区间上沿"
                score = 0.6
        
        if direction != SignalDirection.NEUTRAL:
            if direction == SignalDirection.LONG and momentum > 0:
                score = min(0.95, score + 0.1)
            elif direction == SignalDirection.SHORT and momentum < 0:
                score = min(0.95, score + 0.1)
        
        return ChanLunSignal(
            direction=direction,
            level=self.level,
            pattern=pattern,
            entry_point=close[-1],
            stop_loss=df['low'].iloc[-5:].min() if direction == SignalDirection.LONG else df['high'].iloc[-5:].max(),
            take_profit=close[-1] * 1.05 if direction == SignalDirection.LONG else close[-1] * 0.95,
            score=score,
            bi_count=len(bi_list),
            is_confirmed=score > 0.7
        )


# ============== AI信号模拟器 ==============

class AISignalSimulator:
    """
    AI信号模拟器（基于规则）
    
    提供两种模式：
    1. simulator_mode=True: 使用规则模拟AI信号（无需API调用）
    2. simulator_mode=False: 使用真实MiniMax AI API
    
    Args:
        model_type: 模型类型 ("hybrid" 或 "minimax")
        api_key: MiniMax API Key（当使用真实AI时必需）
        simulator_mode: 是否使用模拟模式
    """
    
    def __init__(self, 
                 model_type: str = "hybrid",
                 api_key: str = None,
                 simulator_mode: bool = True):
        self.model_type = model_type
        self.simulator_mode = simulator_mode
        
        # MiniMax 分析器（仅当使用真实AI时初始化）
        self.minimax_analyzer = None
        if model_type == "minimax" and api_key and not simulator_mode:
            if MINIMAX_AVAILABLE:
                try:
                    from chanlun_ai_minimax import create_minimax_analyzer
                    self.minimax_analyzer = create_minimax_analyzer(api_key)
                    print("✓ MiniMax AI 分析器已初始化（真实模式）")
                except ImportError:
                    print("⚠ MiniMax 模块不可用，切换到模拟模式")
                    self.simulator_mode = True
            else:
                print("⚠ MiniMax 模块不可用，切换到模拟模式")
                self.simulator_mode = True
    
    def analyze_market(self, 
                       df: pd.DataFrame,
                       symbol: str = "DEFAULT",
                       timeframe: str = "日线") -> 'AISignal':
        """
        分析市场生成AI信号
        
        Args:
            df: 价格数据 DataFrame
            symbol: 交易品种代码
            timeframe: 时间周期
        
        Returns:
            AISignal: AI分析信号
        """
        # 构建技术指标
        close = df['close'].values
        volume = df['volume'].values if 'volume' in df.columns else np.ones(len(close))
        
        # 计算技术指标
        ma5 = pd.Series(close).rolling(5).mean().iloc[-1]
        ma20 = pd.Series(close).rolling(20).mean().iloc[-1]
        
        # RSI
        delta = np.diff(close)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-14:])
        avg_loss = np.mean(loss[-14:])
        rs = avg_gain / avg_loss if avg_loss != 0 else 50
        rsi = 100 - (100 / (1 + rs))
        
        # 价格变化
        price_change = (close[-1] - close[-5]) / close[-5] * 100
        volume_change = (volume[-1] - np.mean(volume[-5:])) / np.mean(volume[-5:])
        volatility = np.std(close[-10:]) / np.mean(close[-10:]) * 100
        
        # 准备数据
        price_data = {
            'current_price': close[-1],
            'change_pct': price_change,
            'high': df['high'].iloc[-1],
            'low': df['low'].iloc[-1],
            'volume': volume[-1],
            'vol_change_pct': volume_change * 100,
            'recent_prices': close[-10:].tolist()
        }
        
        technical_indicators = {
            'ma5': ma5,
            'ma20': ma20,
            'rsi': rsi,
            'macd': 0,  # 简化
            'boll_upper': df['close'].rolling(20).mean().iloc[-1] + 2 * np.std(close[-20:]),
            'boll_lower': df['close'].rolling(20).mean().iloc[-1] - 2 * np.std(close[-20:])
        }
        
        # 根据模式选择处理方式
        if self.model_type == "minimax" and not self.simulator_mode and self.minimax_analyzer:
            return self._call_minimax(symbol, timeframe, price_data, technical_indicators)
        else:
            return self._simulate_signal(price_data, technical_indicators)
    
    def _call_minimax(self, 
                      symbol: str,
                      timeframe: str,
                      price_data: Dict,
                      technical_indicators: Dict) -> 'AISignal':
        """
        调用 MiniMax API
        """
        try:
            minimax_signal = self.minimax_analyzer.analyze_market(
                symbol=symbol,
                timeframe=timeframe,
                price_data=price_data,
                technical_indicators=technical_indicators
            )
            
            # 转换 MiniMax 信号格式
            return AISignal(
                sentiment=minimax_signal.sentiment,
                trend=minimax_signal.trend,
                action=minimax_signal.action,
                confidence=minimax_signal.confidence,
                target_price=minimax_signal.target_price,
                stop_loss=minimax_signal.stop_loss,
                risk_level=minimax_signal.risk_level,
                reasoning=minimax_signal.reasoning
            )
        except Exception as e:
            print(f"⚠ MiniMax API调用失败: {e}，使用模拟信号")
            return self._simulate_signal(price_data, technical_indicators)
    
    def _simulate_signal(self, 
                         price_data: Dict,
                         technical_indicators: Dict) -> 'AISignal':
        """
        模拟AI信号（基于规则）
        """
        close = price_data['current_price']
        ma5 = technical_indicators['ma5']
        ma20 = technical_indicators['ma20']
        rsi = technical_indicators['rsi']
        price_change = price_data['change_pct']
        volume_change = price_data['vol_change_pct']
        volatility = np.std(price_data['recent_prices']) / np.mean(price_data['recent_prices']) * 100
        
        # 趋势判断
        if close > ma20 and ma5 > ma20:
            trend = TrendType.UPTREND
        elif close < ma20 and ma5 < ma20:
            trend = TrendType.DOWNTREND
        else:
            trend = TrendType.SIDEWAYS
        
        # 情绪判断
        sentiment_score = 0.5
        if price_change > 3:
            sentiment_score += 0.2
        elif price_change < -3:
            sentiment_score -= 0.2
        elif price_change > 0:
            sentiment_score += 0.1
        else:
            sentiment_score -= 0.1
        
        if volume_change > 0.5:
            sentiment_score += 0.1
        elif volume_change < -0.5:
            sentiment_score -= 0.1
        
        if volatility > 3:
            sentiment_score -= 0.1
        
        if sentiment_score > 0.6:
            sentiment = SentimentType.BULLISH
        elif sentiment_score < 0.4:
            sentiment = SentimentType.BEARISH
        else:
            sentiment = SentimentType.NEUTRAL
        
        # 操作建议
        if trend == TrendType.UPTREND and sentiment == SentimentType.BULLISH:
            action = ActionType.BUY
        elif trend == TrendType.DOWNTREND and sentiment == SentimentType.BEARISH:
            action = ActionType.SELL
        elif sentiment == SentimentType.BULLISH and close > ma5:
            action = ActionType.BUY
        elif sentiment == SentimentType.BEARISH and close < ma5:
            action = ActionType.SELL
        else:
            action = ActionType.HOLD
        
        # 置信度
        confidence_factors = []
        if abs(price_change) > 2:
            confidence_factors.append(0.2)
        else:
            confidence_factors.append(0.1)
        if abs(volume_change) > 0.3:
            confidence_factors.append(0.2)
        if volatility < 2:
            confidence_factors.append(0.2)
        if sentiment_score > 0.7 or sentiment_score < 0.3:
            confidence_factors.append(0.2)
        
        confidence_sum = sum(confidence_factors)
        if confidence_sum >= 0.7:
            confidence = ConfidenceLevel.HIGH
        elif confidence_sum >= 0.4:
            confidence = ConfidenceLevel.MEDIUM
        else:
            confidence = ConfidenceLevel.LOW
        
        # 风险等级
        risk_level = "低" if volatility < 2 else "中等" if volatility < 4 else "高"
        
        # 目标价和止损价
        target_price = close * (1.02 if action == ActionType.BUY else 0.98) if action != ActionType.HOLD else None
        stop_loss = close * (0.97 if action == ActionType.BUY else 1.03) if action != ActionType.HOLD else None
        
        # 分析理由
        reasoning_parts = []
        if trend != TrendType.SIDEWAYS:
            reasoning_parts.append(f"当前{trend.value}走势")
        if sentiment != SentimentType.NEUTRAL:
            reasoning_parts.append(f"市场情绪{sentiment.value}")
        if abs(price_change) > 2:
            reasoning_parts.append(f"近期波动{price_change:.1f}%")
        
        return AISignal(
            sentiment=sentiment,
            trend=trend,
            action=action,
            confidence=confidence,
            target_price=target_price,
            stop_loss=stop_loss,
            risk_level=risk_level,
            reasoning="，".join(reasoning_parts) if reasoning_parts else "市场无明显方向"
        )
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if self.minimax_analyzer:
            return self.minimax_analyzer.get_statistics()
        return {
            "mode": "simulator",
            "total_calls": 0,
            "note": "使用规则模拟，无需API调用"
        }

# ============== 共振信号整合模块 ==============

class HybridSignalIntegrator:
    """共振信号整合器"""
    
    DIRECTION_MAP = {
        SignalDirection.LONG: {'sentiment': SentimentType.BULLISH, 'action': ActionType.BUY},
        SignalDirection.SHORT: {'sentiment': SentimentType.BEARISH, 'action': ActionType.SELL},
        SignalDirection.NEUTRAL: {'sentiment': SentimentType.NEUTRAL, 'action': ActionType.HOLD}
    }
    
    CONFIDENCE_WEIGHTS = {
        ConfidenceLevel.HIGH: 1.0,
        ConfidenceLevel.MEDIUM: 0.6,
        ConfidenceLevel.LOW: 0.3
    }
    
    def __init__(self, 
                 min_resonance_score: float = 0.6,
                 position_multiplier: float = 1.5,
                 conservative_mode: bool = False):
        self.min_resonance_score = min_resonance_score
        self.position_multiplier = position_multiplier
        self.conservative_mode = conservative_mode
    
    def map_direction_to_sentiment(self, direction: SignalDirection) -> SentimentType:
        return self.DIRECTION_MAP.get(direction, {}).get('sentiment', SentimentType.NEUTRAL)
    
    def map_direction_to_action(self, direction: SignalDirection) -> ActionType:
        return self.DIRECTION_MAP.get(direction, {}).get('action', ActionType.HOLD)
    
    def calculate_resonance_score(self, 
                                   chanlun_signal: ChanLunSignal, 
                                   ai_signal: AISignal) -> float:
        """计算共振分数"""
        score = 0.5
        
        chanlun_sentiment = self.map_direction_to_sentiment(chanlun_signal.direction)
        if chanlun_sentiment == ai_signal.sentiment:
            score += 0.3
        elif (chanlun_sentiment == SentimentType.BULLISH and ai_signal.sentiment == SentimentType.NEUTRAL) or \
             (chanlun_sentiment == SentimentType.BEARISH and ai_signal.sentiment == SentimentType.NEUTRAL):
            score += 0.1
        elif (chanlun_sentiment == SentimentType.NEUTRAL and ai_signal.sentiment != SentimentType.NEUTRAL):
            score += 0.1
        else:
            score -= 0.2
        
        # 趋势一致性
        if chanlun_signal.direction == SignalDirection.LONG:
            if ai_signal.trend == TrendType.UPTREND:
                score += 0.15
            elif ai_signal.trend == TrendType.SIDEWAYS:
                score += 0.05
        elif chanlun_signal.direction == SignalDirection.SHORT:
            if ai_signal.trend == TrendType.DOWNTREND:
                score += 0.15
            elif ai_signal.trend == TrendType.SIDEWAYS:
                score += 0.05
        
        # 操作一致性
        chanlun_action = self.map_direction_to_action(chanlun_signal.direction)
        if chanlun_action == ai_signal.action:
            score += 0.2
        elif (chanlun_action == ActionType.BUY and ai_signal.action == ActionType.HOLD) or \
             (chanlun_action == ActionType.SELL and ai_signal.action == ActionType.HOLD):
            score += 0.1
        
        # AI置信度加权
        ai_confidence_weight = self.CONFIDENCE_WEIGHTS.get(ai_signal.confidence, 0.5)
        score = score * 0.7 + ai_confidence_weight * 0.3
        
        return max(0, min(1, score))
    
    def integrate_signals(self, 
                          chanlun_signal: ChanLunSignal, 
                          ai_signal: AISignal) -> HybridSignal:
        """整合缠论和AI信号"""
        resonance_score = self.calculate_resonance_score(chanlun_signal, ai_signal)
        chanlun_sentiment = self.map_direction_to_sentiment(chanlun_signal.direction)
        
        if chanlun_signal.direction == SignalDirection.NEUTRAL:
            direction = SignalDirection.NEUTRAL
            source = "无缠论信号"
        elif chanlun_sentiment == ai_signal.sentiment:
            direction = chanlun_signal.direction
            source = "缠论+AI共振"
        elif (chanlun_sentiment == SentimentType.BULLISH and ai_signal.sentiment == SentimentType.NEUTRAL) or \
             (chanlun_sentiment == SentimentType.BEARISH and ai_signal.sentiment == SentimentType.NEUTRAL):
            direction = chanlun_signal.direction
            source = "缠论主导，AI中性"
        else:
            if self.conservative_mode:
                direction = SignalDirection.NEUTRAL
                source = "信号冲突（保守模式过滤）"
            else:
                direction = chanlun_signal.direction
                source = "缠论信号，AI反向"
        
        if resonance_score >= 0.8:
            confidence = ConfidenceLevel.HIGH
        elif resonance_score >= 0.5:
            confidence = ConfidenceLevel.MEDIUM
        else:
            confidence = ConfidenceLevel.LOW
        
        base_position = 0.5
        
        if direction == SignalDirection.NEUTRAL:
            position = 0
        elif ai_signal.confidence == ConfidenceLevel.HIGH and direction == chanlun_signal.direction:
            position = base_position * self.position_multiplier
        else:
            position = base_position
        
        if self.conservative_mode and direction != SignalDirection.NEUTRAL:
            position *= 0.7
        
        position = min(1.0, max(0, position))
        
        return HybridSignal(
            direction=direction,
            confidence=confidence,
            resonance_score=resonance_score,
            source=source,
            position_size=position,
            risk_adjusted=self.conservative_mode,
            chanlun_signal=chanlun_signal,
            ai_signal=ai_signal
        )


# ============== 回测模块 ==============

class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, 
                 initial_capital: float = 100000,
                 transaction_fee: float = 0.001,
                 slippage: float = 0.001):
        self.initial_capital = initial_capital
        self.transaction_fee = transaction_fee
        self.slippage = slippage
    
    def run_backtest(self, 
                     df: pd.DataFrame,
                     chanlun_analyzer: ChanLunAnalyzer,
                     ai_simulator: AISignalSimulator,
                     integrator: HybridSignalIntegrator,
                     strategy_type: str = "hybrid",
                     symbol: str = "DEFAULT",
                     timeframe: str = "日线") -> Dict:
        """运行回测"""
        capital = self.initial_capital
        position = 0
        position_type = None
        
        trades = []
        equity_curve = [capital]
        signals = []
        
        for i in range(30, len(df)):
            window = df.iloc[:i+1]
            
            if strategy_type == "chanlun_only":
                chanlun_signal = chanlun_analyzer.generate_signal(window)
                signal = HybridSignal(
                    direction=chanlun_signal.direction,
                    confidence=ConfidenceLevel.MEDIUM,
                    resonance_score=chanlun_signal.score,
                    source="纯缠论",
                    position_size=0.5,
                    risk_adjusted=False,
                    chanlun_signal=chanlun_signal
                )
            elif strategy_type == "ai_only":
                ai_signal = ai_simulator.analyze_market(window, symbol, timeframe)
                direction_map = {
                    ActionType.BUY: SignalDirection.LONG,
                    ActionType.SELL: SignalDirection.SHORT,
                    ActionType.HOLD: SignalDirection.NEUTRAL
                }
                signal = HybridSignal(
                    direction=direction_map.get(ai_signal.action, SignalDirection.NEUTRAL),
                    confidence=ai_signal.confidence,
                    resonance_score=self._ai_confidence_to_score(ai_signal.confidence),
                    source="纯AI",
                    position_size=0.5,
                    risk_adjusted=False,
                    ai_signal=ai_signal
                )
            else:
                chanlun_signal = chanlun_analyzer.generate_signal(window)
                ai_signal = ai_simulator.analyze_market(window, symbol, timeframe)
                signal = integrator.integrate_signals(chanlun_signal, ai_signal)
            
            signals.append({
                'date': df.index[i] if hasattr(df.index, '__getitem__') else i,
                'signal': signal
            })
            
            current_price = df['close'].iloc[i]
            
            if signal.direction == SignalDirection.LONG and position == 0:
                trade_capital = capital * signal.position_size
                shares = (trade_capital * (1 - self.transaction_fee)) / (current_price * (1 + self.slippage))
                cost = shares * current_price * (1 + self.slippage)
                capital -= cost
                position = shares
                position_type = 'long'
                trades.append({
                    'date': i,
                    'type': 'buy',
                    'price': current_price * (1 + self.slippage),
                    'shares': shares,
                    'reason': signal.source
                })
                
            elif signal.direction == SignalDirection.SHORT and position == 0:
                trade_capital = capital * signal.position_size
                shares = (trade_capital * (1 - self.transaction_fee)) / (current_price * (1 - self.slippage))
                margin = shares * current_price * 0.5
                capital -= margin
                position = shares
                position_type = 'short'
                trades.append({
                    'date': i,
                    'type': 'sell_short',
                    'price': current_price * (1 - self.slippage),
                    'shares': shares,
                    'reason': signal.source
                })
                
            elif signal.direction == SignalDirection.NEUTRAL and position != 0:
                if position_type == 'long':
                    revenue = position * current_price * (1 - self.transaction_fee - self.slippage)
                    capital += revenue
                else:
                    buy_cost = position * current_price * (1 + self.transaction_fee + self.slippage)
                    capital = capital + margin - buy_cost
                    capital += margin
                trades.append({
                    'date': i,
                    'type': 'close',
                    'price': current_price,
                    'pnl': revenue if position_type == 'long' else margin - buy_cost
                })
                position = 0
                position_type = None
            
            if position > 0:
                if position_type == 'long':
                    equity = capital + position * current_price
                else:
                    equity = capital + margin + (position * (df['close'].iloc[i-1] - current_price))
            else:
                equity = capital
            equity_curve.append(equity)
        
        total_return = (equity_curve[-1] - self.initial_capital) / self.initial_capital * 100
        
        buy_trades = [t for t in trades if t['type'] in ['buy', 'sell_short']]
        close_trades = [t for t in trades if t['type'] == 'close']
        
        winning_trades = 0
        if close_trades:
            for t in close_trades:
                if t.get('pnl', 0) > 0:
                    winning_trades += 1
            win_rate = winning_trades / len(close_trades) * 100 if len(close_trades) > 0 else 0
        else:
            win_rate = 0
        
        peak = equity_curve[0]
        max_drawdown = 0
        for equity in equity_curve:
            if equity > peak:
                peak = equity
            drawdown = (peak - equity) / peak * 100
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        return {
            'strategy_type': strategy_type,
            'total_return': total_return,
            'win_rate': win_rate,
            'total_trades': len(buy_trades),
            'winning_trades': winning_trades,
            'max_drawdown': max_drawdown,
            'final_capital': equity_curve[-1],
            'equity_curve': equity_curve,
            'trades': trades,
            'signals': signals
        }
    
    def _ai_confidence_to_score(self, confidence: ConfidenceLevel) -> float:
        return {ConfidenceLevel.HIGH: 0.9, ConfidenceLevel.MEDIUM: 0.6, ConfidenceLevel.LOW: 0.3}.get(confidence, 0.5)


# ============== 数据生成和回测执行 ==============

def generate_sample_data(start_date: str = "2024-01-01", days: int = 500) -> pd.DataFrame:
    """生成模拟市场数据"""
    np.random.seed(42)
    dates = pd.date_range(start=start_date, periods=days, freq='D')
    
    initial_price = 100
    returns = np.random.normal(0.0005, 0.02, days)
    close_prices = initial_price * np.cumprod(1 + returns)
    
    high_prices = close_prices * (1 + np.abs(np.random.normal(0, 0.015, days)))
    low_prices = close_prices * (1 - np.abs(np.random.normal(0, 0.015, days)))
    open_prices = np.roll(close_prices, 1)
    open_prices[0] = close_prices[0]
    volumes = np.random.randint(1000000, 10000000, days)
    
    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volumes
    }, index=dates)
    
    return df


def run_comparison_backtest(symbol: str = "600519",
                            timeframe: str = "日线",
                            api_key: str = None,
                            use_minimax: bool = False,
                            start_date: str = "2024-01-01", 
                            days: int = 500) -> Dict:
    """
    运行策略对比回测
    
    Args:
        symbol: 交易品种代码
        timeframe: 时间周期
        api_key: MiniMax API Key（当 use_minimax=True 时必需）
        use_minimax: 是否使用真实 MiniMax AI
        start_date: 回测开始日期
        days: 回测天数
    """
    print("=" * 60)
    print(f"缠论 + AI 共振策略 回测对比")
    print(f"标的: {symbol} | 周期: {timeframe}")
    if use_minimax:
        print("AI模式: MiniMax 真实API")
    else:
        print("AI模式: 规则模拟")
    print("=" * 60)
    
    print("\n[1] 生成模拟市场数据...")
    df = generate_sample_data(start_date=start_date, days=days)
    print(f"    数据范围: {df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')}")
    print(f"    数据点数: {len(df)}")
    
    print("\n[2] 初始化策略组件...")
    chanlun_analyzer = ChanLunAnalyzer(level="笔")
    
    # 选择 AI 模式
    if use_minimax and api_key:
        print(f"    使用 MiniMax AI（真实API模式）")
        ai_simulator = AISignalSimulator(
            model_type="minimax",
            api_key=api_key,
            simulator_mode=False
        )
    else:
        print(f"    使用规则模拟AI")
        ai_simulator = AISignalSimulator(
            model_type="hybrid",
            simulator_mode=True
        )
    
    integrator = HybridSignalIntegrator(
        min_resonance_score=0.6,
        position_multiplier=1.5,
        conservative_mode=False
    )
    backtest_engine = BacktestEngine(
        initial_capital=100000,
        transaction_fee=0.001,
        slippage=0.001
    )
    
    print("\n[3] 运行回测...")
    
    print("\n    运行【共振策略】...")
    hybrid_result = backtest_engine.run_backtest(
        df, chanlun_analyzer, ai_simulator, integrator, "hybrid",
        symbol=symbol, timeframe=timeframe
    )
    
    print("\n    运行【纯缠论策略】...")
    chanlun_result = backtest_engine.run_backtest(
        df, chanlun_analyzer, ai_simulator, integrator, "chanlun_only",
        symbol=symbol, timeframe=timeframe
    )
    
    print("\n    运行【纯AI策略】...")
    ai_result = backtest_engine.run_backtest(
        df, chanlun_analyzer, ai_simulator, integrator, "ai_only",
        symbol=symbol, timeframe=timeframe
    )
    
    # 打印对比结果
    print("\n" + "=" * 60)
    print("回测结果对比")
    print("=" * 60)
    
    results = [hybrid_result, chanlun_result, ai_result]
    names = ["共振策略(Hybrid)", "纯缠论策略(ChanLun)", "纯AI策略(AI Only)"]
    
    print(f"\n{'策略名称':<20} {'总收益%':<12} {'胜率%':<10} {'交易次数':<10} {'最大回撤%':<12}")
    print("-" * 64)
    
    for result, name in zip(results, names):
        print(f"{name:<20} {result['total_return']:>10.2f}% {result['win_rate']:>8.2f}% "
              f"{result['total_trades']:>8} {result['max_drawdown']:>10.2f}%")
    
    # 详细分析
    print("\n" + "=" * 60)
    print("策略有效性评估")
    print("=" * 60)
    
    hybrid_vs_chanlun = hybrid_result['total_return'] - chanlun_result['total_return']
    hybrid_vs_ai = hybrid_result['total_return'] - ai_result['total_return']
    
    print(f"\n【收益对比】")
    print(f"    共振 vs 纯缠论: {hybrid_vs_chanlun:+.2f}%")
    print(f"    共振 vs 纯AI:   {hybrid_vs_ai:+.2f}%")
    
    print(f"\n【胜率对比】")
    print(f"    共振策略胜率: {hybrid_result['win_rate']:.2f}%")
    print(f"    纯缠论胜率:   {chanlun_result['win_rate']:.2f}%")
    print(f"    纯AI胜率:     {ai_result['win_rate']:.2f}%")
    
    # 信号过滤效果
    resonance_signals = sum(1 for s in hybrid_result['signals'] if '共振' in s['signal'].source)
    filtered_signals = sum(1 for s in hybrid_result['signals'] if '过滤' in s['signal'].source or '冲突' in s['signal'].source)
    
    print(f"\n【信号过滤效果】")
    print(f"    共振信号数: {resonance_signals}")
    print(f"    过滤信号数: {filtered_signals}")
    print(f"    过滤率:     {filtered_signals/len(hybrid_result['signals'])*100:.1f}%")
    
    # 共振强度分布
    high_resonance = sum(1 for s in hybrid_result['signals'] if s['signal'].resonance_score >= 0.8)
    medium_resonance = sum(1 for s in hybrid_result['signals'] if 0.5 <= s['signal'].resonance_score < 0.8)
    low_resonance = sum(1 for s in hybrid_result['signals'] if s['signal'].resonance_score < 0.5)
    
    print(f"\n【共振强度分布】")
    print(f"    高共振(≥0.8): {high_resonance} ({high_resonance/len(hybrid_result['signals'])*100:.1f}%)")
    print(f"    中共振(0.5-0.8): {medium_resonance} ({medium_resonance/len(hybrid_result['signals'])*100:.1f}%)")
    print(f"    低共振(<0.5): {low_resonance} ({low_resonance/len(hybrid_result['signals'])*100:.1f}%)")
    
    # 结论
    print("\n" + "=" * 60)
    print("结论与建议")
    print("=" * 60)
    
    if hybrid_result['total_return'] > chanlun_result['total_return'] and \
       hybrid_result['total_return'] > ai_result['total_return']:
        print("\n✓ 共振策略表现优于单一策略")
        print("  说明多维度信号整合能够提高策略效果")
    
    if hybrid_result['max_drawdown'] < chanlun_result['max_drawdown'] and \
       hybrid_result['max_drawdown'] < ai_result['max_drawdown']:
        print("\n✓ 共振策略回撤更小")
        print("  说明信号过滤机制有效降低了风险")
    
    if hybrid_result['win_rate'] > chanlun_result['win_rate'] and \
       hybrid_result['win_rate'] > ai_result['win_rate']:
        print("\n✓ 共振策略胜率更高")
        print("  说明信号共振提高了交易质量")
    
    print("\n【策略优化建议】")
    print("  1. 可考虑在保守模式下进一步提高过滤标准")
    print("  2. AI高置信时的仓位放大可动态调整")
    print("  3. 可引入机器学习优化共振权重")
    
    return {
        'hybrid': hybrid_result,
        'chanlun_only': chanlun_result,
        'ai_only': ai_result
    }


if __name__ == "__main__":
    # 选择运行模式
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--minimax":
        # 使用 MiniMax 真实 API
        API_KEY = sys.argv[2] if len(sys.argv) > 2 else None
        if not API_KEY:
            print("错误: 使用 MiniMax 模式需要提供 API Key")
            print("用法: python chanlun_ai_hybrid.py --minimax <API_KEY>")
            sys.exit(1)
        print("=" * 60)
        print("使用 MiniMax AI 真实API模式")
        print("=" * 60)
        results = run_comparison_backtest(
            symbol="600519",
            timeframe="日线",
            api_key=API_KEY,
            use_minimax=True
        )
    else:
        # 使用模拟模式（默认）
        print("=" * 60)
        print("使用规则模拟AI模式（默认）")
        print("如需使用真实MiniMax API，请运行:")
        print("  python chanlun_ai_hybrid.py --minimax <API_KEY>")
        print("=" * 60)
        results = run_comparison_backtest()


# ============== 使用示例 ==============

def example_minimax_usage():
    """
    MiniMax AI 使用示例
    
    说明：
    1. 先在 https://api.minimax.chat 注册获取 API Key
    2. 安装依赖: pip install requests
    3. 运行示例代码
    """
    print("\n" + "=" * 60)
    print("MiniMax AI 使用示例")
    print("=" * 60)
    
    # 方式1: 直接使用 MiniMax 分析器
    print("\n【方式1】直接使用 MiniMax 分析器")
    print("-" * 40)
    
    if not MINIMAX_AVAILABLE:
        print("错误: chanlun_ai_minimax.py 模块不可用")
        return
    
    API_KEY = "your-api-key-here"  # 替换为真实的 API Key
    
    try:
        analyzer = create_minimax_analyzer(API_KEY)
        
        # 示例市场数据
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
        signal = analyzer.analyze_market(
            symbol="600519",
            timeframe="日线",
            price_data=price_data,
            technical_indicators=technical_indicators
        )
        
        print(f"分析结果:")
        print(f"  情绪: {signal.sentiment.value}")
        print(f"  趋势: {signal.trend.value}")
        print(f"  操作: {signal.action.value}")
        print(f"  置信度: {signal.confidence.value}")
        print(f"  目标价: {signal.target_price}")
        print(f"  止损价: {signal.stop_loss}")
        print(f"  风险等级: {signal.risk_level}")
        print(f"  分析理由: {signal.reasoning}")
        
        # 查看统计
        stats = analyzer.get_statistics()
        print(f"\nAPI统计:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
            
    except Exception as e:
        print(f"错误: {e}")
    
    # 方式2: 在混合策略中使用
    print("\n【方式2】在混合策略中使用 MiniMax")
    print("-" * 40)
    
    print("""
    # 初始化策略
    from chanlun_ai_hybrid import (
        ChanLunAnalyzer, 
        AISignalSimulator, 
        HybridSignalIntegrator,
        BacktestEngine
    )
    
    # 创建 MiniMax AI 模拟器
    ai_simulator = AISignalSimulator(
        model_type="minimax",      # 使用 MiniMax
        api_key="your-api-key",   # 你的 API Key
        simulator_mode=False       # 使用真实 API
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
    """)


def example_cost_estimation():
    """
    成本估算示例
    """
    print("\n" + "=" * 60)
    print("MiniMax API 成本估算")
    print("=" * 60)
    
    from chanlun_ai_minimax import estimate_token_cost
    
    # 估算单次调用成本
    cost = estimate_token_cost(
        prompt_length=350,  # 约 140 tokens
        response_length=200   # 约 80 tokens
    )
    
    print(f"\n单次调用估算:")
    print(f"  Prompt tokens: {cost['prompt_tokens_estimate']}")
    print(f"  Completion tokens: {cost['completion_tokens_estimate']}")
    print(f"  总 tokens: {cost['total_tokens_estimate']}")
    print(f"  输入成本: {cost['input_cost_usd']}")
    print(f"  输出成本: {cost['output_cost_usd']}")
    print(f"  总成本: {cost['total_cost_usd']}")
    print(f"  1000次调用: {cost['cost_per_1000_calls']}")
    
    print(f"\n成本优化建议:")
    print(f"  1. 启用缓存（5分钟TTL），减少重复调用")
    print(f"  2. 使用较低的 temperature (0.3) 稳定输出")
    print(f"  3. 限制 max_tokens (500) 控制响应长度")
    print(f"  4. 只传递必要的关键数据，减少 prompt 长度")
