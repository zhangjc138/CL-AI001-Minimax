"""
MiniMax AI 缠论信号生成器
=====================
使用 MiniMax 大模型进行市场分析和信号生成

功能：
- 调用 MiniMax API 进行市场分析
- 结构化 prompt 设计
- JSON 响应解析
- Token 优化策略

作者: OpenClaw Trading System
日期: 2026-02-19
"""

import requests
import json
import time
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Union
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
    
    # Token 使用统计
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    # API调用信息
    api_latency_ms: float = 0.0
    model_name: str = "MiniMax-M2.1"
    
    def to_dict(self) -> Dict:
        return {
            "sentiment": self.sentiment.value,
            "trend": self.trend.value,
            "action": self.action.value,
            "confidence": self.confidence.value,
            "target_price": self.target_price,
            "stop_loss": self.stop_loss,
            "risk_level": self.risk_level,
            "reasoning": self.reasoning,
            "token_usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens
            },
            "api_latency_ms": self.api_latency_ms,
            "model_name": self.model_name
        }


class MiniMaxAIAnalyzer:
    """
    MiniMax AI 市场分析器
    
    特点：
    - 结构化 prompt 设计
    - Token 优化策略
    - JSON 响应解析
    - 错误处理和重试机制
    """
    
    # API 配置
    API_URL = "https://api.minimax.chat/v1/text/chatcompletion_v2"
    MODEL_NAME = "MiniMax-M2.1"
    
    # Token 价格（参考价格，实际以官方为准）
    # MiniMax-M2.1 定价（假设价格，实际需要查阅官方定价）
    TOKEN_PRICING = {
        "input_tokens_per_million": 0.5,  # $0.5 per 1M input tokens
        "output_tokens_per_million": 1.5,  # $1.5 per 1M output tokens
    }
    
    def __init__(self, 
                 api_key: str,
                 max_retries: int = 3,
                 timeout: int = 30,
                 enable_caching: bool = True,
                 cache_ttl: int = 300):
        """
        初始化 MiniMax AI 分析器
        
        Args:
            api_key: MiniMax API Key
            max_retries: 最大重试次数
            timeout: 请求超时时间（秒）
            enable_caching: 是否启用缓存
            cache_ttl: 缓存过期时间（秒）
        """
        self.api_key = api_key
        self.max_retries = max_retries
        self.timeout = timeout
        self.enable_caching = enable_caching
        self.cache_ttl = cache_ttl
        
        # 缓存：存储近期分析结果
        self._cache: Dict[str, Tuple[AISignal, float]] = {}
        
        # 统计信息
        self._stats = {
            "total_calls": 0,
            "success_calls": 0,
            "failed_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cost_usd": 0.0
        }
    
    def _get_cache_key(self, symbol: str, timeframe: str) -> str:
        """生成缓存键"""
        return f"{symbol}_{timeframe}_{datetime.now().strftime('%Y%m%d%H')}"
    
    def _get_cached_result(self, cache_key: str) -> Optional[AISignal]:
        """获取缓存结果"""
        if not self.enable_caching:
            return None
        
        if cache_key in self._cache:
            signal, timestamp = self._cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                logger.info(f"缓存命中: {cache_key}")
                return signal
            else:
                del self._cache[cache_key]
        return None
    
    def _set_cached_result(self, cache_key: str, signal: AISignal):
        """设置缓存结果"""
        if self.enable_caching:
            self._cache[cache_key] = (signal, time.time())
    
    def _build_prompt(self, 
                      symbol: str,
                      timeframe: str,
                      price_data: Dict,
                      technical_indicators: Dict) -> str:
        """
        构建结构化 prompt
        
        优化策略：
        1. 精简的系统提示
        2. 压缩的历史数据（只提供关键统计）
        3. 明确的输出格式要求
        4. 减少冗余描述
        
        预计 prompt tokens: ~200-400
        """
        # 提取关键信息（减少数据量）
        recent_prices = price_data.get('recent_prices', [])[-10:]  # 只取最近10个
        price_stats = {
            'current': price_data.get('current_price', 0),
            'change_pct': price_data.get('change_pct', 0),
            'high': price_data.get('high', 0),
            'low': price_data.get('low', 0),
            'volume': price_data.get('volume', 0),
            'vol_change_pct': price_data.get('vol_change_pct', 0)
        }
        
        # 精简技术指标
        tech_summary = {
            'ma5': technical_indicators.get('ma5', 0),
            'ma20': technical_indicators.get('ma20', 0),
            'rsi': technical_indicators.get('rsi', 50),
            'macd': technical_indicators.get('macd', 0),
            'boll_upper': technical_indicators.get('boll_upper', 0),
            'boll_lower': technical_indicators.get('boll_lower', 0)
        }
        
        # 构建简洁的 prompt
        prompt = f"""你是专业的量化交易分析师。请分析{symbol}（{timeframe}级别）的市场情况。

**关键数据：**
- 当前价: {price_stats['current']:.2f} ({price_stats['change_pct']:+.2f}%)
- 振幅: {price_stats['low']:.2f}-{price_stats['high']:.2f}
- 成交量: {price_stats['volume']:.0f} ({price_stats['vol_change_pct']:+.1f}%)

**技术指标：**
- MA5/MA20: {tech_summary['ma5']:.2f}/{tech_summary['ma20']:.2f}
- RSI: {tech_summary['rsi']:.1f}
- MACD: {tech_summary['macd']:.4f}
- BOLL: {tech_summary['boll_lower']:.2f}-{tech_summary['boll_upper']:.2f}

请JSON格式输出分析结果：
{{
    "sentiment": "看多/中性/看空",
    "trend": "上涨/震荡/下跌", 
    "action": "买入/持有/卖出",
    "confidence": "高/中/低",
    "target_price": 0,
    "stop_loss": 0,
    "risk_level": "低/中等/高",
    "reasoning": "简要分析理由（50字内）"
}}

只输出JSON，不要其他内容。"""
        
        return prompt
    
    def _parse_response(self, response_text: str) -> Dict:
        """
        解析 AI 响应
        
        策略：
        1. 尝试直接解析 JSON
        2. 提取 JSON 代码块
        3. 容错处理
        """
        try:
            # 尝试直接解析
            return json.loads(response_text)
        except json.JSONDecodeError:
            # 尝试提取 JSON 代码块
            import re
            json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response_text)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            
            # 尝试提取花括号内容
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            if start != -1 and end > 0:
                try:
                    return json.loads(response_text[start:end])
                except json.JSONDecodeError:
                    pass
            
            # 最后尝试：清理并解析
            cleaned = response_text.strip()
            if cleaned.startswith('```'):
                cleaned = '\n'.join(cleaned.split('\n')[1:-1])
            
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败: {e}, 响应: {response_text[:200]}")
                raise ValueError(f"无法解析AI响应: {response_text[:100]}...")
    
    def _map_to_enum(self, value: str, enum_class, default):
        """映射字符串到枚举值"""
        try:
            # 尝试精确匹配
            for item in enum_class:
                if item.value == value:
                    return item
            # 尝试部分匹配
            for item in enum_class:
                if value in item.value or item.value in value:
                    return item
            return default
        except:
            return default
    
    def _call_api(self, prompt: str) -> Tuple[bool, str, Dict]:
        """
        调用 MiniMax API
        
        Returns:
            Tuple[成功标志, 原始响应, 解析后的数据]
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": "你是一个专业的量化交易分析师，擅长技术分析和市场情绪判断。请简洁明了地输出JSON格式的分析结果。"
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ],
            "temperature": 0.3,  # 较低温度，保证输出稳定性
            "max_tokens": 500,   # 限制输出长度
            "response_format": {
                "type": "json_object"
            }
        }
        
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()
                response = requests.post(
                    self.API_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout
                )
                latency_ms = (time.time() - start_time) * 1000
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # 提取响应内容
                    if 'choices' in data and len(data['choices']) > 0:
                        content = data['choices'][0]['message']['content']
                        
                        # 提取 token 使用情况
                        usage = data.get('usage', {})
                        prompt_tokens = usage.get('prompt_tokens', 0)
                        completion_tokens = usage.get('completion_tokens', 0)
                        
                        return True, content, {
                            'prompt_tokens': prompt_tokens,
                            'completion_tokens': completion_tokens,
                            'latency_ms': latency_ms
                        }
                    else:
                        logger.warning(f"API响应格式异常: {data}")
                        return False, str(data), {}
                        
                elif response.status_code == 429:
                    # Rate limit，等待后重试
                    wait_time = (attempt + 1) * 2
                    logger.warning(f"速率限制，等待{wait_time}秒后重试")
                    time.sleep(wait_time)
                    continue
                else:
                    logger.error(f"API调用失败: {response.status_code} - {response.text}")
                    return False, response.text, {}
                    
            except requests.exceptions.Timeout:
                logger.warning(f"API超时（尝试 {attempt + 1}/{self.max_retries}）")
            except requests.exceptions.RequestException as e:
                logger.error(f"API请求异常: {e}")
            except Exception as e:
                logger.error(f"API调用未知错误: {e}")
            
            # 等待后重试
            if attempt < self.max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
        
        return False, "", {}
    
    def analyze_market(self,
                       symbol: str,
                       timeframe: str,
                       price_data: Dict,
                       technical_indicators: Dict) -> AISignal:
        """
        分析市场并生成 AI 信号
        
        Args:
            symbol: 交易品种代码
            timeframe: 时间周期
            price_data: 价格数据字典
            technical_indicators: 技术指标字典
        
        Returns:
            AISignal: AI分析信号
        """
        self._stats["total_calls"] += 1
        
        # 检查缓存
        cache_key = self._get_cache_key(symbol, timeframe)
        cached = self._get_cached_result(cache_key)
        if cached:
            return cached
        
        # 构建 prompt
        prompt = self._build_prompt(symbol, timeframe, price_data, technical_indicators)
        
        # 调用 API
        success, response_text, api_info = self._call_api(prompt)
        
        if not success:
            logger.error(f"API调用失败，返回默认信号")
            self._stats["failed_calls"] += 1
            return AISignal(
                sentiment=SentimentType.NEUTRAL,
                trend=TrendType.SIDEWAYS,
                action=ActionType.HOLD,
                confidence=ConfidenceLevel.MEDIUM,
                reasoning="API调用失败，使用默认信号"
            )
        
        # 解析响应
        try:
            parsed_data = self._parse_response(response_text)
        except Exception as e:
            logger.error(f"响应解析失败: {e}")
            self._stats["failed_calls"] += 1
            return AISignal(
                sentiment=SentimentType.NEUTRAL,
                trend=TrendType.SIDEWAYS,
                action=ActionType.HOLD,
                confidence=ConfidenceLevel.MEDIUM,
                reasoning="响应解析失败，使用默认信号"
            )
        
        # 映射到枚举
        sentiment = self._map_to_enum(
            parsed_data.get('sentiment', '中性'),
            SentimentType,
            SentimentType.NEUTRAL
        )
        trend = self._map_to_enum(
            parsed_data.get('trend', '震荡'),
            TrendType,
            TrendType.SIDEWAYS
        )
        action = self._map_to_enum(
            parsed_data.get('action', '持有'),
            ActionType,
            ActionType.HOLD
        )
        confidence = self._map_to_enum(
            parsed_data.get('confidence', '中'),
            ConfidenceLevel,
            ConfidenceLevel.MEDIUM
        )
        
        # 构建信号
        signal = AISignal(
            sentiment=sentiment,
            trend=trend,
            action=action,
            confidence=confidence,
            target_price=parsed_data.get('target_price'),
            stop_loss=parsed_data.get('stop_loss'),
            risk_level=parsed_data.get('risk_level', '中等'),
            reasoning=parsed_data.get('reasoning', ''),
            prompt_tokens=api_info.get('prompt_tokens', 0),
            completion_tokens=api_info.get('completion_tokens', 0),
            total_tokens=api_info.get('prompt_tokens', 0) + api_info.get('completion_tokens', 0),
            api_latency_ms=api_info.get('latency_ms', 0),
            model_name=self.MODEL_NAME
        )
        
        # 更新统计
        self._stats["success_calls"] += 1
        self._stats["total_prompt_tokens"] += signal.prompt_tokens
        self._stats["total_completion_tokens"] += signal.completion_tokens
        
        # 计算成本
        cost = self._calculate_cost(signal.prompt_tokens, signal.completion_tokens)
        self._stats["total_cost_usd"] += cost
        
        # 设置缓存
        self._set_cached_result(cache_key, signal)
        
        logger.info(f"AI分析完成: {symbol} {timeframe} - {action.value} {confidence.value}置信度")
        
        return signal
    
    def _calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """计算 API 调用成本（USD）"""
        input_cost = prompt_tokens / 1_000_000 * self.TOKEN_PRICING["input_tokens_per_million"]
        output_cost = completion_tokens / 1_000_000 * self.TOKEN_PRICING["output_tokens_per_million"]
        return input_cost + output_cost
    
    def get_statistics(self) -> Dict:
        """获取使用统计"""
        total_tokens = self._stats["total_prompt_tokens"] + self._stats["total_completion_tokens"]
        avg_tokens_per_call = total_tokens / max(1, self._stats["success_calls"])
        
        return {
            "total_calls": self._stats["total_calls"],
            "success_calls": self._stats["success_calls"],
            "failed_calls": self._stats["failed_calls"],
            "success_rate": f"{self._stats['success_calls']/max(1, self._stats['total_calls'])*100:.1f}%",
            "total_prompt_tokens": self._stats["total_prompt_tokens"],
            "total_completion_tokens": self._stats["total_completion_tokens"],
            "total_tokens": total_tokens,
            "avg_tokens_per_call": f"{avg_tokens_per_call:.0f}",
            "total_cost_usd": f"${self._stats['total_cost_usd']:.4f}",
            "cache_size": len(self._cache)
        }
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        logger.info("缓存已清空")


def create_minimax_analyzer(api_key: str) -> MiniMaxAIAnalyzer:
    """
    工厂函数：创建 MiniMax AI 分析器
    
    Args:
        api_key: MiniMax API Key
    
    Returns:
        MiniMaxAIAnalyzer 实例
    """
    return MiniMaxAIAnalyzer(
        api_key=api_key,
        max_retries=3,
        timeout=30,
        enable_caching=True,
        cache_ttl=300  # 5分钟缓存
    )


def estimate_token_cost(prompt_length: int = 300, response_length: int = 200) -> Dict:
    """
    估算单次调用成本
    
    Args:
        prompt_length: prompt 大致字符数
        response_length: 响应大致字符数
    
    Returns:
        成本估算字典
    """
    # 估算 token 数（中文约 1 token = 1-2 字符，英文约 4 字符/token）
    # 假设中英文混合，按 2.5 字符/token 估算
    prompt_tokens = int(prompt_length / 2.5)
    completion_tokens = int(response_length / 2.5)
    
    pricing = MiniMaxAIAnalyzer.TOKEN_PRICING
    input_cost = prompt_tokens / 1_000_000 * pricing["input_tokens_per_million"]
    output_cost = completion_tokens / 1_000_000 * pricing["output_tokens_per_million"]
    total_cost = input_cost + output_cost
    
    return {
        "prompt_tokens_estimate": prompt_tokens,
        "completion_tokens_estimate": completion_tokens,
        "total_tokens_estimate": prompt_tokens + completion_tokens,
        "input_cost_usd": f"${input_cost:.6f}",
        "output_cost_usd": f"${output_cost:.6f}",
        "total_cost_usd": f"${total_cost:.6f}",
        "cost_per_1000_calls": f"${total_cost * 1000:.2f}"
    }


# ============== 使用示例 ==============

if __name__ == "__main__":
    # 示例 API Key（请替换为真实的 API Key）
    API_KEY = "your-api-key-here"
    
    # 创建分析器
    analyzer = create_minimax_analyzer(API_KEY)
    
    # 示例市场数据
    sample_price_data = {
        'current_price': 152.35,
        'change_pct': 1.25,
        'high': 153.80,
        'low': 150.20,
        'volume': 2850000,
        'vol_change_pct': 15.5,
        'recent_prices': [150.1, 150.5, 151.2, 151.8, 152.0, 151.5, 152.3, 151.9, 152.1, 152.35]
    }
    
    sample_technical_indicators = {
        'ma5': 151.8,
        'ma20': 149.2,
        'rsi': 58.5,
        'macd': 0.45,
        'boll_upper': 154.2,
        'boll_lower': 147.8
    }
    
    print("=" * 60)
    print("MiniMax AI 市场分析器测试")
    print("=" * 60)
    
    # 成本估算
    cost_estimate = estimate_token_cost()
    print(f"\n【成本估算】")
    print(f"    预估每次调用 tokens: {cost_estimate['total_tokens_estimate']}")
    print(f"    预估成本: {cost_estimate['total_cost_usd']}")
    print(f"    1000次调用成本: {cost_estimate['cost_per_1000_calls']}")
    
    print(f"\n【开始分析】")
    print(f"    标的: 600519")
    print(f"    周期: 日线")
    
    # 进行分析
    signal = analyzer.analyze_market(
        symbol="600519",
        timeframe="日线",
        price_data=sample_price_data,
        technical_indicators=sample_technical_indicators
    )
    
    print(f"\n【分析结果】")
    print(f"    情绪: {signal.sentiment.value}")
    print(f"    趋势: {signal.trend.value}")
    print(f"    操作: {signal.action.value}")
    print(f"    置信度: {signal.confidence.value}")
    print(f"    目标价: {signal.target_price}")
    print(f"    止损价: {signal.stop_loss}")
    print(f"    风险等级: {signal.risk_level}")
    print(f"    分析理由: {signal.reasoning}")
    
    print(f"\n【API统计】")
    stats = analyzer.get_statistics()
    for key, value in stats.items():
        print(f"    {key}: {value}")
    
    print("\n" + "=" * 60)
