"""
LLM客户端封装
统一使用OpenAI格式调用
"""

import json
import re
import logging
import time
from typing import Optional, Dict, Any, List
from openai import OpenAI

from ..config import Config

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM客户端"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        # Clean environment variables - Làm sạch các biến môi trường
        def clean_env(val):
            if not val: return val
            return val.strip().strip('"').strip("'")

        self.api_key = clean_env(api_key or Config.LLM_API_KEY)
        self.base_url = clean_env(base_url or Config.LLM_BASE_URL)
        self.model = clean_env(model or Config.LLM_MODEL_NAME)
        
        if not self.api_key:
            raise ValueError("LLM_API_KEY is not configured - LLM_API_KEY chưa được cấu hình")
        
        # Log basic info (without key)
        # Ghi log thông tin cơ bản
        logger.info(f"Initializing LLMClient with Model: {self.model}, Base URL: {self.base_url}")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        发送聊天请求
        
        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大token数
            response_format: 响应格式（如JSON模式）
            
        Returns:
            模型响应文本
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if response_format:
            kwargs["response_format"] = response_format
        
        try:
            last_error = None
            for attempt in range(5):
                try:
                    response = self.client.chat.completions.create(**kwargs)
                    content = response.choices[0].message.content
                    content = re.sub(r'<think>[\s\S]*?</think>', '', content).strip()
                    return content
                except Exception as e:
                    last_error = e
                    msg = str(e)
                    if ("rate_limit_exceeded" in msg) or ("429" in msg) or ("TPM" in msg) or ("Request Too Large" in msg) or ("413" in msg):
                        wait_seconds = self._extract_retry_after_seconds(msg) or min(60, 2 ** attempt)
                        time.sleep(wait_seconds)
                        continue
                    logger.error(f"LLM API Error: {msg}")
                    raise
            logger.error(f"LLM API Error after retries: {str(last_error)}")
            raise last_error
        except Exception as e:
            logger.error(f"LLM API Error: {str(e)}")
            raise

    def _extract_retry_after_seconds(self, message: str) -> Optional[float]:
        if not message:
            return None
        m = re.search(r'after\s+([0-9]+(?:[\\.,][0-9]+)?)\s*second', message, re.IGNORECASE)
        if not m:
            m = re.search(r'sau\s+([0-9]+(?:[\\.,][0-9]+)?)\s*gi', message, re.IGNORECASE)
        if not m:
            return None
        raw = m.group(1).replace(',', '.')
        try:
            return float(raw)
        except ValueError:
            return None
    
    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        发送聊天请求并返回JSON
        
        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大token数
            
        Returns:
            解析后的JSON对象
        """
        response = self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"}
        )
        # 清理markdown代码块标记
        cleaned_response = response.strip()
        cleaned_response = re.sub(r'^```(?:json)?\s*\n?', '', cleaned_response, flags=re.IGNORECASE)
        cleaned_response = re.sub(r'\n?```\s*$', '', cleaned_response)
        cleaned_response = cleaned_response.strip()

        try:
            return json.loads(cleaned_response)
        except json.JSONDecodeError:
            raise ValueError(f"LLM返回的JSON格式无效: {cleaned_response}")

