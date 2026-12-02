"""工具定义：每个工具都是普通的 Python 函数，只靠 docstring 和类型标注给模型看。"""

import datetime

from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。city 为城市名称，例如 成都、上海。"""
    weather = {
        "成都": "晴，20°C，微风",
        "上海": "多云，26°C",
        "北京": "阴，12°C",
    }
    return weather.get(city, f"{city}：暂无数据")


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


@tool
def now() -> str:
    """获取当前日期和时间。"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


TOOLS = [get_weather, add, now]
