"""客户端查询工具（DeepSeek function calling 用）

每个工具 = 一个 schema + 一个同名函数。往 TOOLS/HANDLERS 里加条目即可扩展（接自有系统也是加在这里）。
"""
import json
import urllib.parse
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气和未来预报。用户问天气、温度、下不下雨、要不要带伞时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如：北京、上海"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索实时信息：新闻、时事、价格、赛事结果等训练数据里没有的内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                },
                "required": ["query"],
            },
        },
    },
]


def get_weather(city: str) -> str:
    # Open-Meteo：免费无 key。先地理编码再查天气。
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?count=1&language=zh&name="
            + urllib.parse.quote(city)
        )
        with urllib.request.urlopen(geo_url, timeout=8) as r:
            geo = json.loads(r.read())
        if not geo.get("results"):
            return f"没有找到城市：{city}"
        loc = geo["results"][0]
        wx_url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={loc['latitude']}&longitude={loc['longitude']}"
            "&current=temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"
            "&forecast_days=3&timezone=auto"
        )
        with urllib.request.urlopen(wx_url, timeout=8) as r:
            wx = json.loads(r.read())
        return json.dumps(
            {"城市": loc["name"], "当前": wx.get("current"), "未来三天": wx.get("daily")},
            ensure_ascii=False,
        )
    except Exception as e:
        return f"天气查询失败: {e}"


def web_search(query: str) -> str:
    try:
        from ddgs import DDGS

        results = list(DDGS().text(query, region="cn-zh", max_results=5))
        if not results:
            return "没有搜到相关结果"
        return json.dumps(
            [{"标题": r.get("title"), "摘要": r.get("body"), "链接": r.get("href")} for r in results],
            ensure_ascii=False,
        )
    except Exception as e:
        return f"搜索失败: {e}"


HANDLERS = {
    "get_weather": get_weather,
    "web_search": web_search,
}


def dispatch(name: str, arguments: str) -> str:
    fn = HANDLERS.get(name)
    if fn is None:
        return f"未知工具: {name}"
    try:
        return fn(**json.loads(arguments or "{}"))
    except Exception as e:
        return f"工具执行失败: {e}"
