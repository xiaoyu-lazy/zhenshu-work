import sys

import main


def ok(name: str, value=None) -> None:
    print(f"[OK] {name}" + (f" -> {value}" if value is not None else ""))


def fail(name: str, reason) -> None:
    print(f"[FAIL] {name} -> {reason}")


def main_check() -> int:
    problems = 0

    if main.check_env():
        ok("Ollama 与模型", main.MODEL_NAME)
    else:
        problems += 1

    ok("主智能体工具", [main.todo_write.name, main.task.name])
    ok("从智能体工具", [main.get_weather.name, main.get_time.name, main.calculate.name])

    cases = [
        ("天气", main.get_weather.invoke({"city": "北京"})),
        ("未知城市天气", main.get_weather.invoke({"city": "拉萨"})),
        ("计算", main.calculate.invoke({"expression": "18*2"})),
        ("除零", main.calculate.invoke({"expression": "1/0"})),
        ("非法表达式", main.calculate.invoke({"expression": "import os"})),
        ("时间", main.get_time.invoke({"city": "成都"})),
        ("未知城市时间", main.get_time.invoke({"city": "拉萨"})),
    ]
    for name, value in cases:
        if value and "Traceback" not in str(value):
            ok(name, value)
        else:
            fail(name, value)
            problems += 1

    board = main.clean_todos(
        [
            {"content": "查天气", "status": "in_progress"},
            {"content": "算数", "status": "in_progress"},
            {"content": "", "status": "pending"},
        ]
    )
    running = [t for t in board if t["status"] == "in_progress"]
    if len(board) == 2 and len(running) == 1:
        ok("任务板清洗", board)
    else:
        fail("任务板清洗", board)
        problems += 1

    print("\n结果：" + ("全部通过" if problems == 0 else f"{problems} 项不通过"))
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main_check())