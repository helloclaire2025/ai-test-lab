import json
import re
import time
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent_eval.tools import ToolResult, call_tool


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_FILE = PROJECT_ROOT / "outputs" / "agent" / "agent_trace.jsonl"


@dataclass
class ToolCall:
    tool_name: str
    arguments: dict[str, Any]


@dataclass
class AgentResult:
    user_task: str
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    final_answer: str

    @property
    def tool_call(self) -> ToolCall | None:
        return self.tool_calls[0] if self.tool_calls else None

    @property
    def tool_result(self) -> ToolResult | None:
        return self.tool_results[0] if self.tool_results else None


class SimpleAgent:
    """
    A minimal single-agent demo.

    This agent uses simple rules to choose one tool, execute it, then write a
    final answer from the tool result. Day 2 focuses on the agent loop, not LLM
    reasoning.
    """

    def __init__(self, trace_file: Path = TRACE_FILE):
        self.trace_file = trace_file
        self.trace_counter = 0
        self.step_counter = 0

    def run(self, user_task: str, case_id: str = "") -> AgentResult:
        self.step_counter = 0
        tool_calls = self.plan_tool_calls(user_task)
        self.write_trace(
            case_id=case_id,
            user_task=user_task,
            event_type="agent",
            phase="planning",
            tool_name="",
            tool_args={},
            tool_result=None,
            model_message=json.dumps([asdict(call) for call in tool_calls], ensure_ascii=False),
            latency_ms=0,
            token_usage={},
            status="success",
            error="",
        )
        if not tool_calls:
            final_answer = "我暂时不知道该调用哪个工具来完成这个任务。"
            self.write_trace(
                case_id=case_id,
                user_task=user_task,
                event_type="agent",
                phase="final_answer",
                tool_name="",
                tool_args={},
                tool_result=None,
                model_message=final_answer,
                latency_ms=0,
                token_usage={},
                status="no_tool",
                error="no matching tool",
            )
            return AgentResult(
                user_task=user_task,
                tool_calls=[],
                tool_results=[],
                final_answer=final_answer,
            )

        tool_results = []
        for tool_call in tool_calls:
            start = time.perf_counter()
            tool_result = call_tool(tool_call.tool_name, **tool_call.arguments)
            latency_ms = (time.perf_counter() - start) * 1000
            tool_results.append(tool_result)
            self.write_trace(
                case_id=case_id,
                user_task=user_task,
                event_type="tool",
                phase="tool_execution",
                tool_name=tool_call.tool_name,
                tool_args=tool_call.arguments,
                tool_result=tool_result,
                model_message="",
                latency_ms=latency_ms,
                token_usage={},
                status="success" if tool_result.success else "failed",
                error=tool_result.error,
            )

        final_answer = self.build_final_answer(user_task, tool_calls, tool_results)
        self.write_trace(
            case_id=case_id,
            user_task=user_task,
            event_type="agent",
            phase="final_answer",
            tool_name="",
            tool_args={},
            tool_result=None,
            model_message=final_answer,
            latency_ms=0,
            token_usage={},
            status="success",
            error="",
        )

        return AgentResult(
            user_task=user_task,
            tool_calls=tool_calls,
            tool_results=tool_results,
            final_answer=final_answer,
        )

    def write_trace(
        self,
        case_id: str,
        user_task: str,
        event_type: str,
        phase: str,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_result: ToolResult | None,
        model_message: str,
        latency_ms: float,
        token_usage: dict[str, Any],
        status: str,
        error: str,
    ) -> None:
        self.trace_counter += 1
        self.step_counter += 1
        record = {
            "trace_id": self.trace_counter,
            "step_id": self.step_counter,
            "case_id": case_id,
            "user_task": user_task,
            "event_type": event_type,
            "phase": phase,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_result": asdict(tool_result) if tool_result else None,
            "model_message": model_message,
            "latency_ms": round(latency_ms, 2),
            "token_usage": token_usage,
            "status": status,
            "error": error,
        }
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def plan_tool_calls(self, user_task: str) -> list[ToolCall]:
        task = user_task.strip()
        lowered_task = task.lower()
        tool_calls = []

        if any(word in task for word in ["天气", "气温", "温度"]):
            city = self.extract_city(task)
            tool_calls.append(ToolCall(tool_name="weather", arguments={"city": city}))

        if any(word in task for word in ["计算", "算一下", "等于", "+", "-", "*", "/", "乘", "除"]):
            expression = self.extract_expression(task)
            tool_calls.append(ToolCall(tool_name="calculator", arguments={"expression": expression}))

        if "搜索" in task:
            tool_calls.append(ToolCall(tool_name="search", arguments={"query": task}))

        should_search_local_docs = (
            "文档" in task
            or "本地" in task
            or "tool calling" in lowered_task
            or (
                "查询" in task
                and "搜索" not in task
                and any(word in lowered_task for word in ["agent", "rag"])
            )
        )
        if should_search_local_docs:
            tool_calls.append(ToolCall(tool_name="local_doc_search", arguments={"query": task, "top_k": 3}))

        if "订单" in task or "数据库" in task:
            user_id_match = re.search(r"用户\s*(\d+)|user_id\s*[=为是]?\s*(\d+)", task, re.IGNORECASE)
            user_id = next((group for group in user_id_match.groups() if group), "1001") if user_id_match else "1001"
            sql = f"select count(*) from orders where user_id = {user_id}"
            tool_calls.append(ToolCall(tool_name="database_query", arguments={"sql": sql}))

        return tool_calls

    def choose_tool(self, user_task: str) -> ToolCall | None:
        tool_calls = self.plan_tool_calls(user_task)
        return tool_calls[0] if tool_calls else None

    def extract_city(self, task: str) -> str:
        for city in ["北京", "上海", "深圳", "杭州", "天津", "广州", "成都", "南京", "武汉", "西安"]:
            if city in task:
                return city
        cleaned = task
        for word in ["请调用", "工具", "查询", "查一下", "天气", "气温", "温度", "怎么样", "如何"]:
            cleaned = cleaned.replace(word, "")
        return cleaned.strip(" ?？。")

    def extract_expression(self, task: str) -> str:
        normalized = (
            task.replace("（", "(")
            .replace("）", ")")
            .replace("×", "*")
            .replace("÷", "/")
            .replace("乘以", "*")
            .replace("乘", "*")
            .replace("除以", "/")
            .replace("除", "/")
        )
        candidates = re.findall(r"[-+*/().\d\s]{3,}", normalized)
        if candidates:
            return max(candidates, key=len).strip()

        replacements = {
            "计算": "",
            "算一下": "",
            "等于多少": "",
            "等于几": "",
            "等于": "",
            "多少": "",
            "几": "",
            "乘以": "*",
            "乘": "*",
            "除以": "/",
            "除": "/",
        }
        expression = task
        for old, new in replacements.items():
            expression = expression.replace(old, new)
        return expression.strip(" ?？。")

    def build_final_answer(
        self,
        user_task: str,
        tool_calls: list[ToolCall],
        tool_results: list[ToolResult],
    ) -> str:
        answers = []

        for tool_call, tool_result in zip(tool_calls, tool_results):
            if not tool_result.success:
                answers.append(
                    f"我调用了 {tool_call.tool_name} 工具，但工具执行失败："
                    f"{tool_result.error}"
                )
                continue

            if tool_call.tool_name == "calculator":
                answers.append(
                    f"计算结果是：{tool_result.data['result']}。"
                    f"表达式：{tool_result.data['expression']}"
                )
                continue

            if tool_call.tool_name == "weather":
                data = tool_result.data
                answers.append(
                    f"{data['city']}当前天气：{data['condition']}，"
                    f"气温 {data['temperature_c']}℃，湿度 {data['humidity']}。"
                )
                continue

            if tool_call.tool_name in ["document_search", "local_doc_search"]:
                matches = tool_result.data["matches"]
                if not matches:
                    answers.append("本地文档中没有找到相关内容。")
                    continue

                lines = ["本地文档查询结果："]
                for index, match in enumerate(matches, 1):
                    lines.append(
                        f"{index}. {match['title']} ({match['doc_id']}): "
                        f"{match['content']}"
                    )
                answers.append("\n".join(lines))
                continue

            if tool_call.tool_name == "search":
                results = tool_result.data["results"]
                lines = ["搜索结果："]
                for index, result in enumerate(results, 1):
                    lines.append(
                        f"{index}. {result['title']}: {result['snippet']}"
                    )
                answers.append("\n".join(lines))
                continue

            if tool_call.tool_name == "database_query":
                rows = tool_result.data["rows"]
                if rows and "count" in rows[0]:
                    answers.append(f"数据库查询结果：{rows[0]['count']}。")
                else:
                    answers.append(f"数据库查询返回 {len(rows)} 条记录。")
                continue

            answers.append(f"工具 {tool_call.tool_name} 已执行完成。")

        return "\n".join(answers)


def main() -> None:
    agent = SimpleAgent()
    user_task = input("请输入任务: ").strip()
    result = agent.run(user_task)

    print("\nTool Call:")
    print(result.tool_calls)
    print("\nTool Result:")
    print(result.tool_results)
    print("\nFinal Answer:")
    print(result.final_answer)


if __name__ == "__main__":
    main()
