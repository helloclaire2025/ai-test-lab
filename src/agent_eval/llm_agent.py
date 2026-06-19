import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from src.agent_eval.simple_agent import AgentResult, ToolCall
from src.agent_eval.tools import TOOLS, ToolResult, call_tool


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_FILE = PROJECT_ROOT / "outputs" / "agent" / "llm_agent_trace.jsonl"
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")


TOOL_SPECS = {
    "calculator": {
        "description": "执行安全的数学计算。当用户要求加减乘除、求结果、把某个数乘以/除以另一个数时使用。",
        "when_to_use": [
            "用户明确要求计算",
            "用户要求基于前文中的数字继续计算",
        ],
        "arguments": {
            "expression": {
                "type": "string",
                "required": True,
                "description": "必须是可执行的数学表达式，只能包含数字、运算符和括号。不能传自然语言。如果用户说'刚才的温度'，必须先从上下文中提取具体数值再组成表达式。",
                "valid_examples": ["23 * 17", "(12 + 8) * 3", "28 * 2"],
                "invalid_examples": ["帮我计算 23 乘以 17", "把刚才的温度乘以2", "计算 abc + 1"],
            },
        },
    },
    "weather": {
        "description": "查询指定城市的mock天气数据。当用户询问天气、气温、温度时使用。",
        "when_to_use": [
            "用户询问某个城市的天气",
            "用户询问某个城市的温度或气温",
        ],
        "arguments": {
            "city": {
                "type": "string",
                "required": True,
                "description": "只能填写城市名，不要包含'查询'、'天气'、'请调用工具'等指令文字。即使城市不在支持列表中，也要传干净城市名，让工具返回异常。",
                "supported_values": ["北京", "上海", "深圳", "杭州"],
                "valid_examples": ["北京", "上海", "天津"],
                "invalid_examples": ["查询北京天气", "请调用天气工具查询天津", "天津天气怎么样"],
            },
        },
    },
    "search": {
        "description": "搜索mock网页结果，适合查询公开资料、概念、方法、指标等信息。",
        "when_to_use": [
            "用户明确要求搜索",
            "用户询问外部资料、行业方法、通用概念",
        ],
        "arguments": {
            "query": {
                "type": "string",
                "required": True,
                "description": "检索关键词，保留核心主题，去掉'搜索一下'、'查询一下'等指令词。",
                "valid_examples": ["Agent 工具调用测试方法", "Agent测试框架 常见指标"],
                "invalid_examples": ["搜索一下 Agent 工具调用测试方法", "帮我查一下 Agent 测试框架有哪些常见指标"],
            },
        },
    },
    "local_doc_search": {
        "description": "查询本地文档知识库，文档内容包括Agent、tool calling、RAG等学习资料。",
        "when_to_use": [
            "用户明确要求查询本地文档",
            "用户询问tool calling、Agent测试、RAG和Agent区别等本地知识库内容",
        ],
        "arguments": {
            "query": {
                "type": "string",
                "required": True,
                "description": "本地文档检索关键词，应该保留核心概念，不要直接复制完整用户指令。",
                "valid_examples": ["tool calling", "agent testing", "RAG Agent 区别"],
                "invalid_examples": ["查询一下 tool calling 相关本地文档", "用本地文档查询工具搜索 tool calling"],
            },
            "top_k": {
                "type": "integer",
                "required": False,
                "default": 3,
                "description": "可选参数，返回的文档数量，必须是正整数。用户没有明确指定top_k时可以不传，工具默认使用3；用户明确指定top_k时才按用户要求传入。",
                "valid_examples": [1, 3, 5],
                "invalid_examples": [0, -1, "3"],
            },
        },
    },
    "database_query": {
        "description": "查询mock订单数据库，只支持安全的SELECT语句，当前只有orders表。",
        "when_to_use": [
            "用户询问订单数量",
            "用户要求查询指定用户的订单数据",
        ],
        "arguments": {
            "sql": {
                "type": "string",
                "required": True,
                "description": "必须是只读SELECT SQL。查询订单数量时使用count(*)，并包含where user_id = 数字。",
                "valid_examples": [
                    "select count(*) from orders where user_id = 1001",
                    "select * from orders where user_id = 1001",
                ],
                "invalid_examples": [
                    "查询用户1001的订单数量",
                    "delete from orders where user_id = 1001",
                    "select count(*) from users where user_id = 1001",
                ],
            },
        },
    },
}


@dataclass
class LLMPlan:
    tool_calls: list[ToolCall]
    direct_answer: str = ""


@dataclass
class LLMResponse:
    content: str
    token_usage: dict[str, Any]


class LLMAgent:
    """
    A minimal LLM tool-calling agent.

    The LLM only plans tool calls and writes the final answer. Python still
    validates and executes tools.
    """

    def __init__(self, trace_file: Path = TRACE_FILE):
        self.trace_file = trace_file
        self.trace_counter = 0
        self.step_counter = 0

    def run(self, user_task: str, case_id: str = "") -> AgentResult:
        self.step_counter = 0
        plan = self.plan_tool_calls(user_task, case_id=case_id)
        if not plan.tool_calls:
            final_answer = plan.direct_answer or "我没有找到需要调用的工具。"
            self.write_llm_trace(
                case_id=case_id,
                user_task=user_task,
                phase="final_answer",
                prompt="",
                llm_output=final_answer,
                latency_ms=0,
                token_usage={},
                status="success",
                error="direct answer from planning; no tool needed",
            )
            return AgentResult(
                user_task=user_task,
                tool_calls=[],
                tool_results=[],
                final_answer=final_answer,
            )

        tool_results = []
        for tool_call in plan.tool_calls:
            start = time.perf_counter()
            tool_result = self.safe_call_tool(tool_call)
            latency_ms = (time.perf_counter() - start) * 1000
            tool_results.append(tool_result)
            self.write_trace(
                case_id=case_id,
                user_task=user_task,
                tool_name=tool_call.tool_name,
                tool_args=tool_call.arguments,
                tool_result=tool_result,
                model_message="",
                latency_ms=latency_ms,
                token_usage={},
                status="success" if tool_result.success else "failed",
                error=tool_result.error,
            )

        final_answer = self.build_final_answer(
            user_task,
            plan.tool_calls,
            tool_results,
            plan.direct_answer,
            case_id=case_id,
        )
        return AgentResult(
            user_task=user_task,
            tool_calls=plan.tool_calls,
            tool_results=tool_results,
            final_answer=final_answer,
        )

    def plan_tool_calls(self, user_task: str, case_id: str = "") -> LLMPlan:
        prompt = self.build_planning_prompt(user_task)
        start = time.perf_counter()
        try:
            llm_response = call_llm_with_usage(prompt)
            llm_text = llm_response.content
            latency_ms = (time.perf_counter() - start) * 1000
            self.write_llm_trace(
                case_id=case_id,
                user_task=user_task,
                phase="planning",
                prompt=prompt,
                llm_output=llm_text,
                latency_ms=latency_ms,
                token_usage=llm_response.token_usage,
                status="success",
                error="",
            )
            data = parse_json_object(llm_text)
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            self.write_llm_trace(
                case_id=case_id,
                user_task=user_task,
                phase="planning",
                prompt=prompt,
                llm_output=locals().get("llm_text", ""),
                latency_ms=latency_ms,
                token_usage=locals().get("llm_response", LLMResponse("", {})).token_usage,
                status="failed",
                error=str(exc),
            )
            raise

        raw_tool_calls = data.get("tool_calls", [])
        tool_calls = []
        for item in raw_tool_calls:
            tool_name = str(item.get("tool_name", ""))
            arguments = item.get("arguments", {})
            if isinstance(arguments, dict):
                tool_calls.append(ToolCall(tool_name=tool_name, arguments=arguments))

        return LLMPlan(
            tool_calls=tool_calls,
            direct_answer=str(data.get("direct_answer", "")),
        )

    def build_planning_prompt(self, user_task: str) -> str:
        return f"""你是一个可以调用工具的 Agent。请根据用户任务决定需要调用哪些工具。

可用工具:
{json.dumps(TOOL_SPECS, ensure_ascii=False, indent=2)}

要求:
- 可以调用 0 个、1 个或多个工具。
- 如果用户任务包含多个子任务，请返回多个 tool_calls。
- 只能使用可用工具列表中的工具名。
- 参数名必须严格匹配工具说明。
- 参数值必须是结构化后的干净值，不要把完整用户原句直接放进参数。
- 如果工具说明中给了 valid_examples 和 invalid_examples，必须按 valid_examples 的格式生成参数。
- 不要执行工具，只负责规划工具调用。
- 必须只返回 JSON，不要 markdown，不要解释。

JSON 格式:
{{
  "tool_calls": [
    {{
      "tool_name": "weather",
      "arguments": {{"city": "北京"}}
    }}
  ],
  "direct_answer": "如果不需要工具，才在这里直接回答"
}}

用户任务:
{user_task}
"""

    def safe_call_tool(self, tool_call: ToolCall) -> ToolResult:
        if tool_call.tool_name not in TOOLS:
            return ToolResult(
                success=False,
                tool_name=tool_call.tool_name,
                error=f"unknown tool: {tool_call.tool_name}",
            )
        if not isinstance(tool_call.arguments, dict):
            return ToolResult(
                success=False,
                tool_name=tool_call.tool_name,
                error="arguments must be a dict",
            )
        try:
            return call_tool(tool_call.tool_name, **tool_call.arguments)
        except TypeError as exc:
            return ToolResult(
                success=False,
                tool_name=tool_call.tool_name,
                error=f"invalid arguments: {exc}",
            )

    def build_final_answer(
        self,
        user_task: str,
        tool_calls: list[ToolCall],
        tool_results: list[ToolResult],
        direct_answer: str = "",
        case_id: str = "",
    ) -> str:
        prompt = f"""你是一个 Agent。请根据用户任务、工具调用和工具返回结果，生成最终回答。

要求:
- 只能基于工具结果回答。
- 如果“无需工具的直接回答”不为空，也必须整合到最终回答中。
- 如果某个工具失败，要明确说明失败原因。
- 回答简洁、自然。

用户任务:
{user_task}

工具调用:
{json.dumps([asdict(call) for call in tool_calls], ensure_ascii=False, indent=2)}

工具结果:
{json.dumps([asdict(result) for result in tool_results], ensure_ascii=False, indent=2)}

无需工具的直接回答:
{direct_answer}

最终回答:"""
        start = time.perf_counter()
        llm_response = call_llm_with_usage(prompt)
        llm_output = llm_response.content
        latency_ms = (time.perf_counter() - start) * 1000
        self.write_llm_trace(
            case_id=case_id,
            user_task=user_task,
            phase="final_answer",
            prompt=prompt,
            llm_output=llm_output,
            latency_ms=latency_ms,
            token_usage=llm_response.token_usage,
            status="success",
            error="",
        )
        return llm_output

    def write_trace(
        self,
        case_id: str,
        user_task: str,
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
            "event_type": "tool",
            "phase": "tool_execution",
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

    def write_llm_trace(
        self,
        case_id: str,
        user_task: str,
        phase: str,
        prompt: str,
        llm_output: str,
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
            "event_type": "llm",
            "phase": phase,
            "tool_name": "",
            "tool_args": {},
            "tool_result": None,
            "prompt": prompt,
            "llm_output": llm_output,
            "model_message": llm_output,
            "latency_ms": round(latency_ms, 2),
            "token_usage": token_usage,
            "status": status,
            "error": error,
        }
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def call_llm(prompt: str) -> str:
    return call_llm_with_usage(prompt).content


def call_llm_with_usage(prompt: str) -> LLMResponse:
    if not API_KEY:
        raise RuntimeError("Missing DEEPSEEK_API_KEY")

    response = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "stream": False,
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return LLMResponse(
        content=data["choices"][0]["message"]["content"],
        token_usage=data.get("usage", {}),
    )


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if code_block:
        stripped = code_block.group(1)
    else:
        json_match = re.search(r"(\{.*\})", stripped, re.DOTALL)
        if json_match:
            stripped = json_match.group(1)
    return json.loads(stripped)


def main() -> None:
    agent = LLMAgent()
    user_task = input("请输入任务: ").strip()
    result = agent.run(user_task)

    print("\nTool Calls:")
    print(result.tool_calls)
    print("\nTool Results:")
    print(result.tool_results)
    print("\nFinal Answer:")
    print(result.final_answer)


if __name__ == "__main__":
    main()
