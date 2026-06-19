import ast
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolResult:
    success: bool
    tool_name: str
    data: Any = None
    error: str = ""


def ok(tool_name: str, data: Any) -> ToolResult:
    return ToolResult(success=True, tool_name=tool_name, data=data)


def fail(tool_name: str, error: str) -> ToolResult:
    return ToolResult(success=False, tool_name=tool_name, error=error)


class SafeCalculator(ast.NodeVisitor):
    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def visit_Expression(self, node: ast.Expression) -> float:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> float:
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numbers are allowed")

    def visit_BinOp(self, node: ast.BinOp) -> float:
        op_type = type(node.op)
        if op_type not in self.OPERATORS:
            raise ValueError(f"unsupported operator: {op_type.__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return self.OPERATORS[op_type](left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float:
        op_type = type(node.op)
        if op_type not in self.OPERATORS:
            raise ValueError(f"unsupported unary operator: {op_type.__name__}")
        value = self.visit(node.operand)
        return self.OPERATORS[op_type](value)

    def generic_visit(self, node: ast.AST) -> float:
        raise ValueError(f"unsupported expression: {type(node).__name__}")


def calculator_tool(expression: str) -> ToolResult:
    """
    Calculate a basic arithmetic expression.

    Supported: +, -, *, /, //, %, **, parentheses, positive/negative numbers.
    Not supported: variables, function calls, imports, attribute access.
    """
    tool_name = "calculator"
    if not expression or not expression.strip():
        return fail(tool_name, "expression is empty")

    try:
        tree = ast.parse(expression, mode="eval")
        result = SafeCalculator().visit(tree)
        return ok(
            tool_name,
            {
                "expression": expression,
                "result": result,
            },
        )
    except Exception as exc:
        return fail(tool_name, str(exc))


WEATHER_DATA = {
    "北京": {"condition": "晴", "temperature_c": 28, "humidity": "35%"},
    "上海": {"condition": "多云", "temperature_c": 30, "humidity": "62%"},
    "深圳": {"condition": "阵雨", "temperature_c": 31, "humidity": "78%"},
    "杭州": {"condition": "阴", "temperature_c": 29, "humidity": "66%"},
}


def weather_tool(city: str) -> ToolResult:
    """
    Return mocked weather data for a city.

    Day 1 uses fixed local data so tool-calling tests are deterministic.
    """
    tool_name = "weather"
    normalized_city = city.strip() if city else ""
    if not normalized_city:
        return fail(tool_name, "city is empty")

    weather = WEATHER_DATA.get(normalized_city)
    if not weather:
        return fail(tool_name, f"weather data not found for city: {normalized_city}")

    return ok(
        tool_name,
        {
            "city": normalized_city,
            **weather,
        },
    )


LOCAL_DOCUMENTS = [
    {
        "doc_id": "agent_tool_calling",
        "title": "Tool Calling",
        "content": "Tool calling lets an agent choose a structured tool, pass arguments, and use the returned result to continue solving a task.",
    },
    {
        "doc_id": "agent_test_focus",
        "title": "Agent Testing Focus",
        "content": "Agent tests should check task completion, tool selection, argument correctness, call order, error handling, and whether the agent falsely claims success.",
    },
    {
        "doc_id": "rag_vs_agent",
        "title": "RAG And Agent Difference",
        "content": "RAG retrieves knowledge for answering questions, while an agent can plan steps, call tools, observe results, and decide what to do next.",
    },
]


def local_doc_search_tool(query: str, top_k: int = 3) -> ToolResult:
    """
    Search a tiny local document set with keyword overlap.
    """
    tool_name = "local_doc_search"
    normalized_query = query.strip().lower() if query else ""
    if not normalized_query:
        return fail(tool_name, "query is empty")
    if top_k <= 0:
        return fail(tool_name, "top_k must be positive")

    query_terms = set(normalized_query.split())
    scored_docs = []
    for doc in LOCAL_DOCUMENTS:
        haystack = f"{doc['title']} {doc['content']}".lower()
        score = sum(1 for term in query_terms if term in haystack)
        if normalized_query in haystack:
            score += 2
        if score > 0:
            scored_docs.append((score, doc))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    matches = [
        {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "content": doc["content"],
            "score": score,
        }
        for score, doc in scored_docs[:top_k]
    ]

    return ok(
        tool_name,
        {
            "query": query,
            "top_k": top_k,
            "matches": matches,
        },
    )


def document_search_tool(query: str, top_k: int = 3) -> ToolResult:
    """
    Backward-compatible alias for earlier learning scripts.
    """
    result = local_doc_search_tool(query=query, top_k=top_k)
    result.tool_name = "document_search"
    return result


SEARCH_RESULTS = [
    {
        "title": "Agent测试框架常见指标",
        "snippet": "Agent测试通常关注工具选择正确率、参数正确率、任务完成率、异常恢复率和不可完成任务识别率。",
        "url": "mock://search/agent-eval-metrics",
        "keywords": ["agent", "测试", "框架", "指标", "正确率", "任务完成率"],
    },
    {
        "title": "Agent工具调用测试方法",
        "snippet": "工具调用测试需要检查是否该调用工具、工具名是否正确、参数是否完整、工具失败后是否能恢复。",
        "url": "mock://search/tool-calling-test",
        "keywords": ["agent", "工具", "调用", "测试", "方法"],
    },
    {
        "title": "多步骤Agent任务评估",
        "snippet": "多步骤任务要关注步骤规划、调用顺序、上下文传递、最终汇总是否覆盖全部子任务。",
        "url": "mock://search/multi-step-agent-eval",
        "keywords": ["多步骤", "agent", "规划", "上下文"],
    },
]


def search_tool(query: str) -> ToolResult:
    """
    Return deterministic mocked search results.
    """
    tool_name = "search"
    normalized_query = query.strip().lower() if query else ""
    if not normalized_query:
        return fail(tool_name, "query is empty")

    query_terms = set(normalized_query.split())
    matches = []
    for item in SEARCH_RESULTS:
        haystack = " ".join(
            [item["title"], item["snippet"], " ".join(item["keywords"])]
        ).lower()
        score = sum(1 for term in query_terms if term in haystack)
        if normalized_query in haystack:
            score += 2
        if score > 0:
            matches.append(
                {
                    "title": item["title"],
                    "snippet": item["snippet"],
                    "url": item["url"],
                    "score": score,
                }
            )

    if not matches:
        matches = [
            {
                "title": SEARCH_RESULTS[0]["title"],
                "snippet": SEARCH_RESULTS[0]["snippet"],
                "url": SEARCH_RESULTS[0]["url"],
                "score": 0,
            }
        ]

    matches.sort(key=lambda item: item["score"], reverse=True)
    return ok(
        tool_name,
        {
            "query": query,
            "results": matches[:3],
        },
    )


DATABASE_TABLES = {
    "orders": [
        {"order_id": "O-10001", "user_id": 1001, "amount": 129.0, "status": "paid"},
        {"order_id": "O-10002", "user_id": 1001, "amount": 59.9, "status": "paid"},
        {"order_id": "O-10003", "user_id": 1002, "amount": 88.0, "status": "refunded"},
    ]
}


def database_query_tool(sql: str) -> ToolResult:
    """
    Execute a tiny allowlisted SQL-like query against mocked order data.
    """
    tool_name = "database_query"
    normalized_sql = sql.strip().lower() if sql else ""
    if not normalized_sql:
        return fail(tool_name, "sql is empty")

    if not normalized_sql.startswith("select "):
        return fail(tool_name, "only select queries are allowed")
    if " from orders" not in normalized_sql:
        return fail(tool_name, "only the orders table is available")

    user_match = re.search(r"user_id\s*=\s*(\d+)", normalized_sql)
    if not user_match:
        return fail(tool_name, "where user_id = <number> is required")

    user_id = int(user_match.group(1))
    rows = [row for row in DATABASE_TABLES["orders"] if row["user_id"] == user_id]

    if "count(*)" in normalized_sql:
        return ok(
            tool_name,
            {
                "sql": sql,
                "rows": [{"count": len(rows)}],
            },
        )

    return ok(
        tool_name,
        {
            "sql": sql,
            "rows": rows,
        },
    )


TOOLS: dict[str, Callable[..., ToolResult]] = {
    "calculator": calculator_tool,
    "weather": weather_tool,
    "search": search_tool,
    "local_doc_search": local_doc_search_tool,
    "document_search": document_search_tool,
    "database_query": database_query_tool,
}


def call_tool(tool_name: str, **kwargs: Any) -> ToolResult:
    tool = TOOLS.get(tool_name)
    if not tool:
        return fail(tool_name, f"unknown tool: {tool_name}")
    return tool(**kwargs)


if __name__ == "__main__":
    print(call_tool("calculator", expression="(12 + 8) * 3"))
    print(call_tool("weather", city="北京"))
    print(call_tool("local_doc_search", query="tool calling"))
    print(call_tool("search", query="Agent工具调用测试方法"))
    print(call_tool("database_query", sql="select count(*) from orders where user_id = 1001"))
