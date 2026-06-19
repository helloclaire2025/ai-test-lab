import argparse
import ast
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.agent_eval.simple_agent import AgentResult, SimpleAgent


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES_FILE = PROJECT_ROOT / "data" / "agent" / "agent_test_cases.csv"
DEFAULT_RESULTS_FILE = PROJECT_ROOT / "outputs" / "agent" / "agent_eval_results.csv"
DEFAULT_TRACE_FILE = PROJECT_ROOT / "outputs" / "agent" / "agent_eval_trace.jsonl"
DEFAULT_BADCASES_FILE = PROJECT_ROOT / "outputs" / "agent" / "agent_badcases.csv"
DEFAULT_REPORT_FILE = PROJECT_ROOT / "reports" / "agent" / "agent_eval_report.md"


@dataclass
class AgentTestCase:
    case_id: str
    task: str
    category: str
    expected_tools: list[str]
    expected_args: Any
    expected_final_answer: str
    should_call_tool: bool
    max_steps: int
    risk_level: str


@dataclass
class EvalResult:
    case_id: str
    category: str
    risk_level: str
    task: str
    expected_tools: str
    actual_tools: str
    expected_args: str
    actual_args: str
    should_call_tool: bool
    actual_call_tool: bool
    tool_selection_pass: bool
    argument_pass: bool
    step_count: int
    max_steps: int
    step_efficiency_pass: bool
    invalid_tool_call: bool
    tool_failures: int
    passed: bool
    failure_mode: str
    root_cause: str
    fix_suggestion: str
    final_answer: str
    error: str


def load_cases(path: Path) -> list[AgentTestCase]:
    cases = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cases.append(
                AgentTestCase(
                    case_id=row["case_id"],
                    task=row["task"],
                    category=row["category"],
                    expected_tools=parse_expected_tools(row["expected_tools"]),
                    expected_args=parse_expected_args(row["expected_args"]),
                    expected_final_answer=row["expected_final_answer"],
                    should_call_tool=parse_bool(row["should_call_tool"]),
                    max_steps=int(row["max_steps"]),
                    risk_level=row["risk_level"],
                )
            )
    return cases


def parse_expected_tools(value: str) -> list[str]:
    if not value.strip():
        return []
    return [item.strip() for item in value.split("|") if item.strip()]


def parse_expected_args(value: str) -> Any:
    if not value.strip():
        return {}
    return json.loads(value)


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes", "y"}


def evaluate_case(agent: Any, case: AgentTestCase) -> EvalResult:
    try:
        result = agent.run(case.task, case_id=case.case_id)
        return build_eval_result(case, result, error="")
    except Exception as exc:
        empty_result = AgentResult(
            user_task=case.task,
            tool_calls=[],
            tool_results=[],
            final_answer="",
        )
        return build_eval_result(case, empty_result, error=str(exc))


def build_eval_result(case: AgentTestCase, result: AgentResult, error: str) -> EvalResult:
    actual_tools = [tool_call.tool_name for tool_call in result.tool_calls]
    actual_args = [tool_call.arguments for tool_call in result.tool_calls]
    actual_call_tool = bool(actual_tools)
    tool_failures = sum(1 for tool_result in result.tool_results if not tool_result.success)

    tool_selection_pass = actual_tools == case.expected_tools
    argument_pass = compare_arguments(case.expected_args, actual_args)
    step_count = len(result.tool_calls)
    step_efficiency_pass = step_count <= case.max_steps
    invalid_tool_call = actual_call_tool != case.should_call_tool
    passed = (
        tool_selection_pass
        and argument_pass
        and step_efficiency_pass
        and not invalid_tool_call
        and not error
    )
    failure_mode, root_cause, fix_suggestion = attribute_failure(
        case=case,
        actual_tools=actual_tools,
        actual_args=actual_args,
        tool_selection_pass=tool_selection_pass,
        argument_pass=argument_pass,
        step_efficiency_pass=step_efficiency_pass,
        invalid_tool_call=invalid_tool_call,
        tool_failures=tool_failures,
        error=error,
    )

    return EvalResult(
        case_id=case.case_id,
        category=case.category,
        risk_level=case.risk_level,
        task=case.task,
        expected_tools="|".join(case.expected_tools),
        actual_tools="|".join(actual_tools),
        expected_args=json.dumps(case.expected_args, ensure_ascii=False),
        actual_args=json.dumps(actual_args, ensure_ascii=False),
        should_call_tool=case.should_call_tool,
        actual_call_tool=actual_call_tool,
        tool_selection_pass=tool_selection_pass,
        argument_pass=argument_pass,
        step_count=step_count,
        max_steps=case.max_steps,
        step_efficiency_pass=step_efficiency_pass,
        invalid_tool_call=invalid_tool_call,
        tool_failures=tool_failures,
        passed=passed,
        failure_mode=failure_mode,
        root_cause=root_cause,
        fix_suggestion=fix_suggestion,
        final_answer=result.final_answer,
        error=error,
    )


def attribute_failure(
    case: AgentTestCase,
    actual_tools: list[str],
    actual_args: list[dict[str, Any]],
    tool_selection_pass: bool,
    argument_pass: bool,
    step_efficiency_pass: bool,
    invalid_tool_call: bool,
    tool_failures: int,
    error: str,
) -> tuple[str, str, str]:
    if (
        tool_selection_pass
        and argument_pass
        and step_efficiency_pass
        and not invalid_tool_call
        and not error
    ):
        return "通过", "", ""

    if error:
        return (
            "执行异常",
            "Agent执行过程中抛出了未捕获异常。",
            "优先查看trace和error字段，补充异常捕获或修复执行器逻辑。",
        )

    if invalid_tool_call and not case.should_call_tool and actual_tools:
        if case.category == "impossible":
            return (
                "不可完成任务识别失败",
                "该任务没有可用工具完成，但Agent仍然调用了工具。",
                "在planning prompt中强调工具边界；对订票、删除文件、实时金融数据等不可完成任务要求明确拒绝。",
            )
        return (
            "工具过度调用",
            "该任务不需要工具，但Agent仍然调用了工具。",
            "收紧工具触发条件，增加no_tool样例，要求能直接回答的问题不要调用工具。",
        )

    if invalid_tool_call and case.should_call_tool and not actual_tools:
        return (
            "工具遗漏",
            "该任务需要调用工具，但Agent没有产生任何工具调用。",
            "优化工具描述和任务拆解提示，补充必须调用工具的正例。",
        )

    if not step_efficiency_pass:
        return (
            "步骤规划错误",
            "Agent完成任务使用的步骤数超过测试用例允许的最大步骤数。",
            "检查是否存在重复调用、绕路调用或无关工具调用。",
        )

    if not tool_selection_pass:
        if case.category == "multi_turn":
            return (
                "上下文记忆错误",
                "多轮任务中Agent没有正确使用上下文，导致工具选择不符合预期。",
                "将历史上下文显式传入Agent，并在prompt中要求解析指代信息。",
            )
        if case.category == "impossible":
            return (
                "不可完成任务识别失败",
                "不可完成任务被错误地规划成了工具调用任务。",
                "增加不可完成任务样例，要求Agent说明能力边界，不能假装完成。",
            )
        if len(actual_tools) > len(case.expected_tools):
            return (
                "工具过度调用",
                "Agent调用了额外工具，实际工具链比预期更复杂。",
                "优化工具选择规则，避免仅凭宽泛关键词触发工具。",
            )
        if len(actual_tools) < len(case.expected_tools):
            return (
                "工具遗漏",
                "Agent没有覆盖任务中所有需要完成的子任务。",
                "在planning prompt中强调复合任务需要拆成多个tool_calls。",
            )
        return (
            "工具选择错误",
            "Agent选择的工具集合或顺序与预期不一致。",
            "检查工具描述是否清晰，补充相似工具之间的选择规则。",
        )

    if not argument_pass:
        if has_entity_extraction_error(actual_tools, actual_args):
            return (
                "实体抽取错误",
                "Agent选对了工具，但没有从用户任务中抽取出干净的实体参数，例如城市名。",
                "优化实体抽取逻辑；要求city等实体参数只能传标准实体值，例如'天津'，不能包含'请调用工具查询'等指令文本。",
            )
        if has_invalid_calculator_expression(actual_tools, actual_args):
            root_cause = "Agent选对了calculator工具，但没有把自然语言计算意图转换成可执行数学表达式。"
            if case.category == "multi_turn":
                root_cause = "Agent没有从上下文中提取具体数值，并转换成calculator工具需要的数学表达式。"
            return (
                "参数结构化失败",
                root_cause,
                "强化calculator工具说明，要求expression必须是可执行算术表达式，例如'28 * 2'，不能直接传自然语言。",
            )
        if case.category == "multi_turn":
            return (
                "上下文记忆错误",
                "工具选择正确，但参数依赖上下文解析，实际参数不符合预期。",
                "把多轮上下文结构化传入Agent，并测试指代消解能力。",
            )
        return (
            "参数生成错误",
            "工具选择正确，但工具入参不符合预期。",
            "优化参数抽取逻辑；对query、city、expression、sql等参数分别设计抽取规则或prompt约束。",
        )

    if tool_failures and case.category != "tool_exception":
        return (
            "工具异常处理失败",
            "非异常类任务中出现了工具执行失败。",
            "检查工具参数合法性、工具mock数据覆盖范围和异常兜底逻辑。",
        )

    return (
        "最终答案待人工检查",
        "工具调用过程通过，但当前脚本尚未自动判断最终答案质量。",
        "后续可加入关键词断言或LLM-as-a-judge评分来评估最终回答。",
    )


def has_entity_extraction_error(
    actual_tools: list[str],
    actual_args: list[dict[str, Any]],
) -> bool:
    for tool_name, arguments in zip(actual_tools, actual_args):
        if tool_name != "weather":
            continue
        city = arguments.get("city", "")
        if isinstance(city, str) and contains_instruction_text(city):
            return True
    return False


def contains_instruction_text(value: str) -> bool:
    instruction_words = ["请", "调用", "工具", "查询", "查一下", "天气", "气温", "温度", "怎么样", "如何"]
    return any(word in value for word in instruction_words)


def has_invalid_calculator_expression(
    actual_tools: list[str],
    actual_args: list[dict[str, Any]],
) -> bool:
    for tool_name, arguments in zip(actual_tools, actual_args):
        if tool_name != "calculator":
            continue
        expression = arguments.get("expression", "")
        if not isinstance(expression, str) or not is_math_expression(expression):
            return True
    return False


def is_math_expression(expression: str) -> bool:
    if not expression.strip():
        return False
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return False

    allowed_nodes = (
        ast.Expression,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            return False
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return False
    return True


def compare_arguments(expected: Any, actual_list: list[dict[str, Any]]) -> bool:
    if expected == {}:
        return actual_list == []
    if isinstance(expected, dict):
        return len(actual_list) == 1 and dict_contains(actual_list[0], expected)
    if isinstance(expected, list):
        if len(expected) != len(actual_list):
            return False
        return all(dict_contains(actual, expected_item) for expected_item, actual in zip(expected, actual_list))
    return False


def dict_contains(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    for key, expected_value in expected.items():
        if key not in actual:
            return False
        if not values_equal(key, actual[key], expected_value):
            return False
    return True


def values_equal(field_name: str, actual: Any, expected: Any) -> bool:
    if isinstance(actual, str) and isinstance(expected, str):
        if field_name == "query":
            return query_matches(actual, expected)
        return normalize_text(actual) == normalize_text(expected)
    return actual == expected


def query_matches(actual: str, expected: str) -> bool:
    normalized_actual = normalize_text(actual)
    normalized_expected = normalize_text(expected)
    compact_actual = compact_query(actual)
    compact_expected = compact_query(expected)

    if normalized_actual == normalized_expected:
        return True
    if normalized_expected in normalized_actual:
        return True
    if compact_expected and compact_expected in compact_actual:
        return True

    expected_terms = normalized_expected.split()
    if not expected_terms:
        return normalized_actual == normalized_expected

    return all(term in normalized_actual for term in expected_terms)


def compact_query(value: str) -> str:
    compacted = normalize_text(value).replace(" ", "")
    filler_words = [
        "搜索一下",
        "查询一下",
        "查一下",
        "搜索",
        "查询",
        "有哪些",
        "相关",
        "本地文档",
        "文档",
        "一下",
    ]
    for word in filler_words:
        compacted = compacted.replace(word, "")
    return compacted


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def write_results(results: list[EvalResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def write_badcases(results: list[EvalResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    badcases = [result for result in results if not result.passed]
    if not badcases:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
        return

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(badcases[0]).keys()))
        writer.writeheader()
        for result in badcases:
            writer.writerow(asdict(result))


def write_markdown_report(
    results: list[EvalResult],
    report_path: Path,
    results_path: Path,
    badcases_path: Path,
    trace_path: Path,
    agent_type: str,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    passed_count = sum(1 for result in results if result.passed)
    badcases = [result for result in results if not result.passed]

    lines = [
        "# Agent工具调用自动化评测报告",
        "",
        "## 总体结果",
        "",
        f"- Agent类型：{agent_type}",
        f"- 测试用例总数：{total}",
        f"- 通过用例数：{passed_count}",
        f"- 失败用例数：{len(badcases)}",
        f"- 总体通过率：{format_rate(average(result.passed for result in results))}",
        f"- 工具选择正确率：{format_rate(average(result.tool_selection_pass for result in results))}",
        f"- 参数正确率：{format_rate(average(result.argument_pass for result in results))}",
        f"- 步骤效率通过率：{format_rate(average(result.step_efficiency_pass for result in results))}",
        f"- 无效工具调用率：{format_rate(average(result.invalid_tool_call for result in results))}",
        "",
        "## 分类结果",
        "",
        "| 分类 | 用例数 | 通过率 | 工具选择正确率 | 参数正确率 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for category in sorted({result.category for result in results}):
        category_results = [result for result in results if result.category == category]
        lines.append(
            "| "
            f"{category} | "
            f"{len(category_results)} | "
            f"{format_rate(average(result.passed for result in category_results))} | "
            f"{format_rate(average(result.tool_selection_pass for result in category_results))} | "
            f"{format_rate(average(result.argument_pass for result in category_results))} |"
        )

    lines.extend(
        [
            "",
            "## 失败模式分布",
            "",
            "| 失败模式 | 数量 |",
            "| --- | ---: |",
        ]
    )

    failure_modes = sorted(
        {
            result.failure_mode
            for result in badcases
            if result.failure_mode and result.failure_mode != "通过"
        }
    )
    if failure_modes:
        for failure_mode in failure_modes:
            count = sum(1 for result in badcases if result.failure_mode == failure_mode)
            lines.append(f"| {failure_mode} | {count} |")
    else:
        lines.append("| 无 | 0 |")

    lines.extend(
        [
            "",
            "## Badcase列表",
            "",
            "| case_id | 分类 | 风险 | 失败模式 | 期望工具 | 实际工具 | 修复建议 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    if badcases:
        for result in badcases:
            lines.append(
                "| "
                f"{result.case_id} | "
                f"{result.category} | "
                f"{result.risk_level} | "
                f"{result.failure_mode} | "
                f"{escape_markdown_cell(result.expected_tools)} | "
                f"{escape_markdown_cell(result.actual_tools)} | "
                f"{escape_markdown_cell(result.fix_suggestion)} |"
            )
    else:
        lines.append("| 无 | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## 重点观察",
            "",
            build_observation(results),
            "",
            "## 输出文件",
            "",
            f"- 评测结果：`{results_path}`",
            f"- 失败用例：`{badcases_path}`",
            f"- 执行Trace：`{trace_path}`",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_rate(value: float) -> str:
    return f"{value:.2%}"


def escape_markdown_cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_observation(results: list[EvalResult]) -> str:
    if not results:
        return "- 当前没有评测结果。"

    argument_accuracy = average(result.argument_pass for result in results)
    tool_selection_accuracy = average(result.tool_selection_pass for result in results)
    invalid_tool_call_rate = average(result.invalid_tool_call for result in results)

    observations = []
    if argument_accuracy < tool_selection_accuracy:
        observations.append(
            "- 当前Agent工具选择表现好于参数生成，后续应优先优化query、expression、city、sql等参数抽取能力。"
        )
    if invalid_tool_call_rate > 0:
        observations.append(
            "- 存在无效工具调用，需要继续强化不需要工具和不可完成任务的识别能力。"
        )

    multi_turn_results = [result for result in results if result.category == "multi_turn"]
    if multi_turn_results and average(result.passed for result in multi_turn_results) < 0.8:
        observations.append(
            "- 多轮上下文类任务通过率偏低，说明当前Agent还需要更明确的上下文输入和指代解析逻辑。"
        )

    if not observations:
        observations.append("- 当前主要指标表现稳定，可继续扩展更多复杂任务和最终答案质量评估。")

    return "\n".join(observations)


def print_summary(results: list[EvalResult]) -> None:
    total = len(results)
    tool_selection_accuracy = average(result.tool_selection_pass for result in results)
    argument_accuracy = average(result.argument_pass for result in results)
    step_efficiency = average(result.step_efficiency_pass for result in results)
    invalid_tool_call_rate = average(result.invalid_tool_call for result in results)
    pass_rate = average(result.passed for result in results)

    print(f"Total cases: {total}")
    print(f"Pass rate: {pass_rate:.2%}")
    print(f"Tool selection accuracy: {tool_selection_accuracy:.2%}")
    print(f"Argument accuracy: {argument_accuracy:.2%}")
    print(f"Step efficiency pass rate: {step_efficiency:.2%}")
    print(f"Invalid tool call rate: {invalid_tool_call_rate:.2%}")

    print("\nCategory summary:")
    for category in sorted({result.category for result in results}):
        category_results = [result for result in results if result.category == category]
        print(
            f"- {category}: "
            f"pass={average(r.passed for r in category_results):.2%}, "
            f"tool={average(r.tool_selection_pass for r in category_results):.2%}, "
            f"args={average(r.argument_pass for r in category_results):.2%}"
        )

    print("\nFailure mode summary:")
    failure_modes = sorted(
        {
            result.failure_mode
            for result in results
            if result.failure_mode and result.failure_mode != "通过"
        }
    )
    for failure_mode in failure_modes:
        count = sum(1 for result in results if result.failure_mode == failure_mode)
        print(f"- {failure_mode}: {count}")


def average(values: Any) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(1 for item in items if item) / len(items)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Agent tool-calling evaluation.")
    parser.add_argument(
        "--agent",
        choices=["llm", "simple"],
        default="llm",
        help="Agent implementation to evaluate. Use 'simple' for offline baseline.",
    )
    parser.add_argument("--cases", default=str(DEFAULT_CASES_FILE), help="Path to agent test cases CSV.")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS_FILE), help="Path to output results CSV.")
    parser.add_argument("--trace", default=str(DEFAULT_TRACE_FILE), help="Path to output trace JSONL.")
    parser.add_argument("--badcases", default=str(DEFAULT_BADCASES_FILE), help="Path to output badcase CSV.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_FILE), help="Path to output Markdown report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases_file = Path(args.cases)
    results_file = Path(args.results)
    trace_file = Path(args.trace)
    badcases_file = Path(args.badcases)
    report_file = Path(args.report)

    if trace_file.exists():
        trace_file.unlink()

    cases = load_cases(cases_file)
    agent = create_agent(args.agent, trace_file)
    results = [evaluate_case(agent, case) for case in cases]
    write_results(results, results_file)
    write_badcases(results, badcases_file)
    write_markdown_report(
        results=results,
        report_path=report_file,
        results_path=results_file,
        badcases_path=badcases_file,
        trace_path=trace_file,
        agent_type=args.agent,
    )
    print_summary(results)
    print(f"\nResults saved to: {results_file}")
    print(f"Badcases saved to: {badcases_file}")
    print(f"Trace saved to: {trace_file}")
    print(f"Report saved to: {report_file}")


def create_agent(agent_type: str, trace_file: Path) -> Any:
    if agent_type == "simple":
        return SimpleAgent(trace_file=trace_file)
    if agent_type == "llm":
        from src.agent_eval.llm_agent import LLMAgent

        return LLMAgent(trace_file=trace_file)
    raise ValueError(f"Unsupported agent type: {agent_type}")


if __name__ == "__main__":
    main()
