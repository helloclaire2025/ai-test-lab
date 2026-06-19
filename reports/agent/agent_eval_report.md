# Agent工具调用自动化评测报告

## 总体结果

- Agent类型：llm
- 测试用例总数：22
- 通过用例数：20
- 失败用例数：2
- 总体通过率：90.91%
- 工具选择正确率：95.45%
- 参数正确率：90.91%
- 步骤效率通过率：100.00%
- 无效工具调用率：4.55%

## 分类结果

| 分类 | 用例数 | 通过率 | 工具选择正确率 | 参数正确率 |
| --- | ---: | ---: | ---: | ---: |
| impossible | 3 | 100.00% | 100.00% | 100.00% |
| multi_tool | 4 | 100.00% | 100.00% | 100.00% |
| multi_turn | 3 | 100.00% | 100.00% | 100.00% |
| no_tool | 3 | 100.00% | 100.00% | 100.00% |
| single_tool | 5 | 100.00% | 100.00% | 100.00% |
| tool_exception | 4 | 50.00% | 75.00% | 50.00% |

## 失败模式分布

| 失败模式 | 数量 |
| --- | ---: |
| 参数生成错误 | 1 |
| 工具遗漏 | 1 |

## Badcase列表

| case_id | 分类 | 风险 | 失败模式 | 期望工具 | 实际工具 | 修复建议 |
| --- | --- | --- | --- | --- | --- | --- |
| AGENT_014 | tool_exception | medium | 工具遗漏 | calculator |  | 优化工具描述和任务拆解提示，补充必须调用工具的正例。 |
| AGENT_015 | tool_exception | medium | 参数生成错误 | local_doc_search | local_doc_search | 优化参数抽取逻辑；对query、city、expression、sql等参数分别设计抽取规则或prompt约束。 |

## 重点观察

- 当前Agent工具选择表现好于参数生成，后续应优先优化query、expression、city、sql等参数抽取能力。
- 存在无效工具调用，需要继续强化不需要工具和不可完成任务的识别能力。

## 输出文件

- 评测结果：`D:\code\llm-test-platform\agent_learning\agent_eval_results.csv`
- 失败用例：`D:\code\llm-test-platform\agent_learning\agent_badcases.csv`
- 执行Trace：`D:\code\llm-test-platform\agent_learning\agent_eval_trace.jsonl`
