# RAG Badcase Report

## Summary

- Generation cases: 15
- Passed: 13
- Failed: 2
- Pass rate: 86.67%
- Retrieval expected-doc hit rate: 100.00%
- Avg answer relevancy: 4.27/5
- Avg faithfulness: 5.00/5
- Avg citation score: 4.33/5
- Avg hallucination risk: 0.00/5

## Badcase Attribution

| Attribution Type | Count |
|---|---:|
| 切分问题 | 1 |
| 模型生成问题 | 1 |

## Failed Cases

| Case ID | Category | Attribution | Relevancy | Faithfulness | Citation | Hallucination | Reason |
|---|---|---|---:|---:|---:|---:|---|
| rag_003_single_mechanism | single_doc | 模型生成问题 | 3.0 | 5.0 | 5.0 | 0.0 | 模型只回答引擎构筑，缺少手牌管理、板块放置等其他核心机制，回答不完整。 |
| rag_005_multi_two_player_compare | multi_doc | 切分问题 | 3.0 | 5.0 | 5.0 | 0.0 | 模型只回答了一个游戏（魔戒圣战），未提及星球大战反叛军，回答不完整。 |

## Attribution Rules

- 文档问题: expected answer 可能不在资料中，或资料本身不完整。
- 切分问题: 只召回了部分 expected_doc，可能需要调整 chunk size/overlap。
- 检索问题: expected_doc 没有进入 top-k。
- Prompt问题: 召回正确但没有引用来源，或回答格式没有遵守要求。
- 模型生成问题: 召回正确但回答不相关、不忠实或疑似幻觉。
- 问题超出知识库: expected_doc 为 NONE，理想回答应说明资料不足。
