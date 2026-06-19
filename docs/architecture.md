# Architecture

## Goal

AI Test Lab provides a small but complete evaluation workflow for LLM, RAG, and Agent applications.

The core idea is:

```text
test cases -> model / agent execution -> trace -> metrics -> badcase attribution -> report
```

## Modules

### LLM Evaluation

Input:

- `data/llm/prompt_test_cases.csv`

Capabilities:

- Batch model calls
- Rule-based assertions
- LLM-as-a-judge scoring
- Markdown report generation

### RAG Evaluation

Input:

- `data/rag/boardgames/`
- `data/rag/rag_eval_cases.csv`

Capabilities:

- Document chunking
- Embedding generation
- Chroma retrieval
- Expected document hit evaluation
- Context recall
- Generation quality evaluation
- Faithfulness and hallucination risk scoring

### Agent Evaluation

Input:

- `data/agent/agent_test_cases.csv`

Capabilities:

- Mock tool suite
- Simple rule-based baseline agent
- LLM Agent
- Trace recording
- Tool selection scoring
- Argument scoring
- Badcase attribution
- Markdown report generation

## Trace Design

Agent trace records both model decisions and tool execution:

```json
{
  "trace_id": 1,
  "step_id": 1,
  "case_id": "AGENT_001",
  "event_type": "llm",
  "phase": "planning",
  "tool_name": "",
  "tool_args": {},
  "tool_result": null,
  "model_message": "...",
  "latency_ms": 1200,
  "token_usage": {},
  "status": "success",
  "error": ""
}
```

`trace_id` is globally increasing in the trace file.

`step_id` starts from 1 inside each test case.

## Why Mock Tools

Mock tools make Agent evaluation deterministic and repeatable. The project uses mock tools for:

- Calculator
- Weather query
- Search
- Local document search
- Database query

This allows the evaluator to focus on whether the Agent selects the correct tool and generates clean structured arguments.
