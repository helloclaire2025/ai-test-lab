# AI Test Lab

AI Test Lab is a portfolio project for LLM, RAG, and Agent testing. It turns uncertain AI application behavior into test cases, traces, metrics, badcase analysis, and reports.

The main project is an Agent tool-calling automated evaluation platform. It evaluates whether an Agent selects the right tools, generates correct arguments, handles tool errors, refuses impossible tasks, and preserves multi-turn context.

## What This Project Covers

- LLM output quality evaluation
- Prompt regression testing
- Rule-based assertions
- LLM-as-a-judge scoring
- RAG retrieval and generation evaluation
- Agent tool-calling evaluation
- Trace recording
- Badcase attribution
- Markdown report generation

## Project Structure

```text
ai-test-lab/
  configs/                 # Model and threshold configs
  data/
    llm/                   # Prompt test cases
    rag/                   # RAG cases and board game knowledge base
    agent/                 # Agent tool-calling test cases
  src/
    common/                # Shared LLM client
    llm_eval/              # LLM evaluation scripts
    rag_eval/              # RAG retrieval/generation evaluation
    agent_eval/            # Agent tools, agents, evaluator, reports
  reports/                 # Example Markdown reports
  outputs/                 # Runtime outputs, ignored by git
  docs/                    # Architecture notes
```

## Quick Start

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create a local `.env` based on `.env.example`:

```powershell
copy .env.example .env
```

Set your model API key:

```powershell
$env:DEEPSEEK_API_KEY="your_api_key_here"
```

## Run Agent Evaluation

Offline baseline with the rule-based agent:

```powershell
python -m src.agent_eval.agent_eval --agent simple
```

LLM Agent evaluation:

```powershell
python -m src.agent_eval.agent_eval --agent llm
```

Generated files:

```text
outputs/agent/agent_eval_results.csv
outputs/agent/agent_badcases.csv
outputs/agent/agent_eval_trace.jsonl
reports/agent/agent_eval_report.md
```

## Run RAG Retrieval Evaluation

```powershell
python -m src.rag_eval.retrieval_eval
```

Generated file:

```text
outputs/rag/retrieval_eval_results.csv
```

## Run RAG Generation Evaluation

This step calls an LLM judge and requires `DEEPSEEK_API_KEY`.

```powershell
python -m src.rag_eval.generation_eval
```

Generated files:

```text
outputs/rag/generation_eval_results.csv
reports/rag/rag_badcase_report.md
```

## Run LLM Judge Evaluation

```powershell
python -m src.llm_eval.llm_judge_eval
```

Generated files:

```text
outputs/llm/llm_judge_results.csv
reports/llm/llm_eval_report.md
```

## Agent Evaluation Metrics

- Tool selection accuracy
- Argument accuracy
- Step efficiency
- Invalid tool call rate
- Pass rate by task category
- Failure mode distribution

## Agent Failure Modes

- Tool selection error
- Argument generation error
- Parameter structuring failure
- Entity extraction error
- Over-calling tools
- Context memory error
- Impossible task recognition failure
- Tool exception handling failure

## Test Case Categories

- Single-tool task
- Multi-tool task
- No-tool task
- Tool exception task
- Invalid input task
- Impossible task
- Multi-turn context task

## Portfolio Value

This project demonstrates how traditional test development skills can be applied to AI applications:

- Test case design
- Automation framework design
- Trace-based debugging
- Metrics and reporting
- Badcase attribution
- Regression testing for AI behavior

## Notes

- Runtime outputs are ignored by git.
- API keys must be provided via environment variables.
- Local embedding models should not be committed to the repository.
- Chroma vector databases are generated under `outputs/rag/` and ignored by git.
