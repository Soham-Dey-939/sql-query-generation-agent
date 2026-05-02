# Agentic SQL Query Generator
### LangGraph + Gemma (Ollama) · ReAct pattern · SQLite

---

## Files

```
sql_agent/
├── agent.py        ← LangGraph graph: reason_node + tool_node + router
├── state.py        ← AgentState TypedDict (messages with add_messages reducer)
├── tools.py        ← @tool functions: get_schema, validate_sql, run_query
├── seed_db.py      ← Creates shop.db with sample data
├── main.py         ← Interactive CLI
└── requirements.txt
```

---

## Setup (3 steps)

```bash
# 1. Install Ollama + pull the model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:4b

# 2. Install Python packages
pip install -r requirements.txt

# 3. Seed the DB and run
python main.py --seed
```

---

## How the ReAct loop works in this code

```
User question (HumanMessage)
         ↓
   [reason_node]  ← Gemma + tools bound → decides to call get_schema
         ↓
   [should_continue] → "tools"
         ↓
   [tool_node]    ← LangGraph executes get_schema(), appends ToolMessage
         ↓
   [reason_node]  ← Gemma reads schema → decides to call run_query
         ↓
   [should_continue] → "tools"
         ↓
   [tool_node]    ← executes run_query(), appends ToolMessage with rows
         ↓
   [reason_node]  ← Gemma sees results → writes final answer (no tool_calls)
         ↓
   [should_continue] → END
         ↓
   Final answer returned
```

Key concept: `state["messages"]` grows on every node visit.
The entire history is the agent's memory.

---

## Key concepts demonstrated

| Concept | Where in code |
|---|---|
| ReAct loop | `should_continue()` router + graph edges in `agent.py` |
| Tool binding | `llm.bind_tools(tools)` in `agent.py` |
| State / memory | `add_messages` reducer in `state.py` |
| Tool definitions | `@tool` decorator + docstrings in `tools.py` |
| Self-correction | `run_query` returns errors as data (JSON), not exceptions |
| Safety guard | `validate_sql` + `run_query` both reject non-SELECT statements |
| Schema grounding | `get_schema` called by model before any SQL is written |

---

## Swap to a bigger model

```python
# In agent.py, change:
llm = ChatOllama(model="gemma3:4b",  temperature=0)
# to:
llm = ChatOllama(model="gemma3:12b", temperature=0)
```

Or use any other Ollama model that supports tool calling
(llama3.1, qwen2.5, mistral-nemo, etc.).

---

## Example session trace

```
Question: Who are the top 3 customers by total spend?

[Step 1] Gemma → tool call: get_schema({})
[Step 2] Tool result: {"tables": ["customers", "products", "orders"]}
[Step 3] Gemma → tool call: get_schema({"table_name": "orders"})
[Step 4] Tool result: {"columns": [{"name": "customer_id"...}, ...]}
[Step 5] Gemma → tool call: get_schema({"table_name": "customers"})
[Step 6] Tool result: {"columns": [{"name": "name"...}, ...]}
[Step 7] Gemma → tool call: run_query({"sql": "SELECT c.name, SUM(o.quantity * p.price)..."})
[Step 8] Tool result: {"rows": [{"name": "Alice Chen", ...}, ...]}
[Step 9] Gemma → final answer

Final answer:
The top 3 customers by total spend are:
1. Alice Chen — $487.20
2. Bob Patel — $392.50
3. Carol Müller — $344.00

SQL used:
SELECT c.name, SUM(o.quantity * p.price) AS total_spend
FROM orders o
JOIN customers c ON o.customer_id = c.id
JOIN products p  ON o.product_id  = p.id
WHERE o.status = 'completed'
GROUP BY c.id
ORDER BY total_spend DESC
LIMIT 3;
```
