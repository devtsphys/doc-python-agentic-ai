# LangChain & LangGraph Agentic AI Reference Card

**Version:** LangChain 0.3.x | LangGraph 0.2.x  
**Last Updated:** February 2026

-----

## Table of Contents

1. [Quick Start](#quick-start)
1. [Core Concepts](#core-concepts)
1. [LangChain Components](#langchain-components)
1. [LangGraph Components](#langgraph-components)
1. [Method Reference Tables](#method-reference-tables)
1. [Agent Patterns](#agent-patterns)
1. [Advanced Techniques](#advanced-techniques)
1. [Code Examples](#code-examples)
1. [Best Practices](#best-practices)
1. [Troubleshooting](#troubleshooting)

-----

## Quick Start

### Installation

```bash
pip install langchain langchain-openai langchain-anthropic langgraph
pip install langchain-community  # For additional integrations
pip install langsmith  # For debugging and tracing
```

### Basic Agent Setup

```python
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool

# Define a tool
@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return str(eval(expression))

# Create LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Create agent
agent = create_openai_functions_agent(llm, [calculator], prompt)
agent_executor = AgentExecutor(agent=agent, tools=[calculator])

# Run
result = agent_executor.invoke({"input": "What is 25 * 4 + 10?"})
```

-----

## Core Concepts

### Agent Architecture

An **agent** consists of:

- **LLM (Language Model)**: The reasoning engine
- **Tools**: Functions the agent can call
- **Memory**: Storage for conversation history
- **Prompt Template**: Instructions for the agent
- **Parser**: Interprets LLM output to determine actions

### Key Terminology

|Term           |Definition                                             |
|---------------|-------------------------------------------------------|
|**Agent**      |System that uses an LLM to decide which actions to take|
|**Tool**       |Function that an agent can invoke                      |
|**Chain**      |Sequence of calls to components (LLMs, tools, etc.)    |
|**Runnable**   |Base abstraction for invokable components              |
|**Memory**     |Mechanism to store and retrieve conversation history   |
|**Retriever**  |Component that retrieves documents from a data source  |
|**VectorStore**|Database for storing and searching embeddings          |
|**Graph**      |State machine defining agent workflow (LangGraph)      |
|**Node**       |Individual step in a graph                             |
|**Edge**       |Connection between nodes in a graph                    |
|**State**      |Shared data structure passed through the graph         |

### Agent Types

1. **OpenAI Functions Agent**: Uses OpenAI’s function calling
1. **ReAct Agent**: Reasoning + Acting pattern
1. **Structured Chat Agent**: For structured input/output
1. **Self-Ask with Search**: Breaks down questions into sub-questions
1. **Plan-and-Execute**: Plans steps then executes them
1. **Custom Graph Agents**: Built with LangGraph

-----

## LangChain Components

### 1. Language Models

#### Chat Models

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# OpenAI
llm = ChatOpenAI(
    model="gpt-4",
    temperature=0.7,
    max_tokens=1000,
    timeout=30,
    max_retries=2
)

# Anthropic
llm = ChatAnthropic(
    model="claude-3-5-sonnet-20241022",
    temperature=0,
    max_tokens=4096
)
```

#### Invoking Chat Models

```python
from langchain.schema import HumanMessage, SystemMessage

# Simple invoke
response = llm.invoke("Tell me a joke")

# With messages
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is the capital of France?")
]
response = llm.invoke(messages)

# Streaming
for chunk in llm.stream("Count to 5"):
    print(chunk.content, end="", flush=True)

# Batch processing
responses = llm.batch([
    "What is 2+2?",
    "What is the capital of Spain?"
])

# Async
import asyncio
response = await llm.ainvoke("Hello")
```

### 2. Prompts

#### Prompt Templates

```python
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.prompts import FewShotPromptTemplate

# Simple template
template = PromptTemplate(
    input_variables=["product"],
    template="What is a good name for a company that makes {product}?"
)

# Chat template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("human", "{text}")
])

# Few-shot template
examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
]

example_template = PromptTemplate(
    input_variables=["input", "output"],
    template="Input: {input}\nOutput: {output}"
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_template,
    prefix="Give the antonym of every input",
    suffix="Input: {adjective}\nOutput:",
    input_variables=["adjective"]
)
```

#### Messages Placeholder

```python
from langchain.prompts import MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])
```

### 3. Tools

#### Defining Tools

```python
from langchain.tools import tool, StructuredTool
from langchain.pydantic_v1 import BaseModel, Field

# Decorator approach
@tool
def search(query: str) -> str:
    """Search for information on the web."""
    return f"Results for: {query}"

# With schema
class SearchInput(BaseModel):
    query: str = Field(description="The search query")
    num_results: int = Field(default=5, description="Number of results")

@tool(args_schema=SearchInput)
def advanced_search(query: str, num_results: int = 5) -> str:
    """Perform an advanced search."""
    return f"Top {num_results} results for: {query}"

# StructuredTool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

multiply_tool = StructuredTool.from_function(
    func=multiply,
    name="Multiply",
    description="Multiply two integers together"
)
```

#### Built-in Tools

```python
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# Search
search = DuckDuckGoSearchRun()

# Wikipedia
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

# Python REPL
from langchain_experimental.tools import PythonREPLTool
python_repl = PythonREPLTool()
```

### 4. Memory

#### Conversation Buffer Memory

```python
from langchain.memory import ConversationBufferMemory
from langchain.memory import ConversationBufferWindowMemory
from langchain.memory import ConversationSummaryMemory

# Full conversation history
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# Keep only last K messages
window_memory = ConversationBufferWindowMemory(
    k=5,
    memory_key="chat_history",
    return_messages=True
)

# Summarize conversation
summary_memory = ConversationSummaryMemory(
    llm=llm,
    memory_key="chat_history"
)
```

#### Using Memory

```python
# Add to memory
memory.save_context(
    {"input": "Hi, I'm Alex"},
    {"output": "Hello Alex! How can I help you today?"}
)

# Load memory
memory_variables = memory.load_memory_variables({})
# Returns: {'chat_history': [...]}

# Clear memory
memory.clear()
```

### 5. Chains

#### LCEL (LangChain Expression Language)

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Simple chain
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"product": "socks"})

# Chain with multiple steps
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Parallel execution
from langchain_core.runnables import RunnableParallel

chain = RunnableParallel(
    joke=joke_chain,
    poem=poem_chain
)

# Conditional routing
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: x["topic"] == "math", math_chain),
    (lambda x: x["topic"] == "history", history_chain),
    default_chain
)
```

#### Legacy Chains

```python
from langchain.chains import LLMChain, SequentialChain
from langchain.chains import SimpleSequentialChain

# LLM Chain
chain = LLMChain(llm=llm, prompt=prompt)
result = chain.run(product="socks")

# Sequential Chain
chain1 = LLMChain(llm=llm, prompt=prompt1, output_key="company_name")
chain2 = LLMChain(llm=llm, prompt=prompt2, output_key="catchphrase")

overall_chain = SequentialChain(
    chains=[chain1, chain2],
    input_variables=["product"],
    output_variables=["company_name", "catchphrase"]
)
```

### 6. Retrievers & Vector Stores

#### Vector Stores

```python
from langchain_community.vectorstores import Chroma, FAISS
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Create from documents
from langchain.schema import Document

docs = [
    Document(page_content="Cats are great pets", metadata={"source": "pets.txt"}),
    Document(page_content="Dogs are loyal companions", metadata={"source": "pets.txt"})
]

# Chroma
vectorstore = Chroma.from_documents(docs, embeddings)

# FAISS
vectorstore = FAISS.from_documents(docs, embeddings)

# Add documents
vectorstore.add_documents([Document(page_content="Birds can fly")])

# Similarity search
results = vectorstore.similarity_search("pets", k=2)

# Similarity search with score
results = vectorstore.similarity_search_with_score("pets", k=2)

# Max marginal relevance
results = vectorstore.max_marginal_relevance_search("pets", k=2)
```

#### Retrievers

```python
# As retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# MMR retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 10}
)

# With score threshold
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.8, "k": 3}
)

# Use in chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

### 7. Document Loaders

```python
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, CSVLoader, UnstructuredHTMLLoader
)

# Text file
loader = TextLoader("file.txt")
docs = loader.load()

# PDF
loader = PyPDFLoader("document.pdf")
pages = loader.load_and_split()

# CSV
loader = CSVLoader("data.csv")
docs = loader.load()

# Directory
from langchain_community.document_loaders import DirectoryLoader
loader = DirectoryLoader("./documents", glob="**/*.txt")
docs = loader.load()
```

### 8. Text Splitters

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter
)

# Recursive (recommended)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

texts = splitter.split_text(long_text)
docs = splitter.split_documents(documents)

# Token-based
splitter = TokenTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)
```

### 9. Output Parsers

```python
from langchain.output_parsers import (
    StructuredOutputParser,
    PydanticOutputParser,
    CommaSeparatedListOutputParser
)
from langchain.pydantic_v1 import BaseModel, Field

# Comma separated list
parser = CommaSeparatedListOutputParser()
# Returns: ["item1", "item2", "item3"]

# Structured output
response_schemas = [
    ResponseSchema(name="answer", description="answer to the question"),
    ResponseSchema(name="source", description="source used to answer")
]
parser = StructuredOutputParser.from_response_schemas(response_schemas)

# Pydantic parser
class Person(BaseModel):
    name: str = Field(description="person's name")
    age: int = Field(description="person's age")

parser = PydanticOutputParser(pydantic_object=Person)

# Use in chain
chain = prompt | llm | parser
```

### 10. Callbacks

```python
from langchain.callbacks import StdOutCallbackHandler
from langchain.callbacks.base import BaseCallbackHandler

# Built-in callback
handler = StdOutCallbackHandler()

# Custom callback
class MyCallbackHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"LLM started with prompts: {prompts}")
    
    def on_llm_end(self, response, **kwargs):
        print(f"LLM ended with response: {response}")
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"Tool {serialized['name']} started with input: {input_str}")

# Use callback
llm.invoke("Hello", callbacks=[MyCallbackHandler()])
```

-----

## LangGraph Components

### 1. Core Concepts

LangGraph builds agents as **state machines** with:

- **Nodes**: Functions that process state
- **Edges**: Connections between nodes
- **State**: Typed dictionary passed through the graph
- **Conditional Edges**: Dynamic routing based on state

### 2. StateGraph Basics

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

# Define state
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next: str

# Create graph
workflow = StateGraph(AgentState)

# Add nodes
def call_model(state):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

workflow.add_node("agent", call_model)
workflow.add_node("action", tool_executor)

# Add edges
workflow.add_edge("agent", "action")
workflow.add_edge("action", END)

# Set entry point
workflow.set_entry_point("agent")

# Compile
app = workflow.compile()

# Run
result = app.invoke({"messages": [HumanMessage(content="Hello")]})
```

### 3. Conditional Edges

```python
def should_continue(state):
    messages = state["messages"]
    last_message = messages[-1]
    
    # If no tool calls, end
    if not last_message.tool_calls:
        return "end"
    return "continue"

# Add conditional edge
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "action",
        "end": END
    }
)
```

### 4. Checkpointing & Persistence

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Add memory
memory = SqliteSaver.from_conn_string(":memory:")

# Compile with checkpointer
app = workflow.compile(checkpointer=memory)

# Use with thread
config = {"configurable": {"thread_id": "1"}}
result = app.invoke(input_data, config)

# Continue conversation
result = app.invoke(more_input, config)
```

### 5. Human-in-the-Loop

```python
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END

def human_approval(state):
    # This will pause and wait for approval
    pass

workflow.add_node("human", human_approval)

# Compile with interrupt
app = workflow.compile(
    checkpointer=SqliteSaver.from_conn_string(":memory:"),
    interrupt_before=["human"]
)

# Run until interrupt
result = app.invoke(input_data, config)

# Get state
state = app.get_state(config)

# Resume after approval
app.update_state(config, {"approved": True})
result = app.invoke(None, config)
```

### 6. Tool Node

```python
from langgraph.prebuilt import ToolNode, tools_condition

# Create tool node
tools = [search_tool, calculator_tool]
tool_node = ToolNode(tools)

# Add to graph
workflow.add_node("tools", tool_node)

# Use built-in condition
workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        "end": END
    }
)
```

### 7. Subgraphs

```python
# Create subgraph
sub_workflow = StateGraph(SubState)
sub_workflow.add_node("sub_agent", sub_agent_func)
sub_workflow.set_entry_point("sub_agent")
sub_graph = sub_workflow.compile()

# Use in main graph
workflow.add_node("subgraph", sub_graph)
```

### 8. Streaming

```python
# Stream events
for event in app.stream(input_data, config):
    print(event)

# Stream with mode
for event in app.stream(input_data, config, stream_mode="values"):
    print(event)

# Async streaming
async for event in app.astream(input_data, config):
    print(event)
```

-----

## Method Reference Tables

### LangChain Core Methods

|Component      |Method                                   |Description           |Returns       |
|---------------|-----------------------------------------|----------------------|--------------|
|**Runnable**   |`.invoke(input)`                         |Synchronous execution |Output        |
|               |`.ainvoke(input)`                        |Async execution       |Output        |
|               |`.batch(inputs)`                         |Batch execution       |List[Output]  |
|               |`.stream(input)`                         |Streaming execution   |Iterator      |
|               |`.astream(input)`                        |Async streaming       |AsyncIterator |
|**LLM**        |`.invoke(messages)`                      |Get response          |BaseMessage   |
|               |`.predict(text)`                         |Simple text completion|str           |
|               |`.bind()`                                |Bind arguments        |Runnable      |
|**Memory**     |`.save_context(input, output)`           |Store conversation    |None          |
|               |`.load_memory_variables()`               |Retrieve history      |Dict          |
|               |`.clear()`                               |Clear history         |None          |
|**VectorStore**|`.similarity_search(query, k)`           |Find similar docs     |List[Document]|
|               |`.similarity_search_with_score(query, k)`|Search with scores    |List[Tuple]   |
|               |`.add_documents(docs)`                   |Add documents         |List[str]     |
|               |`.as_retriever()`                        |Convert to retriever  |Retriever     |
|**Retriever**  |`.get_relevant_documents(query)`         |Retrieve docs         |List[Document]|
|               |`.invoke(query)`                         |Same as above         |List[Document]|
|**Tool**       |`.run(input)`                            |Execute tool          |str           |
|               |`.invoke(input)`                         |Execute tool          |str           |

### LangGraph Methods

|Component        |Method                                              |Description            |Returns      |
|-----------------|----------------------------------------------------|-----------------------|-------------|
|**StateGraph**   |`.add_node(name, func)`                             |Add node to graph      |None         |
|                 |`.add_edge(start, end)`                             |Add direct edge        |None         |
|                 |`.add_conditional_edges(source, condition, mapping)`|Add conditional routing|None         |
|                 |`.set_entry_point(name)`                            |Set starting node      |None         |
|                 |`.set_finish_point(name)`                           |Set ending node        |None         |
|                 |`.compile(checkpointer)`                            |Build executable graph |CompiledGraph|
|**CompiledGraph**|`.invoke(input, config)`                            |Execute graph          |Output       |
|                 |`.ainvoke(input, config)`                           |Async execute          |Output       |
|                 |`.stream(input, config)`                            |Stream execution       |Iterator     |
|                 |`.get_state(config)`                                |Get current state      |StateSnapshot|
|                 |`.update_state(config, values)`                     |Update state           |None         |
|                 |`.get_graph()`                                      |Get graph structure    |Graph        |

### Agent Methods

|Component        |Method                                                               |Description           |Returns    |
|-----------------|---------------------------------------------------------------------|----------------------|-----------|
|**AgentExecutor**|`.invoke(input)`                                                     |Run agent             |Dict       |
|                 |`.stream(input)`                                                     |Stream agent execution|Iterator   |
|                 |`.batch(inputs)`                                                     |Run multiple inputs   |List[Dict] |
|**Agent**        |`.plan(intermediate_steps, **kwargs)`                                |Determine next action |AgentAction|
|                 |`.return_stopped_response(early_stopping_method, intermediate_steps)`|Handle stopping       |AgentFinish|

-----

## Agent Patterns

### 1. ReAct Agent (Reasoning + Acting)

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate

react_prompt = PromptTemplate.from_template("""
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Question: {input}
Thought: {agent_scratchpad}
""")

agent = create_react_agent(llm, tools, react_prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)
```

### 2. OpenAI Functions Agent

```python
from langchain.agents import create_openai_functions_agent

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_functions_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
```

### 3. Structured Chat Agent

```python
from langchain.agents import create_structured_chat_agent

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Respond to the human as helpfully and accurately as possible. You have access to the following tools:
    
    {tools}
    
    Use a json blob to specify a tool by providing an action key (tool name) and an action_input key (tool input).
    """),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_structured_chat_agent(llm, tools, prompt)
```

### 4. Plan-and-Execute Agent

```python
from langchain.chains import LLMChain
from langchain_experimental.plan_and_execute import PlanAndExecute, load_agent_executor, load_chat_planner

planner = load_chat_planner(llm)
executor = load_agent_executor(llm, tools, verbose=True)

agent = PlanAndExecute(
    planner=planner,
    executor=executor,
    verbose=True
)

result = agent.run("What is the population of the capital of France?")
```

### 5. Multi-Agent with LangGraph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
import operator

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str

def researcher(state):
    # Research agent
    messages = state["messages"]
    result = research_chain.invoke({"messages": messages})
    return {"messages": [result]}

def writer(state):
    # Writing agent
    messages = state["messages"]
    result = writing_chain.invoke({"messages": messages})
    return {"messages": [result]}

def supervisor(state):
    # Supervisor decides next agent
    messages = state["messages"]
    decision = supervisor_chain.invoke({"messages": messages})
    return {"next": decision}

workflow = StateGraph(AgentState)
workflow.add_node("researcher", researcher)
workflow.add_node("writer", writer)
workflow.add_node("supervisor", supervisor)

workflow.add_conditional_edges(
    "supervisor",
    lambda x: x["next"],
    {
        "researcher": "researcher",
        "writer": "writer",
        "FINISH": END
    }
)

workflow.add_edge("researcher", "supervisor")
workflow.add_edge("writer", "supervisor")
workflow.set_entry_point("supervisor")

app = workflow.compile()
```

### 6. RAG Agent

```python
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Create retriever
retriever = vectorstore.as_retriever()

# System prompt
system_prompt = """
You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, say that you don't know.

{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Create chain
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Use
result = rag_chain.invoke({"input": "What is LangChain?"})
```

-----

## Advanced Techniques

### 1. Custom Tool with Error Handling

```python
from langchain.tools import tool
from typing import Optional

@tool
def safe_calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Returns result or error message.
    """
    try:
        # Restrict to safe operations
        allowed = {
            'abs': abs, 'round': round, 'min': min, 'max': max,
            'sum': sum, 'pow': pow
        }
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"
```

### 2. Async Agent Execution

```python
import asyncio

async def run_agents_parallel(queries):
    tasks = [agent_executor.ainvoke({"input": q}) for q in queries]
    results = await asyncio.gather(*tasks)
    return results

# Usage
queries = ["What is 2+2?", "What is the capital of France?"]
results = asyncio.run(run_agents_parallel(queries))
```

### 3. Dynamic Tool Selection

```python
from langchain.agents import AgentExecutor

def get_tools_for_task(task_type: str):
    if task_type == "research":
        return [search_tool, wikipedia_tool]
    elif task_type == "calculation":
        return [calculator_tool, python_repl]
    else:
        return [search_tool]

def create_dynamic_agent(task_type: str):
    tools = get_tools_for_task(task_type)
    agent = create_openai_functions_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools)
```

### 4. Tool with Dependencies

```python
class SearchAndSummarize:
    def __init__(self, search_tool, summarizer_llm):
        self.search = search_tool
        self.llm = summarizer_llm
    
    @tool
    def search_and_summarize(self, query: str) -> str:
        """Search for information and provide a summary."""
        # Search
        results = self.search.run(query)
        
        # Summarize
        summary_prompt = f"Summarize the following:\n{results}"
        summary = self.llm.invoke(summary_prompt)
        
        return summary.content
```

### 5. Caching for Performance

```python
from langchain.cache import InMemoryCache, SQLiteCache
from langchain.globals import set_llm_cache

# In-memory cache
set_llm_cache(InMemoryCache())

# SQLite cache
set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# Now LLM calls are cached
response1 = llm.invoke("What is 2+2?")  # Makes API call
response2 = llm.invoke("What is 2+2?")  # Uses cache
```

### 6. Rate Limiting

```python
from langchain.llms.base import BaseLLM
import time

class RateLimitedLLM:
    def __init__(self, llm, calls_per_minute=10):
        self.llm = llm
        self.calls_per_minute = calls_per_minute
        self.last_call = 0
    
    def invoke(self, *args, **kwargs):
        # Ensure minimum time between calls
        elapsed = time.time() - self.last_call
        wait_time = 60.0 / self.calls_per_minute - elapsed
        
        if wait_time > 0:
            time.sleep(wait_time)
        
        self.last_call = time.time()
        return self.llm.invoke(*args, **kwargs)
```

### 7. Fallback Chain

```python
from langchain_core.runnables import RunnableWithFallbacks

primary_llm = ChatOpenAI(model="gpt-4")
fallback_llm = ChatOpenAI(model="gpt-3.5-turbo")

llm_with_fallback = primary_llm.with_fallbacks([fallback_llm])

# If gpt-4 fails, automatically tries gpt-3.5-turbo
response = llm_with_fallback.invoke("Hello")
```

### 8. Custom State Reducer

```python
from typing import Annotated
import operator

def custom_reducer(existing, new):
    """Custom logic for combining state updates."""
    if isinstance(existing, list) and isinstance(new, list):
        # Deduplicate while preserving order
        combined = existing + new
        seen = set()
        result = []
        for item in combined:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result
    return new

class CustomState(TypedDict):
    items: Annotated[list, custom_reducer]
```

### 9. Timeout Handling

```python
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

llm = ChatOpenAI(
    model="gpt-4",
    timeout=30,  # 30 second timeout
    max_retries=3,
    request_timeout=30
)

# With error handling
try:
    result = llm.invoke("Complex question...")
except Exception as e:
    print(f"Request failed: {e}")
    # Fallback logic
```

### 10. Prompt Optimization

```python
from langchain.prompts import FewShotPromptTemplate, PromptTemplate

# Dynamic example selection based on input
from langchain.prompts.example_selector import SemanticSimilarityExampleSelector

examples = [
    {"input": "2+2", "output": "4"},
    {"input": "What is 5*3?", "output": "15"},
]

example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    Chroma,
    k=2
)

prompt = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_template,
    prefix="Solve the math problem:",
    suffix="Input: {input}\nOutput:",
    input_variables=["input"]
)
```

-----

## Code Examples

### Example 1: Research Assistant with Memory

```python
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import tool
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain_community.tools import DuckDuckGoSearchRun

# Tools
search = DuckDuckGoSearchRun()

@tool
def take_notes(note: str) -> str:
    """Save important information for later."""
    with open("notes.txt", "a") as f:
        f.write(f"{note}\n")
    return "Note saved successfully"

tools = [search, take_notes]

# LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a research assistant. Help the user find information 
    and take notes on important findings."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# Agent
agent = create_openai_functions_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True
)

# Use
result = agent_executor.invoke({
    "input": "Research the latest developments in quantum computing and save the key points"
})
```

### Example 2: Code Generation Agent

```python
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
import subprocess

@tool
def execute_python(code: str) -> str:
    """Execute Python code and return the output."""
    try:
        result = subprocess.run(
            ["python", "-c", code],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.stdout if result.returncode == 0 else result.stderr
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def save_code(filename: str, code: str) -> str:
    """Save code to a file."""
    try:
        with open(filename, "w") as f:
            f.write(code)
        return f"Code saved to {filename}"
    except Exception as e:
        return f"Error: {str(e)}"

llm = ChatOpenAI(model="gpt-4", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a Python coding assistant. You can write, test, 
    and save Python code. Always test code before saving it."""),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_functions_agent(llm, [execute_python, save_code], prompt)
agent_executor = AgentExecutor(agent=agent, tools=[execute_python, save_code])

# Use
result = agent_executor.invoke({
    "input": "Write a function to calculate fibonacci numbers, test it with n=10, and save it"
})
```

### Example 3: Multi-Step RAG with LangGraph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

class RAGState(TypedDict):
    question: str
    documents: List[Document]
    answer: str
    needs_more_context: bool

# Create vector store
vectorstore = Chroma.from_documents(
    documents,
    OpenAIEmbeddings()
)

llm = ChatOpenAI(model="gpt-4")

def retrieve(state):
    """Retrieve relevant documents."""
    question = state["question"]
    docs = vectorstore.similarity_search(question, k=3)
    return {"documents": docs}

def grade_documents(state):
    """Determine if documents are relevant."""
    question = state["question"]
    docs = state["documents"]
    
    prompt = f"Are these documents relevant to: {question}?\nDocuments: {docs}"
    result = llm.invoke(prompt)
    
    return {"needs_more_context": "not relevant" in result.content.lower()}

def generate(state):
    """Generate answer from documents."""
    question = state["question"]
    docs = state["documents"]
    
    context = "\n".join([d.page_content for d in docs])
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    
    answer = llm.invoke(prompt)
    return {"answer": answer.content}

def web_search(state):
    """Fallback to web search if documents not relevant."""
    from langchain_community.tools import DuckDuckGoSearchRun
    
    search = DuckDuckGoSearchRun()
    result = search.run(state["question"])
    
    return {"documents": [Document(page_content=result)]}

# Build graph
workflow = StateGraph(RAGState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("web_search", web_search)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade")

workflow.add_conditional_edges(
    "grade",
    lambda x: "search" if x["needs_more_context"] else "generate",
    {
        "search": "web_search",
        "generate": "generate"
    }
)

workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

# Use
result = app.invoke({"question": "What is LangGraph?"})
print(result["answer"])
```

### Example 4: Self-Correcting Agent

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict
from langchain_openai import ChatOpenAI

class CorrectionState(TypedDict):
    task: str
    solution: str
    feedback: str
    iterations: int

llm = ChatOpenAI(model="gpt-4", temperature=0.7)

def generate_solution(state):
    """Generate initial solution."""
    task = state["task"]
    prompt = f"Solve this task: {task}"
    solution = llm.invoke(prompt)
    return {"solution": solution.content, "iterations": 1}

def verify_solution(state):
    """Check if solution is correct."""
    task = state["task"]
    solution = state["solution"]
    
    prompt = f"""
    Task: {task}
    Solution: {solution}
    
    Is this solution correct? If not, provide specific feedback.
    Answer with 'CORRECT' or provide feedback.
    """
    
    result = llm.invoke(prompt)
    return {"feedback": result.content}

def improve_solution(state):
    """Improve solution based on feedback."""
    task = state["task"]
    solution = state["solution"]
    feedback = state["feedback"]
    
    prompt = f"""
    Original task: {task}
    Previous solution: {solution}
    Feedback: {feedback}
    
    Provide an improved solution addressing the feedback.
    """
    
    improved = llm.invoke(prompt)
    return {
        "solution": improved.content,
        "iterations": state["iterations"] + 1
    }

workflow = StateGraph(CorrectionState)

workflow.add_node("generate", generate_solution)
workflow.add_node("verify", verify_solution)
workflow.add_node("improve", improve_solution)

workflow.set_entry_point("generate")
workflow.add_edge("generate", "verify")

def should_continue(state):
    if "CORRECT" in state["feedback"] or state["iterations"] >= 3:
        return "end"
    return "improve"

workflow.add_conditional_edges(
    "verify",
    should_continue,
    {
        "improve": "improve",
        "end": END
    }
)

workflow.add_edge("improve", "verify")

app = workflow.compile()

# Use
result = app.invoke({
    "task": "Write a Python function to reverse a string"
})
print(f"Final solution:\n{result['solution']}")
```

### Example 5: Parallel Processing Agent

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-4")

# Define multiple analysis chains
sentiment_prompt = ChatPromptTemplate.from_template(
    "Analyze the sentiment of this text: {text}"
)
summary_prompt = ChatPromptTemplate.from_template(
    "Summarize this text: {text}"
)
keywords_prompt = ChatPromptTemplate.from_template(
    "Extract keywords from this text: {text}"
)

# Create parallel chain
analysis_chain = RunnableParallel(
    sentiment=sentiment_prompt | llm,
    summary=summary_prompt | llm,
    keywords=keywords_prompt | llm,
    original=RunnablePassthrough()
)

# Use
text = "LangChain is an amazing framework for building LLM applications."
result = analysis_chain.invoke({"text": text})

print("Sentiment:", result["sentiment"].content)
print("Summary:", result["summary"].content)
print("Keywords:", result["keywords"].content)
```

### Example 6: Agent with Tool Retry Logic

```python
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_openai_functions_agent
import time

@tool
def unreliable_api(query: str) -> str:
    """Call an API that sometimes fails."""
    import random
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Simulate API call
            if random.random() < 0.3:  # 30% failure rate
                raise Exception("API timeout")
            
            return f"API result for: {query}"
            
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                time.sleep(wait_time)
                continue
            else:
                return f"Failed after {max_retries} attempts: {str(e)}"

# Create agent with this tool
agent = create_openai_functions_agent(llm, [unreliable_api], prompt)
agent_executor = AgentExecutor(agent=agent, tools=[unreliable_api])
```

### Example 7: Conversational RAG with History

```python
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma

llm = ChatOpenAI(model="gpt-4")
retriever = vectorstore.as_retriever()

# Contextualize question
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", """Given a chat history and the latest user question 
    which might reference context in the chat history, formulate a standalone 
    question which can be understood without the chat history."""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_prompt
)

# Answer question
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant for question-answering tasks. 
    Use the following pieces of retrieved context to answer the question.
    
    {context}"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

rag_chain = create_retrieval_chain(
    history_aware_retriever,
    question_answer_chain
)

# Use with history
chat_history = []

result1 = rag_chain.invoke({
    "input": "What is LangChain?",
    "chat_history": chat_history
})

chat_history.extend([
    HumanMessage(content="What is LangChain?"),
    AIMessage(content=result1["answer"])
])

result2 = rag_chain.invoke({
    "input": "What are its main features?",  # References previous question
    "chat_history": chat_history
})
```

-----

## Best Practices

### 1. Error Handling

```python
from langchain.agents import AgentExecutor

# Enable error handling
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    max_iterations=5,  # Prevent infinite loops
    early_stopping_method="generate"  # or "force"
)

# Custom error handler
def custom_error_handler(error):
    if "timeout" in str(error).lower():
        return "The operation timed out. Please try again."
    return f"An error occurred: {error}"

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=custom_error_handler
)
```

### 2. Logging and Debugging

```python
from langchain.globals import set_debug, set_verbose

# Enable debug mode
set_debug(True)
set_verbose(True)

# LangSmith tracing
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-api-key"
os.environ["LANGCHAIN_PROJECT"] = "your-project-name"
```

### 3. Prompt Engineering

```python
# Use clear, specific prompts
system_prompt = """
You are a helpful assistant. Follow these rules:
1. Always cite your sources
2. If unsure, say so
3. Keep answers concise
4. Use bullet points for lists
"""

# Include examples
few_shot_prompt = """
Example 1:
Input: What is 2+2?
Output: 2+2 equals 4.

Example 2:
Input: What is the capital of France?
Output: The capital of France is Paris.

Now answer this:
Input: {question}
Output:
"""

# Use role prompting
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}"),
    ("user", "{question}")
])
```

### 4. Tool Design

```python
# Good tool design
@tool
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web for information.
    
    Args:
        query: The search query (required)
        max_results: Maximum number of results to return (default: 5)
    
    Returns:
        A summary of search results
    """
    # Implementation
    pass

# Bad tool design - unclear, no validation
@tool
def search(q: str) -> str:
    """Search."""  # Vague description
    return some_search(q)  # No error handling
```

### 5. State Management

```python
# Use typed dictionaries for clarity
from typing import TypedDict, List, Optional

class AgentState(TypedDict, total=False):
    messages: List[BaseMessage]  # Required
    current_step: int  # Required
    context: Optional[str]  # Optional
    metadata: dict  # Optional

# Initialize with defaults
initial_state: AgentState = {
    "messages": [],
    "current_step": 0,
    "context": None,
    "metadata": {}
}
```

### 6. Resource Management

```python
# Use context managers
from contextlib import contextmanager

@contextmanager
def agent_session(agent_executor):
    """Manage agent lifecycle."""
    try:
        yield agent_executor
    finally:
        # Cleanup
        if hasattr(agent_executor, 'memory'):
            agent_executor.memory.clear()

# Usage
with agent_session(agent_executor) as agent:
    result = agent.invoke({"input": "Hello"})
```

### 7. Performance Optimization

```python
# Batch processing
queries = ["Question 1", "Question 2", "Question 3"]
results = agent_executor.batch([{"input": q} for q in queries])

# Parallel execution
import asyncio

async def process_parallel(queries):
    tasks = [agent_executor.ainvoke({"input": q}) for q in queries]
    return await asyncio.gather(*tasks)

# Use streaming for long responses
for chunk in agent_executor.stream({"input": "Long question..."}):
    print(chunk, end="", flush=True)
```

### 8. Testing

```python
import pytest
from unittest.mock import Mock

def test_agent_with_mock_llm():
    # Mock LLM
    mock_llm = Mock()
    mock_llm.invoke.return_value = "Mocked response"
    
    # Create agent with mock
    agent = create_openai_functions_agent(mock_llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools)
    
    # Test
    result = agent_executor.invoke({"input": "test"})
    assert mock_llm.invoke.called
```

### 9. Security

```python
# Sanitize inputs
def sanitize_input(user_input: str) -> str:
    # Remove potentially harmful content
    sanitized = user_input.replace("<script>", "")
    sanitized = sanitized.replace("'; DROP TABLE", "")
    return sanitized

# Limit tool capabilities
@tool
def safe_file_reader(filename: str) -> str:
    """Read a file safely."""
    # Whitelist allowed paths
    allowed_paths = ["/data/docs/"]
    
    if not any(filename.startswith(path) for path in allowed_paths):
        return "Error: Access denied"
    
    try:
        with open(filename, 'r') as f:
            return f.read()
    except Exception as e:
        return f"Error: {str(e)}"
```

### 10. Cost Management

```python
from langchain.callbacks import get_openai_callback

# Track costs
with get_openai_callback() as cb:
    result = agent_executor.invoke({"input": "Hello"})
    print(f"Total Tokens: {cb.total_tokens}")
    print(f"Prompt Tokens: {cb.prompt_tokens}")
    print(f"Completion Tokens: {cb.completion_tokens}")
    print(f"Total Cost (USD): ${cb.total_cost}")

# Use cheaper models when possible
cheap_llm = ChatOpenAI(model="gpt-3.5-turbo")
expensive_llm = ChatOpenAI(model="gpt-4")

def get_llm_for_task(task_complexity: str):
    if task_complexity == "simple":
        return cheap_llm
    return expensive_llm
```

-----

## Troubleshooting

### Common Issues and Solutions

#### Issue 1: Agent Not Using Tools

**Problem:** Agent responds without calling tools

**Solution:**

```python
# Ensure tools are properly formatted
from langchain.agents import Tool

tools = [
    Tool(
        name="Search",
        func=search_func,
        description="Useful for searching the web. Input should be a search query."
    )
]

# Use more explicit prompting
prompt = ChatPromptTemplate.from_messages([
    ("system", """You MUST use the available tools to answer questions. 
    Do not rely on your own knowledge. Always use tools first."""),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])
```

#### Issue 2: Parsing Errors

**Problem:** “Could not parse LLM output”

**Solution:**

```python
# Enable error handling
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    verbose=True
)

# Or provide custom handler
def handle_parsing_error(error):
    return "I encountered an error. Let me try again."

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=handle_parsing_error
)
```

#### Issue 3: Memory Not Persisting

**Problem:** Agent doesn’t remember conversation

**Solution:**

```python
# Ensure memory is properly configured
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="output"  # Important for agent executor
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory
)

# For LangGraph, use checkpointer
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver.from_conn_string(":memory:")
app = workflow.compile(checkpointer=checkpointer)

# Always use same thread_id for conversation
config = {"configurable": {"thread_id": "conversation-1"}}
```

#### Issue 4: Token Limit Exceeded

**Problem:** “This model’s maximum context length is…”

**Solution:**

```python
# Truncate conversation history
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(
    k=5,  # Keep only last 5 exchanges
    memory_key="chat_history",
    return_messages=True
)

# Or use summary memory
from langchain.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(
    llm=llm,
    memory_key="chat_history"
)

# Truncate documents
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
```

#### Issue 5: Slow Performance

**Problem:** Agent takes too long to respond

**Solution:**

```python
# Use faster model
llm = ChatOpenAI(model="gpt-3.5-turbo")

# Limit iterations
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=3
)

# Use caching
from langchain.cache import SQLiteCache
from langchain.globals import set_llm_cache

set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# Parallel tool execution (if independent)
from langchain_core.runnables import RunnableParallel

parallel_tools = RunnableParallel(
    search=search_tool,
    calculator=calculator_tool
)
```

#### Issue 6: Tool Errors Not Handled

**Problem:** Tool failure crashes agent

**Solution:**

```python
@tool
def safe_tool(input: str) -> str:
    """Tool with error handling."""
    try:
        result = potentially_failing_operation(input)
        return f"Success: {result}"
    except Exception as e:
        return f"Tool failed with error: {str(e)}. Please try a different approach."

# Or at agent level
from langchain.agents import AgentExecutor

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    max_iterations=5,
    return_intermediate_steps=True  # Debug tool calls
)
```

#### Issue 7: Inconsistent Output Format

**Problem:** Agent output format varies

**Solution:**

```python
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class AgentOutput(BaseModel):
    answer: str = Field(description="The answer to the question")
    sources: list[str] = Field(description="Sources used")
    confidence: float = Field(description="Confidence score 0-1")

parser = PydanticOutputParser(pydantic_object=AgentOutput)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You must respond in this exact format:\n{format_instructions}"),
    ("user", "{input}")
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
```

### Debug Checklist

- [ ] Enable verbose mode: `verbose=True`
- [ ] Check tool descriptions are clear
- [ ] Verify API keys are set correctly
- [ ] Ensure memory is configured if needed
- [ ] Check token limits
- [ ] Verify tool output format matches expected input
- [ ] Test tools independently
- [ ] Enable LangSmith tracing
- [ ] Check for rate limiting
- [ ] Verify model name is correct

### Environment Variables

```bash
# OpenAI
export OPENAI_API_KEY="your-key"

# Anthropic
export ANTHROPIC_API_KEY="your-key"

# LangSmith (for debugging)
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY="your-langsmith-key"
export LANGCHAIN_PROJECT="your-project"

# Other common variables
export LANGCHAIN_VERBOSE=true
export LANGCHAIN_DEBUG=true
```

-----

## Quick Reference: Common Patterns

### Pattern 1: Simple Q&A Agent

```python
llm = ChatOpenAI()
agent = create_openai_functions_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)
result = executor.invoke({"input": question})
```

### Pattern 2: RAG Chain

```python
retriever = vectorstore.as_retriever()
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
```

### Pattern 3: Multi-Agent System

```python
workflow = StateGraph(AgentState)
workflow.add_node("agent1", agent1_func)
workflow.add_node("agent2", agent2_func)
workflow.add_conditional_edges("agent1", router, {"a": "agent2", "b": END})
app = workflow.compile()
```

### Pattern 4: Streaming Agent

```python
for chunk in agent_executor.stream({"input": question}):
    print(chunk, end="", flush=True)
```

### Pattern 5: Batch Processing

```python
results = agent_executor.batch([
    {"input": q1},
    {"input": q2}
])
```

-----

## Additional Resources

- **Official Docs:** https://python.langchain.com/docs/
- **LangGraph Docs:** https://langchain-ai.github.io/langgraph/
- **LangSmith:** https://smith.langchain.com/
- **GitHub:** https://github.com/langchain-ai/langchain
- **Discord:** https://discord.gg/langchain

-----

## Version History

- **0.3.x (Current):** Improved LCEL, better streaming, enhanced LangGraph
- **0.2.x:** LangGraph introduction, major refactor
- **0.1.x:** Initial release, basic agents and chains

-----

*This reference card covers LangChain and LangGraph as of February 2026. Always check the official documentation for the latest updates.*