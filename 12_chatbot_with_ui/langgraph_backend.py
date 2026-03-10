from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model=ChatHuggingFace(llm=llm)

'''
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

We will understand each part step-by-step.

1. TypedDict

TypedDict comes from Python typing.

It lets us define a dictionary with fixed keys and types.

Example:

from typing import TypedDict

class Person(TypedDict):
    name: str
    age: int

Valid data:

person = {
    "name": "Sneha",
    "age": 22
}

So in your code:

class ChatState(TypedDict):

means:

The state of the graph will be a dictionary with specific fields.

2. messages
messages:

This is simply the key in the state dictionary.

Example state:

state = {
    "messages": [...]
}
3. list[BaseMessage]

BaseMessage comes from LangChain.

It represents chat messages.

Examples of messages:

HumanMessage

AIMessage

SystemMessage

All of these inherit from BaseMessage.

Example:

[
  HumanMessage(content="Hello"),
  AIMessage(content="Hi! How can I help?")
]

So this part means:

messages: list[BaseMessage]

👉 messages is a list of chat messages.

4. Annotated[...]

Annotated comes from Python typing.

Structure:

Annotated[type, metadata]

It allows attaching extra information to a type.

Example:

Annotated[int, "must be positive"]

Meaning:

This value is an int, with additional metadata.

5. add_messages

add_messages is a special function used by LangGraph.

It tells the graph how to update the messages list when new state is returned.

Without this, LangGraph would overwrite the list.

With add_messages, it appends new messages.

6. Why add_messages is needed

Imagine a conversation graph.

Initial state:

messages = [
    HumanMessage("Hello")
]

Now the LLM node returns:

{
 "messages": [AIMessage("Hi there!")]
}

Two possibilities:

Without add_messages

The state becomes:

[
 AIMessage("Hi there!")
]

Old messages are lost ❌

With add_messages

The state becomes:

[
 HumanMessage("Hello"),
 AIMessage("Hi there!")
]

Messages are added to history ✅

7. What the whole line means
messages: Annotated[list[BaseMessage], add_messages]

Full meaning:

messages is a list of chat messages, and whenever a node returns new messages, LangGraph should append them to the existing list instead of replacing it.
'''

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}

# Checkpointer
# to store the values of the state at each step of the graph execution. This allows us to retrieve and analyze the state history, which can be useful for debugging, auditing, or resuming execution from a specific point in the graph. In this example, we use an in-memory checkpointer for simplicity, but in a production environment, you might want to use a more robust solution like a database or file-based storage.
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# we will import chatbot in ui and incoke there
chatbot = graph.compile(checkpointer=checkpointer)

'''
Let’s break this down **step-by-step** so it becomes very clear what `messages` actually looks like and **what is being sent to the model**.

You are using **LangGraph** with **LangChain** message objects like `BaseMessage`.

---

# 1. What `messages` actually is

In your state:

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

This means:

```
messages = List of chat messages
```

Each element in the list is a **message object** like:

* `HumanMessage`
* `AIMessage`
* `SystemMessage`

All of them inherit from `BaseMessage`.

So internally it looks something like this:

```python
[
    HumanMessage(content="Hello"),
    AIMessage(content="Hi! How can I help you?"),
    HumanMessage(content="Explain LangGraph")
]
```

So **messages is just the conversation history**.

---

# 2. Example of what `messages` looks like

Imagine the user asks:

```
User: What is LangGraph?
```

Then the state might contain:

```python
messages = [
    HumanMessage(content="What is LangGraph?")
]
```

After the model responds:

```python
messages = [
    HumanMessage(content="What is LangGraph?"),
    AIMessage(content="LangGraph is a framework for building stateful AI workflows...")
]
```

So the list grows like a **chat history**.

---

# 3. What happens inside your node

Your node:

```python
def chat_node(state: ChatState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}
```

### Step 1

Get messages from state

```python
messages = state['messages']
```

Example:

```python
[
    HumanMessage("What is LangGraph?")
]
```

---

### Step 2

Send them to the model

```python
response = model.invoke(messages)
```

The model receives the **entire conversation**.

Equivalent to:

```
User: What is LangGraph?
```

Then the model generates:

```
LangGraph is a framework for building stateful AI workflows...
```

Which becomes:

```python
AIMessage(content="LangGraph is a framework for building stateful AI workflows...")
```

---

### Step 3

Return the response

```python
return {"messages": [response]}
```

Example returned:

```python
{
   "messages": [
        AIMessage(content="LangGraph is a framework for building stateful AI workflows...")
   ]
}
```

---

# 4. Why `[response]` is inside a list

Because of this:

```python
messages: Annotated[list[BaseMessage], add_messages]
```

The `add_messages` function **appends messages automatically**.

So LangGraph will do:

```
old_messages + new_messages
```

Example:

Old state:

```python
[
    HumanMessage("What is LangGraph?")
]
```

Node returns:

```python
{
  "messages": [AIMessage("LangGraph is ...")]
}
```

LangGraph merges them:

```python
[
    HumanMessage("What is LangGraph?"),
    AIMessage("LangGraph is ...")
]
```

So the **chat history is automatically updated**.

---

# 5. Full flow example

### User input

```python
input = {
    "messages": [
        HumanMessage("Explain LangGraph simply")
    ]
}
```

---

### Node receives

```python
state = {
    "messages": [
        HumanMessage("Explain LangGraph simply")
    ]
}
```

---

### Model receives

```python
model.invoke([
    HumanMessage("Explain LangGraph simply")
])
```

---

### Model output

```python
AIMessage("LangGraph helps you build AI workflows using nodes and edges.")
```

---

### Node returns

```python
{
  "messages": [
      AIMessage("LangGraph helps you build AI workflows using nodes and edges.")
  ]
}
```

---

### Final state

```python
[
    HumanMessage("Explain LangGraph simply"),
    AIMessage("LangGraph helps you build AI workflows using nodes and edges.")
]
```

---

# 6. How this helps in conversation

Next time user asks:

```
User: Give an example
```

State becomes:

```python
[
    HumanMessage("Explain LangGraph simply"),
    AIMessage("LangGraph helps you build AI workflows..."),
    HumanMessage("Give an example")
]
```

The model **sees the full conversation context**.

---

# 7. Simple real-life analogy

Think of `messages` like a **WhatsApp chat history**.

Example:

```
User: Hello
Bot: Hi!
User: What is LangGraph?
Bot: LangGraph is ...
```

When generating the next reply, the bot **reads the entire chat history**.

---

✅ **In short**

`messages` = conversation history

Example structure:

```python
[
    HumanMessage("Hello"),
    AIMessage("Hi!"),
    HumanMessage("Explain LangGraph")
]
```

And this **entire list is sent to the model**:

```python
response = model.invoke(messages)
```

---

If you want, I can also explain **what `Annotated[list[BaseMessage], add_messages]` actually does internally in LangGraph**, which is where most beginners get confused.

'''