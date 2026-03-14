from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from huggingface_hub.errors import HfHubHTTPError
import sqlite3
import os

load_dotenv()

# some setups use HUGGINGFACE_API_KEY while others use HUGGINGFACEHUB_API_TOKEN
api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")
if not api_token:
    raise RuntimeError(
        "Hugging Face API token not found. Set HUGGINGFACEHUB_API_TOKEN or HUGGINGFACE_API_KEY."
    )

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",  # use v0.2 which is currently accessible
    task="text-generation",
    huggingfacehub_api_token=api_token,
    # omit provider so that the client picks `auto` (first available)
)

model = ChatHuggingFace(llm=llm)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}

'''
check_same_thread is a SQLite safety flag in Python’s sqlite3 module.

check_same_thread=True (default): the connection object can only be used in the thread that created it.
check_same_thread=False: allows that same connection to be used from other threads.
'''

# when we run the file for first time then a file called chatbot.db gets created in the file directory
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
# Sqlite Checkpointer
# checkpointer stores the state values in the database
checkpoint = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpoint)

'''
run the file and test whether the chatbot is working or not, you should see the response in the console and also the messages will be stored in the chatbot.db file in the messages table.
CONFIG={'configurable':{'thread_id':'thread-1'}}
response = chatbot.invoke(
        {"messages": [HumanMessage(content="My name is sneha")]},
        config=CONFIG,
)
print(response)

next again run the code by asking the question
response = chatbot.invoke(
        {"messages": [HumanMessage(content="what is my name")]},
        config=CONFIG,
)

if it responds by giving your name  then the data is getting stored

istead of SqliteSaver if we use InMemorySaver() we would not get the response
'''
'''
if you repeat the same above provess my replacing the thread_id
CONFIG={'configurable':{'thread_id':'thread-2'}}
response = chatbot.invoke(
        {"messages": [HumanMessage(content="My name is rahul")]},
        config=CONFIG,
)
print(response)

next again run the code by asking the question
response = chatbot.invoke(
        {"messages": [HumanMessage(content="what is my name")]},
        config=CONFIG,
)

then the model should give result as rahul not sneha because we have changed the thread_id and the data is stored based on the thread_id in the database, so when we change the thread_id it will not give us the previous data which is stored with the previous thread_id

as previous we saved data as my name is rahul under thread-2 and again we asked question what is my name with the same thread_id so it gave rahul if we use thread-1 while asking question what is my name then it would give sneha

thread-1 name-> sneha
thread-2 name-> rahul

asking question what is my name keep thread_id as thread-1 gives sneha
asking question what is my name keep thread_id as thread-2 gives rahul
'''


# checkpoint.list(None) returns an iterable of checkpoint tuples from the SQLite database.
# checkpoint.list(thread_id) filters the checkpoints to return only the checkpoints for that specific thread.
'''
for cp in checkpoint.list(None):
    # cp is a tuple were config is a filed and config is a dictionaty
    
    1. cp is tuple
    2. cp.config returns a dict as config is a dict 
    3. configurable is one of the key in the config dict
    4. cp.config["configurable] -> it return a dict which again has thread_id as key
    so to fetch a thread_id we should do cp.config['configurable']['thread_id']
    
    print(cp.config['configurable']['thread_id']) 

    o/p:
        thread-1
        thread-1
        thread-1
        thread-2
        thread-2
        thread-2............................

        we get duplicates as they may be many chekcpointers for same thread_id as every time we invoke the graph a new checkpoint is created and stored in the database with the same thread_id

'''

def retreivea_all_threads(): 
# to avoid duplicates
        all_threads=set()

        for cp in checkpoint.list(None):
                thread_id=cp.config['configurable']['thread_id']
                all_threads.add(thread_id)

        return list(all_threads)
