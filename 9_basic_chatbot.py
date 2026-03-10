from langgraph.graph import StateGraph, START, END
from typing import List, TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEndpoint, ChatHuggingFace
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os
from langchain_core.messages import AIMessage

load_dotenv()

# creating hugging face model (using local pipeline)
'''
llm = HuggingFacePipeline.from_model_id(
    model_id="mistralai/Mistral-7B-Instruct-v0.3",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 100, "temperature": 0.5}
)
'''

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)


chat = ChatHuggingFace(llm=llm)

# Creating State
class ChatState(TypedDict):
    # SystemMessage, HumanMessage,AIMessage inherit from BaseMessage so the messages list can contain any of the three types of messages so we mentioned BaseMessage so that it hcan have any of the types
    # here add_messages is the inbuilt reducer function which adds the all updated values of a key into a list
    # we mainly use reducer function when we want to store multiple values for a key because multiple nodes try to update the same key
    messages: Annotated[List[BaseMessage], add_messages]


# creating chat node
def chat_node(state: ChatState):

    # take user query from state
    messages=state['messages']
    response=chat.invoke(messages)
    print("LLM Raw Response:", response.content)
    # store the response in state
    return {"messages": [response]}
# creating graph and adding nodes and edges
graph = StateGraph(ChatState)

graph.add_node('chat_node',chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot=graph.compile()
'''
this is actual structure to invoke a prompt to the chatbot but we use a while loop for continuos interaction
initial_state={
    'messages':[HumanMessage(content="What is the capital of France?")]
}

response=chatbot.invoke(initial_state)
print(response)
print(response['messages'][-1].content)  # Print the latest AI message content
'''

while True:
    user_input = input("User: ")

    print("User : ", user_input)
    if user_input.strip().lower() in ['exit', 'quit', 'bye']:
        print("Exiting chat...")
        break

    initial_state = {
        'messages': [HumanMessage(content=user_input)]
    }

    response = chatbot.invoke(initial_state)
    print("AI:", response['messages'][-1].content)  # Print the latest AI message content

