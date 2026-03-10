import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage
# st.session_state-> dict only erases the history if we manually refresh the page
CONFIG = {'configurable': {'thread_id': 'thread-1'}}
# we check if session has message_history
if 'message_history' not in st.session_state:
    st.session_state['message_history']=[]
# message_history=[]
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input=st.chat_input("Type here...") # if we dont use session every type we enter input thw hole code executes again and messages_history becomes empty so we use session to store the message history and it will not be lost when the code executes again

if user_input:
    st.session_state['message_history'].append({'role':'user','content':user_input})
    with st.chat_message('user'):
        st.text(user_input)

    # invoking the graph with initial state
    response = chatbot.invoke({'messages': [HumanMessage(content=user_input)]}, config=CONFIG)
    
    ai_message = response['messages'][-1].content
    st.session_state['message_history'].append({'role':'assistant','content':user_input})
    with st.chat_message('assistant'):
        print(ai_message)
        st.text(ai_message)
