import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage, AIMessage
import uuid

# **************************************** utility functions *************************

def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    # generate a new thread_id and reset the message history for that new chat
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get('messages', [])


# **************************************** Session Setup ******************************
'''This section initializes Streamlit's session state — a dictionary that persists data across page reruns (when the script re-executes due to user interactions).'''

'''Checks if message_history key exists in session state
If not, creates it as an empty list
This list stores all messages in the current conversation (both user and assistant messages)
Started fresh each time a new chat is created
'''
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

'''Creates a unique ID for the current conversation thread
Generated once per session and persists across messages
Used to retrieve/save conversation state in the backend
'''
if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

'''Stores a list of all conversation thread IDs
Used to populate the sidebar's "My Conversations" section
Allows users to switch between previous conversations
'''
if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

'''Registers the current thread ID in the chat_threads list (if not already there)
Ensures the current conversation appears in the sidebar conversation history
'''
add_thread(st.session_state['thread_id'])


# **************************************** Sidebar UI *********************************

'''This section creates clickable conversation buttons in the sidebar and loads previous conversations when clicked.'''
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

'''st.session_state['chat_threads'] = list of all conversation IDs
[::-1] = reverses the list (shows most recent conversations first)
Iterates through each thread ID
'''
for thread_id in st.session_state['chat_threads'][::-1]:
    '''
    Create sidebar button for each conversation
    Creates a clickable button in the sidebar labeled with the thread ID (converted to string)
    When clicked, executes the code inside this block
    '''
    if st.sidebar.button(str(thread_id)):
        '''
        Sets the current thread to the clicked conversation
        Calls load_conversation() which queries the backend to retrieve all messages for that thread
        '''
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        '''
        Convert messages to display format
        Creates an empty list to store formatted messages
        Loops through each message from the backend
        Checks message type: HumanMessage = user, anything else = assistant
        Converts each message to a dictionary with role and content
        Builds a list of dictionaries that Streamlit can display
        '''
        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role='user'
            else:
                role='assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        
        '''you built temp_messages — a list of clean message dictionaries with {'role': 'user/assistant', 'content': '...'}
        This line stores that list into session state
        Later in the code, the chat display reads from st.session_state['message_history'] to show all messages
        we update the session_state beacuse we are refering to the messages of the thread_id we clicked and thode messages should get displayed on screen as we use st.session_state['message_history'] to display the messages history of current thread we have choosen'''
        st.session_state['message_history'] = temp_messages


# **************************************** Main UI ************************************

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

     # first add the message to message_history
    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    # yield only assistant tokens
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})