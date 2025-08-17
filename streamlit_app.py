import streamlit as st
import os
import requests
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

st.set_page_config(page_title="LangChain Agent with Tools")
st.title("Ask the Agent: Get Information and Weather Updates")

# Load API keys from secrets.toml
GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
WEATHERSTACK_API_KEY = st.secrets["WEATHERSTACK_API_KEY"]

# Initialize the language model
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)

# Define the weather tool
@tool
def get_weather_data(city: str) -> str:
    """This function fetches the current weather data for a given city"""
    url = f'https://api.weatherstack.com/current?access_key={WEATHERSTACK_API_KEY}&query={city}'
    response = requests.get(url)
    return response.json()

# Initialize the search tool
search_tool = DuckDuckGoSearchRun()

# Pull the ReAct prompt
prompt = hub.pull("hwchase17/react")

# Create the ReAct agent
agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

# Wrap with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True
)

# --- Streamlit UI ---
query = st.text_input("🔍 Ask me something (e.g., 'What is the weather in London?')")

if query:
    with st.spinner("🤔 Thinking..."):
        result = agent_executor.invoke({"input": query})
        st.write("### 📝 Answer:")
        st.write(result["output"])
