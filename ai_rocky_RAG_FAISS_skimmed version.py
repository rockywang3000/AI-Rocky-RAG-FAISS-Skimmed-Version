''' 
Purpose: 
The program will request customers through sending personalized emails to write reviews for their recently purchased products"

Author: Rocky Wang
Date: 8/2025
'''
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, trace, function_tool,OpenAIChatCompletionsModel, input_guardrail, GuardrailFunctionOutput
from openai.types.responses import ResponseTextDeltaEvent
from typing import Dict
import boto3
import os
import asyncio
import glob
import gradio as gr
from openai import OpenAI


from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain.vectorstores import FAISS

import numpy as np
from sklearn.manifold import TSNE
import plotly.graph_objects as go
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

"""
## Current issues for future improvements:
### email get into Gmail's promotion category
### review link should be provided, the email templates should be populated with the right fields
### Man in the middle to check emails before sending
### fill in customer's name, email, orders info automatically

"""

load_dotenv(override=True)

openai_api_key = os.getenv('OPENAI_API_KEY')
deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
else:
    print("OpenAI API Key not set")


if deepseek_api_key:
    print(f"DeepSeek API Key exists and begins {deepseek_api_key[:3]}")
else:
    print("DeepSeek API Key not set (and this is optional)")


folders = glob.glob("knowledge-base/*")

 
text_loader_kwargs = {'encoding': 'utf-8'}


documents = []
for folder in folders:
    doc_type = os.path.basename(folder)
    loader = DirectoryLoader(folder, glob="**/*.md", loader_cls=TextLoader, loader_kwargs=text_loader_kwargs)
    folder_docs = loader.load()
    for doc in folder_docs:
        doc.metadata["doc_type"] = doc_type
        documents.append(doc)


text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

doc_types = set(chunk.metadata['doc_type'] for chunk in chunks)
print(f"Document types found: {', '.join(doc_types)}")


#embeddings = OpenAIEmbeddings()

from langchain.embeddings import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


vectorstore = FAISS.from_documents(chunks, embedding=embeddings)

total_vectors = vectorstore.index.ntotal
dimensions = vectorstore.index.d


#MODEL = "gpt-4o-mini"
#MODEL = "deepseek-chat"
#llm = ChatOpenAI(temperature=0.7, model_name=deepseek_model)
#llm = ChatOpenAI(temperature=0.7, model_name=MODEL)
llm = ChatOpenAI(
    model="deepseek-chat",  # Or other specific DeepSeek model names like "deepseek-coder"
    openai_api_base="https://api.deepseek.com/v1",
    openai_api_key=os.environ["DEEPSEEK_API_KEY"],
    temperature=0.7, 
    max_tokens=1024 
)


memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)

retriever = vectorstore.as_retriever(search_kwargs={"k": 25})  # the default is 3. send more trunks here!!!


conversation_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory)

@function_tool
def rag(query: str) -> str:
    result = conversation_chain.invoke({"question":query})
    return result["answer"]
 

### Below is email agent

from aws_email import SESEmailSender

load_dotenv(override=True)


AWS_ACCESS_KEY_ID = os.getenv('AWS_ACCESS_KEY_ID')
AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY')
AWS_REGION = os.getenv('AWS_REGION', 'us-west-2')


ses_client = boto3.client(
    'ses',
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name=AWS_REGION
)

email_sender = SESEmailSender(ses_client)

@function_tool
def send_text_email(subject: str, body_text: str,recipient_email: str) -> Dict[str, str]:
    
    sender = "noreply@.........com"  
    recipients = [recipient_email]        
    subject = subject
    body_text = body_text
    
    try:
        response = email_sender.send_simple_email(
            sender=sender,
            recipients=recipients,
            subject=subject,
            body_text=body_text
        )
        return response
    except Exception as e:
        print(f"Failed Sending Email: {e}")
        return None


DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
deepseek_client = AsyncOpenAI(base_url=DEEPSEEK_BASE_URL, api_key=deepseek_api_key)
deepseek_model = OpenAIChatCompletionsModel(model="deepseek-chat", openai_client=deepseek_client)



subject_instructions = "You can write a subject for a cold sales email. Make sure it doesn't sounds so salesy that gmail will flag it and send the mail to promotion category. \
You are given a message and you need to write a subject for an email that is likely to get a response."

subject_writer = Agent(name="Email subject writer", instructions=subject_instructions, model=deepseek_model)

subject_tool = subject_writer.as_tool(tool_name="subject_writer", tool_description="Write a subject for a cold sales email")

emailer_agent_tools = [subject_tool, send_text_email]


instructions ="You are an email subject writer and sender. You receive the recipient email address and the body of an email to be sent. \
You first use the subject_writer tool to write a subject for the email, then you use the send_text_email tool to send the email with the subject and text body."

emailer_agent = Agent(
    name="Email Manager",
    instructions=instructions,
    tools=emailer_agent_tools,
    model=deepseek_model,
    handoff_description="Write a subject for an email and send it")


handoffs = [emailer_agent]


##################################

instructions1 = "You are a professional sales agent for the company, \
Your main goal is write emails to request customers to write reviews on review websites about their recent purchases. \
You write professional, serious cold emails. Make sure it doesn't sounds so salesy that gmail will flag it and send the mail to promotion category."

instructions2 = "You are a humorous, engaging sales agent for the company, \
Your main goal is write emails to request customers to write reviews on review websites about their recent purchases. \
You write witty, engaging cold emails that are likely to get a response. Make sure it doesn't sounds so salesy that gmail will flag it and send the mail to promotion category."

instructions3 = "You are a busy sales agent working for the company, \
Your main goal is write emails to request customers to write reviews on review websites about their recent purchases. \
You write concise, to the point cold emails. Make sure it doesn't sounds so salesy that gmail will flag it and send the mail to promotion category."

sales_agent1 = Agent(
        name="Professional Sales Agent",
        instructions=instructions1,
        #model="gpt-4o-mini"
        model=deepseek_model
)

sales_agent2 = Agent(
        name="Engaging Sales Agent",
        instructions=instructions2,
        model=deepseek_model
)

sales_agent3 = Agent(
        name="Busy Sales Agent",
        instructions=instructions3,
        model=deepseek_model
)


description = "write an email to request customers to write reviews on review websites about their recent purchases."

tool1 = sales_agent1.as_tool(tool_name="sales_agent1", tool_description=description)
tool2 = sales_agent2.as_tool(tool_name="sales_agent2", tool_description=description)
tool3 = sales_agent3.as_tool(tool_name="sales_agent3", tool_description=description)

sale_manager_tools = [tool1, tool2, tool3,rag]


#####################


sales_manager_instructions = """
You are a Sales Manager for the company. Your goal is to find the single best cold review request email using the sales_agent tools.
 
Follow these steps carefully:
1. Find the customer name from the question if there is one: Then use rag tool to bring back more information such as recent transactions related to that customer.

1. Generate Drafts: with customer's name and their recently transactions, use all three sales_agent tools to generate three different email drafts. Do not proceed until all three drafts are ready.
 
2. Evaluate and Select: Review the drafts and choose the single best email using your judgment of which one is most effective.

3. Handoff for Sending: Pass ONLY the winning email draft and the recipient email address to the 'Email Manager' agent. The Email Manager will take care of subject writing and sending the email to the recipient email address.


Crucial Rules:
- You must use the sales agent tools to generate the drafts — do not write them yourself.
- You must hand off exactly ONE email to the Email Manager — never more than one.
"""


sales_manager = Agent(
    name="Sales Manager",
    instructions=sales_manager_instructions,
    tools=sale_manager_tools,
    handoffs=handoffs,
    model=deepseek_model)



################Gradio part
# ON gradio, questions:  send an email to John Doe requesting writing reviews from Rocky, using his recent transactions


# "Send a cold review requesting email addressed to John Doe from Alice"
# Send a cold review requesting email addressed to John Doe from Alice, John's email is .....@gmail.com
async def chat(question, history):
    try:
        with trace("Review manager"):
            result = await Runner.run(sales_manager, question)
            return "Agents ran successfully and email sent!"
            #print(f"Final output: {result.final_output}")
    except Exception as e:
        return f"Agent failed with error: {e}"


view = gr.ChatInterface(chat, type="messages").launch(inbrowser=True)




























