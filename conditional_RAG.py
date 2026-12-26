import os
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages 
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.vectorstores import FAISS 
from dotenv import load_dotenv

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

#step1 - building the retreiver
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

def build_retriever(pdf_path : str) :
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap =100)

    chunks = splitter.split_documents(document)

    vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs = {"k" : 4})


academic_retriever = build_retriever(r"C:\Users\dell\Downloads\project_3\UG_Manual.pdf")
hall_retriever = build_retriever(r"C:\Users\dell\Downloads\project_3\Hall Management- Rules, Procedures and Guidelines.pdf")
ragging_retriever = build_retriever(r"C:\Users\dell\Downloads\project_3\anti-ragging2026-14-07-26.pdf")

#step-2 State 

class State(TypedDict) :
    programme : str
    messages : Annotated[list, add_messages]
    query_type : str
    retrieved_context : str


#step-3 - Nodes generation 

def classifier_node(state : State) -> dict :
    """Look at the latest user message and check which path to take"""

    last_message = state['messages'][-1].content

    prompt = (
        "Classify the following IIT Kanpur student query into exactly one category: "
        "'academic', 'hall', 'anti_ragging', or 'general'.\n\n"
        "Use 'academic' for questions about the UG Manual, credits, CPI, SPI, "
        "course registration, grading, exams, leave, branch change, minors, "
        "double major, probation, termination, or degree requirements.\n"
        "Use 'hall' for questions about hostel or hall management rules, room allotment, "
        "mess, canteen, guests, visitors, hall dues, HEC, wardens, or hostel facilities.\n"
        "Use 'anti_ragging' for questions about ragging rules, definitions, punishments, "
        "anti-ragging committee, squads, helplines, reporting ragging, or student advisories.\n"
        "Use 'general' for greetings, casual talk, or anything not related to "
        "IITK academics, hall rules, or anti-ragging policies.\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word: academic, hall, anti_ragging, or general."
    )

    response = llm.invoke(prompt)
    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "hall" in category:
        category = "hall"
    elif "ragging" in category:
        category = "anti_ragging"
    else:
        category = "general"

    return {"query_type": category}

def academic_rag_node(state: State) -> dict :
    query = state["messages"][-1].content
    docs = academic_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"retrieved_context": context}

def hall_rag_node(state: State) -> dict:
    query = state["messages"][-1].content
    docs = hall_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"retrieved_context": context}


def anti_ragging_rag_node(state: State) -> dict:
    query = state["messages"][-1].content
    docs = ragging_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"retrieved_context": context}


def general_node(state: State) -> dict:
    return {"retrieved_context": "No retrieval needed"}


def response_node(state: State) -> dict:
    query = state["messages"][-1].content
    programme = state.get("programme", "IITK")
    context = state.get("retrieved_context", "")

    if context == "No retrieval needed":
        prompt = (
            f"You are a friendly IIT Kanpur student assistant talking to a {programme} student.\n"
            f"Answer the following query naturally using your general knowledge.\n\n"
            f"Query: {query}"
        )
    else:
        prompt = (
            f"You are an IIT Kanpur campus assistant helping a {programme} student.\n"
            f"Use the following context from official IITK documents (UG Manual, Hall Management Rules, "
            f"or Anti-Ragging Guidelines) to answer the question accurately.\n"
            f"If the answer is not in the context, clearly say you could not find it in the documents "
            f"instead of making up rules.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and concise answer."
        )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}

def route_query(state : State) :
    if state["query_type"] == "academic" :
        return "academic_rag"
    elif state["query_type"] == "hall":
        return "hall_rag"
    elif state["query_type"] == "anti_ragging" :
        return "anti_ragging_rag"
    else :
        return "general"

#step-5 building the graph 

graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag", academic_rag_node)
graph.add_node("hall_rag", hall_rag_node)
graph.add_node("anti_ragging_rag", anti_ragging_rag_node)
graph.add_node("general", general_node)
graph.add_node("response", response_node)


#edges 
graph.add_edge(START, "classifier")
graph.add_conditional_edges("classifier", route_query)
graph.add_edge("academic_rag", "response")
graph.add_edge("general", "response")
graph.add_edge("hall_rag", "response")
graph.add_edge("anti_ragging_rag", "response")

graph.add_edge("response", END)

app = graph.compile()

print("Which programme are you in?")
print("1. B.Tech")
print("2. BS")
print("3. Dual Degree (B.Tech-M.Tech / BS-MS)")

choice = input("\nEnter 1, 2 or 3: ").strip()

programme_map = {
    "1": "B.Tech",
    "2": "BS",
    "3": "Dual Degree"
}

student_programme = programme_map.get(choice, "B.Tech")

print(f"\nGreat! You're set as a {student_programme} student.")

while True :
    user_query = input("You: ")

    if user_query.lower() in ["exit", "quit"] :
        break

    result = app.invoke({
        "programme": student_programme,
        "messages" : [("human", user_query)]
    })

    print(f"Assistant : {result['messages'][-1].content}")




