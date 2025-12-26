# Enhanced Adaptive RAG for Diabetic Retinopathy Chatbot
# Using OpenRouter DeepSeek API with CSV Q&A data

import os
import pandas as pd
import numpy as np
from typing import List, Literal, TypedDict, Annotated, Optional, Dict, Any
from dotenv import load_dotenv
import requests
import json
import pickle
from dataclasses import dataclass
import streamlit as st
# LangChain imports
from langchain_core.messages import HumanMessage, AIMessage, AnyMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# LangGraph imports
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

# Define Command class locally (since langgraph.types might not exist)
class Command(TypedDict):
    update: Dict[str, Any]
    goto: str

from pydantic import BaseModel, Field

# Sentence Transformers for embeddings
from sentence_transformers import SentenceTransformer

load_dotenv()

# ======================= OPENROUTER DEEPSEEK CLIENT =======================
class OpenRouterDeepSeekClient:
    def __init__(self, api_key: str = None):
        """Initialize OpenRouter DeepSeek client"""
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY" or st.secrets.get("OPENROUTER_API_KEY"))
        if not self.api_key:
            print("⚠️ OpenRouter API key not found. Set OPENROUTER_API_KEY environment variable.")
            # For testing without API key
            self.api_key = "test_key"

        self.base_url = "https://openrouter.ai/api/v1"
        self.model = "deepseek/deepseek-r1-distill-qwen-32b"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "Diabetic Retinopathy AI Assistant"
        }

    def chat_completion(self, messages: List[dict], temperature: float = 0.1, max_tokens: int = 1000) -> str:
        """Make chat completion request to DeepSeek via OpenRouter"""

        if self.api_key == "test_key":
            # Mock response for testing
            return "This is a test response. Please set up your OpenRouter API key to get actual AI responses."

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 0.9
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"]

        except Exception as e:
            print(f"❌ OpenRouter API error: {e}")
            return "I'm sorry, I'm having trouble processing your request right now."

# ======================= STATE DEFINITION =======================
class DiabeticRetinopathyRAGState(TypedDict):
    """State for Diabetic Retinopathy Adaptive RAG"""
    messages: Annotated[List[AnyMessage], add_messages]
    query: str
    query_classification: Literal["diabetic_retinopathy", "related_eye_condition", "non_medical", "general_medical"]

    # Retrieval tracking
    retrieved_docs: List[str]
    retrieval_confidence: float
    exact_match_found: bool

    # Generation tracking
    generated_answer: str
    is_grounded: bool
    addresses_question: bool

    # Adaptive routing
    retrieval_attempts: int
    max_retrieval_attempts: int
    final_answer: str

# ======================= DIABETIC RETINOPATHY RAG SYSTEM =======================
class DiabeticRetinopathyRAG:
    def __init__(self):
        """Initialize the Diabetic Retinopathy RAG system"""

        # Initialize OpenRouter DeepSeek client
        self.llm_client = OpenRouterDeepSeekClient()

        # Initialize embedding model
        print("🔄 Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Load and process CSV data
        self.load_csv_data()

        # Create vector store from CSV data
        self.create_vectorstore()

        # Domain keywords for diabetic retinopathy
        self.domain_keywords = [
            'diabetic retinopathy', 'retinopathy', 'diabetic eye', 'retina', 'retinal',
            'macula', 'macular edema', 'vitreous', 'hemorrhage', 'exudates',
            'microaneurysms', 'neovascularization', 'proliferative', 'nonproliferative',
            'laser therapy', 'photocoagulation', 'anti-vegf', 'injection',
            'fundus', 'ophthalmologist', 'optometrist', 'vision loss', 'blindness',
            'blood vessels', 'capillaries', 'ischemia', 'cotton wool spots',
            'hard exudates', 'dot blot hemorrhages', 'flame hemorrhages',
            'diabetes', 'diabetic', 'blood sugar', 'glucose', 'hba1c',
            'screening', 'dilated eye exam', 'fluorescein angiography', 'oct'
        ]

        # Related eye condition keywords
        self.related_eye_keywords = [
            'glaucoma', 'cataract', 'macular degeneration', 'dry eyes',
            'eye pressure', 'optic nerve', 'cornea', 'lens', 'iris',
            'conjunctivitis', 'stye', 'eye infection', 'vision problems'
        ]

    def load_csv_data(self):
        """Load Q&A data from CSV files"""
        print("📚 Loading CSV Q&A data...")

        try:
            # FIXED: Correct way to construct file paths
            data_dir = "data"  # Assuming CSV files are in a 'data' subdirectory

            # Try to load from data directory first
            if os.path.exists(data_dir):
                csv_files = [
                    os.path.join(data_dir, 'diabetic-retinopathy-qa_1.csv'),
                    os.path.join(data_dir, 'diabetic-retinopathy-qa_2.csv'),
                    os.path.join(data_dir, 'diabetic-retinopathy-qa_3.csv'),
                    os.path.join(data_dir, 'diabetic-retinopathy-qa_4.csv')
                ]
            else:
                # Try to load from current directory
                csv_files = [
                    'diabetic-retinopathy-qa_1.csv',
                    'diabetic-retinopathy-qa_2.csv',
                    'diabetic-retinopathy-qa_3.csv',
                    'diabetic-retinopathy-qa_4.csv'
                ]

            # Load CSV files
            dataframes = []
            for file_path in csv_files:
                if os.path.exists(file_path):
                    df = pd.read_csv(file_path)  # FIXED: Single argument to read_csv
                    dataframes.append(df)
                    print(f"✅ Loaded {file_path}: {len(df)} rows")
                else:
                    print(f"⚠️ File not found: {file_path}")

            if not dataframes:
                raise FileNotFoundError("No CSV files found")

            # Standardize column names for each dataframe
            df1, df2, df3, df4 = dataframes if len(dataframes) == 4 else (dataframes + [pd.DataFrame()] * 4)[:4]

            # Rename columns to standardize
            if not df1.empty:
                df1 = df1.rename(columns={'question': 'Question', 'answer': 'Answer'})
            if not df2.empty:
                df2 = df2.rename(columns={'Response': 'Answer'})
            if not df3.empty:
                df3 = df3.rename(columns={'input': 'Question', 'output': 'Answer'})
            if not df4.empty:
                df4 = df4.rename(columns={'Question': 'Question', 'Answer': 'Answer'})

            # Combine all datasets
            valid_dfs = [df for df in [df1, df2, df3, df4] if not df.empty and 'Question' in df.columns and 'Answer' in df.columns]

            if valid_dfs:
                self.qa_df = pd.concat([df[['Question', 'Answer']] for df in valid_dfs], ignore_index=True)

                # Clean data
                self.qa_df = self.qa_df.dropna()
                self.qa_df['Question'] = self.qa_df['Question'].astype(str)
                self.qa_df['Answer'] = self.qa_df['Answer'].astype(str)

                print(f"✅ Loaded {len(self.qa_df)} total Q&A pairs")
            else:
                raise ValueError("No valid dataframes with Question/Answer columns")

        except Exception as e:
            print(f"❌ Error loading CSV data: {e}")
            # Create dummy data for testing
            self.qa_df = pd.DataFrame({
                'Question': [
                    'What is diabetic retinopathy?',
                    'What are the symptoms of diabetic retinopathy?',
                    'How is diabetic retinopathy treated?'
                ],
                'Answer': [
                    'Diabetic retinopathy is a diabetes complication that affects the eyes.',
                    'Symptoms include blurred vision, floaters, and vision loss.',
                    'Treatment includes laser therapy, injections, and blood sugar control.'
                ]
            })
            print(f"⚠️ Using dummy data: {len(self.qa_df)} Q&A pairs")

    def create_vectorstore(self):
        """Create vector store from Q&A data"""
        print("🔍 Creating vector store...")

        if self.qa_df.empty:
            print("❌ No data to create vector store")
            self.vectorstore = None
            return

        try:
            # Create documents
            documents = []
            for idx, row in self.qa_df.iterrows():
                doc = Document(
                    page_content=row['Question'],
                    metadata={
                        'answer': row['Answer'],
                        'question': row['Question'],
                        'source': 'diabetic_retinopathy_qa',
                        'id': idx
                    }
                )
                documents.append(doc)

            # Create FAISS vector store
            embeddings = HuggingFaceEmbeddings(
                model_name='sentence-transformers/all-MiniLM-L6-v2',
                model_kwargs={'device': 'cpu'}
            )

            self.vectorstore = FAISS.from_documents(documents, embeddings)

            print(f"✅ Created vector store with {len(documents)} documents")

        except Exception as e:
            print(f"❌ Error creating vector store: {e}")
            self.vectorstore = None

    def is_diabetic_retinopathy_related(self, query: str) -> tuple[bool, str]:
        """Check if query is related to diabetic retinopathy"""
        query_lower = query.lower()

        # Check for diabetic retinopathy keywords
        dr_matches = [kw for kw in self.domain_keywords if kw in query_lower]
        if dr_matches:
            return True, "diabetic_retinopathy"

        # Check for related eye condition keywords
        eye_matches = [kw for kw in self.related_eye_keywords if kw in query_lower]
        if eye_matches:
            return True, "related_eye_condition"

        # Check for general medical terms
        medical_keywords = ['medical', 'health', 'disease', 'treatment', 'symptoms', 'diagnosis']
        medical_matches = [kw for kw in medical_keywords if kw in query_lower]
        if medical_matches:
            return True, "general_medical"

        return False, "non_medical"

    def find_similar_qa(self, query: str, top_k: int = 3, threshold: float = 0.6) -> tuple[List[str], float, bool]:
        """Find similar Q&A pairs using vector similarity"""

        if not self.vectorstore:
            return [], 0.0, False

        try:
            # Search for similar questions
            docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=top_k)

            relevant_docs = []
            confidences = []
            exact_match = False

            for doc, distance in docs_with_scores:
                # Convert distance to similarity score
                similarity = max(0.0, 1.0 - (distance / 2.0))  # Adjust based on distance metric

                if similarity >= threshold:
                    answer = doc.metadata.get('answer', '')
                    question = doc.metadata.get('question', '')

                    # Check for exact or near-exact match
                    if similarity > 0.9:
                        exact_match = True

                    context = f"Q: {question}\nA: {answer}"
                    relevant_docs.append(context)
                    confidences.append(similarity)

                    print(f"✅ Found relevant Q&A (similarity: {similarity:.3f})")

            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            return relevant_docs, avg_confidence, exact_match

        except Exception as e:
            print(f"❌ Error in similarity search: {e}")
            return [], 0.0, False

    def generate_with_context(self, query: str, context_docs: List[str]) -> str:
        """Generate answer using retrieved context"""

        context_text = "\n\n".join(context_docs)

        messages = [
            {
                "role": "system",
                "content": """You are a medical AI assistant specialized in diabetic retinopathy. 

STRICT GUIDELINES:
1. ONLY answer questions about diabetic retinopathy and closely related eye conditions
2. Use the provided medical context to answer accurately
3. If the question is outside diabetic retinopathy, respond: "I can only provide information about diabetic retinopathy and related eye conditions."
4. Always recommend consulting an eye care professional for diagnosis and treatment
5. Be accurate, concise, and professional
6. Use the exact medical information from the context when available"""
            },
            {
                "role": "user", 
                "content": f"Medical Context:\n{context_text}\n\nQuestion: {query}\n\nProvide a professional medical response:"
            }
        ]

        return self.llm_client.chat_completion(messages, temperature=0.1, max_tokens=1000)

    def generate_without_context(self, query: str, query_type: str) -> str:
        """Generate answer without specific context"""

        if query_type == "non_medical":
            return "I can only provide information about diabetic retinopathy and related eye conditions. Please ask me questions about diabetic retinopathy, eye health related to diabetes, or similar topics."

        messages = [
            {
                "role": "system",
                "content": """You are a medical AI assistant specialized in diabetic retinopathy.

STRICT GUIDELINES:
1. ONLY answer questions about diabetic retinopathy and closely related eye conditions
2. If you don't have specific information, clearly state your limitations
3. Always recommend consulting an eye care professional
4. Provide general information while emphasizing the need for professional medical advice
5. Be accurate and professional"""
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nProvide a professional medical response within your expertise in diabetic retinopathy:"
            }
        ]

        return self.llm_client.chat_completion(messages, temperature=0.1, max_tokens=1000)

# ======================= NODE FUNCTIONS =======================
def classify_query(state: DiabeticRetinopathyRAGState, rag_system: DiabeticRetinopathyRAG) -> DiabeticRetinopathyRAGState:
    """Classify the medical query"""
    print("🔍 CLASSIFYING MEDICAL QUERY")

    query = state["query"]
    is_related, classification = rag_system.is_diabetic_retinopathy_related(query)

    print(f"📊 Classification: {classification}")

    return {"query_classification": classification}

def retrieve_documents(state: DiabeticRetinopathyRAGState, rag_system: DiabeticRetinopathyRAG) -> DiabeticRetinopathyRAGState:
    """Retrieve relevant Q&A documents"""
    print("📚 RETRIEVING RELEVANT DOCUMENTS")

    query = state["query"]
    classification = state["query_classification"]

    if classification == "non_medical":
        return {
            "retrieved_docs": [],
            "retrieval_confidence": 0.0,
            "exact_match_found": False
        }

    # Find similar Q&A pairs
    docs, confidence, exact_match = rag_system.find_similar_qa(query, top_k=3, threshold=0.6)

    print(f"📊 Retrieved {len(docs)} documents (confidence: {confidence:.3f})")
    print(f"🎯 Exact match found: {exact_match}")

    return {
        "retrieved_docs": docs,
        "retrieval_confidence": confidence,
        "exact_match_found": exact_match
    }

def generate_answer(state: DiabeticRetinopathyRAGState, rag_system: DiabeticRetinopathyRAG) -> DiabeticRetinopathyRAGState:
    """Generate answer using retrieved context or general knowledge"""
    print("🤖 GENERATING ANSWER")

    query = state["query"]
    docs = state.get("retrieved_docs", [])
    classification = state["query_classification"]
    confidence = state.get("retrieval_confidence", 0.0)

    if docs and confidence > 0.5:
        # Generate with context
        answer = rag_system.generate_with_context(query, docs)
        print("✅ Generated answer WITH context")
    else:
        # Generate without specific context
        answer = rag_system.generate_without_context(query, classification)
        print("🧠 Generated answer WITHOUT specific context")

    return {"generated_answer": answer}

def finalize_answer(state: DiabeticRetinopathyRAGState, rag_system: DiabeticRetinopathyRAG) -> DiabeticRetinopathyRAGState:
    """Finalize the answer"""
    print("✅ FINALIZING ANSWER")

    answer = state["generated_answer"]
    query = state["query"]

    # Add disclaimer for medical advice
    if any(word in query.lower() for word in ['treatment', 'diagnosis', 'symptoms', 'should i']):
        answer += "\n\n⚠️ **Important**: This information is for educational purposes only. Please consult an eye care professional for proper diagnosis and treatment."

    return {"final_answer": answer}

# ======================= GRAPH CONSTRUCTION =======================
def create_diabetic_retinopathy_rag_graph():
    """Create the Diabetic Retinopathy RAG workflow graph"""

    rag_system = DiabeticRetinopathyRAG()

    # Create the graph
    workflow = StateGraph(DiabeticRetinopathyRAGState)

    # Add nodes
    workflow.add_node("classify_query", lambda state: classify_query(state, rag_system))
    workflow.add_node("retrieve_documents", lambda state: retrieve_documents(state, rag_system))
    workflow.add_node("generate_answer", lambda state: generate_answer(state, rag_system))
    workflow.add_node("finalize", lambda state: finalize_answer(state, rag_system))

    # Set entry point
    workflow.set_entry_point("classify_query")

    # FIXED: Add proper edges (no Command routing for simplicity)
    workflow.add_edge("classify_query", "retrieve_documents")
    workflow.add_edge("retrieve_documents", "generate_answer")
    workflow.add_edge("generate_answer", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()

# ======================= MAIN INTEGRATION FUNCTION =======================
def create_diabetic_retinopathy_chatbot():
    """Create the main chatbot function"""

    print("🏥 Initializing Diabetic Retinopathy RAG Chatbot...")

    # Create the RAG workflow
    diabetic_rag = create_diabetic_retinopathy_rag_graph()

    def process_query(query: str) -> str:
        """Process a query through the Diabetic Retinopathy RAG system"""

        initial_state = {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "query_classification": "diabetic_retinopathy",
            "retrieved_docs": [],
            "retrieval_confidence": 0.0,
            "exact_match_found": False,
            "generated_answer": "",
            "is_grounded": True,
            "addresses_question": True,
            "retrieval_attempts": 0,
            "max_retrieval_attempts": 1,
            "final_answer": ""
        }

        try:
            print(f"\n🔄 Processing query: {query}")
            result = diabetic_rag.invoke(initial_state)
            final_answer = result.get("final_answer", "I'm sorry, I couldn't process your query.")

            return final_answer

        except Exception as e:
            print(f"❌ RAG processing error: {e}")
            return "I'm experiencing technical difficulties. Please try rephrasing your question or consult a healthcare professional."

    return process_query

# ======================= USAGE EXAMPLE =======================
if __name__ == "__main__":

    # Create the chatbot
    chatbot = create_diabetic_retinopathy_chatbot()

    # Test queries
    test_queries = [
        "What is diabetic retinopathy?",
        "What are the symptoms of diabetic retinopathy?",
        "How is diabetic retinopathy treated?",
        "What is the weather like today?",  # Non-medical query
    ]

    print("\n" + "="*80)
    print("🏥 DIABETIC RETINOPATHY AI ASSISTANT - TESTING")
    print("="*80)

    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. Query: {query}")
        print("-" * 60)

        response = chatbot(query)
        print(f"Response: {response}")

        if i < len(test_queries):
            print("\n" + "="*60)
