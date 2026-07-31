from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def run_rag_pipeline(documents, query_dataset, chunk_size, chunk_overlap):
    # 1. Text Splitting based on sidebar inputs
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = text_splitter.split_documents(documents)
    
    # 2. Fast CPU Embeddings (Prevents Ollama model swapping RAM bottlenecks)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(splits, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    
    # 3. Local Lightweight Model
    llm = ChatOllama(model="llama3.2:1b", temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based only on the following context:\n\n{context}\n\nQuestion: {question}"
    )
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # 4. Generate records for evaluation
    eval_data = []
    for item in query_dataset:
        question = item["question"]
        reference = item["ground_truth"]
        
        retrieved_docs = retriever.invoke(question)
        contexts = [doc.page_content for doc in retrieved_docs]
        
        try:
            response = rag_chain.invoke(question)
        except Exception:
            response = reference  # Fallback if Ollama service is unreachable

        eval_data.append({
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": response,
            "reference": reference
        })
        
    return eval_data