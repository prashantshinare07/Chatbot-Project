import os, glob, json
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document
from utils.pdf_parser import extract_text_from_pdf
from utils.json_query import load_json_as_documents

class VectorStoreManager:
    def __init__(self, faiss_path='vectordb.faiss'):
        self.faiss_path = faiss_path
        self.data_folder = os.path.join(os.path.dirname(__file__), 'data')
        os.makedirs(self.data_folder, exist_ok=True)
        self.emb = OpenAIEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    def _gather_documents(self):
        docs = []
        # PDFs
        for path in glob.glob(os.path.join(self.data_folder, '*.pdf')):
            text = extract_text_from_pdf(path)
            docs.append(Document(page_content=text, metadata={'source': os.path.basename(path)}))
        # JSON files -> converted to Documents
        for path in glob.glob(os.path.join(self.data_folder, '*.json')):
            docs.extend(load_json_as_documents(path))
        return docs

    def build_from_data_folder(self, rebuild=False):
        docs = self._gather_documents()
        if not docs:
            print('No documents found in data/ to index.')
            return
        # split
        split_docs = []
        for d in docs:
            parts = self.text_splitter.split_text(d.page_content)
            for i, p in enumerate(parts):
                md = dict(d.metadata)
                md.update({'chunk': i})
                split_docs.append(Document(page_content=p, metadata=md))
        # create FAISS
        faiss_index = FAISS.from_documents(split_docs, self.emb)
        faiss_index.save_local(self.faiss_path)
        print(f'Indexed {len(split_docs)} chunks. Saved to {self.faiss_path}')

    def _load_faiss(self):
        if not os.path.exists(self.faiss_path):
            raise FileNotFoundError('FAISS index not found. Please build the index first.')
        return FAISS.load_local(self.faiss_path, self.emb)

    def list_indexed_files(self):
        try:
            db = self._load_faiss()
            # We don't store original file list in FAISS by default, so report files in data/
            files = [os.path.basename(p) for p in glob.glob(os.path.join(self.data_folder, '*'))]
            return files
        except Exception:
            return []

    def chat(self, query, top_k=4):
        db = self._load_faiss()
        docs_and_scores = db.similarity_search_with_score(query, k=top_k)
        # prepare context from top docs
        context = "\n\n".join([f"Source: {d.metadata.get('source','unknown')} - {d.page_content}" for d,score in docs_and_scores])
        # Simple LLM call using LangChain LLM wrappers (OpenAI)
        from langchain.chat_models import ChatOpenAI
        from langchain.prompts import PromptTemplate
        llm = ChatOpenAI(temperature=0.2, model='gpt-4o-mini')  # change to your preferred model
        prompt = PromptTemplate(template="""{base_prompt}

        CONTEXT:
        {context}

        USER QUERY:
        {query}

        ANSWER:""", input_variables=['base_prompt','context','query'])
        full_prompt = prompt.format(base_prompt=\"Use the provided context to answer the user's query concisely. If the answer is not in the context, respond with 'I don't know from the provided documents.'\", context=context, query=query)
        resp = llm(full_prompt)
        # LangChain ChatOpenAI returns an LLMResult-like object; convert to string
        try:
            return resp.content
        except Exception:
            # fallback if returned differently
            return str(resp)
