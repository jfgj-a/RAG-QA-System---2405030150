import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document
import docx

class KnowledgeBase:
    def __init__(self, persist_directory="vector_db"):
        self.persist_directory = persist_directory
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.vector_db = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_document(self, file_path):
        """加载单个文档"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".txt":
            try:
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()
                if docs and docs[0].page_content.strip():
                    return docs
                else:
                    print(f"警告: 文件内容为空或无法读取: {file_path}")
                    return []
            except Exception as e:
                print(f"加载TXT文件失败 {file_path}: {e}")
                return []
        elif ext == ".pdf":
            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                return docs
            except Exception as e:
                print(f"加载PDF文件失败 {file_path}: {e}")
                return []
        elif ext == ".docx":
            try:
                doc = docx.Document(file_path)
                full_text = []
                for para in doc.paragraphs:
                    full_text.append(para.text)
                content = '\n'.join(full_text)
                if content.strip():
                    return [Document(page_content=content, metadata={"source": file_path})]
                else:
                    print(f"警告: DOCX文件内容为空: {file_path}")
                    return []
            except Exception as e:
                print(f"加载DOCX文件失败 {file_path}: {e}")
                return []
        else:
            print(f"不支持的文件格式: {ext}")
            return []
    
    def load_documents_from_folder(self, folder_path):
        """从文件夹加载所有文档"""
        documents = []
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if os.path.isfile(file_path):
                try:
                    docs = self.load_document(file_path)
                    documents.extend(docs)
                    print(f"成功加载文档: {filename}")
                except Exception as e:
                    print(f"加载文档失败 {filename}: {e}")
        return documents
    
    def build_vector_db(self, documents):
        """构建向量数据库"""
        if not documents:
            print("没有文档需要处理")
            return
        
        print(f"开始处理 {len(documents)} 个文档...")
        
        # 分割文档
        split_docs = self.text_splitter.split_documents(documents)
        print(f"文档分割完成，共生成 {len(split_docs)} 个文本块")
        
        # 创建向量数据库
        self.vector_db = Chroma.from_documents(
            documents=split_docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        print("向量数据库构建完成")
    
    def load_vector_db(self):
        """加载已有的向量数据库"""
        if os.path.exists(self.persist_directory):
            self.vector_db = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            print("向量数据库加载成功")
        else:
            print("向量数据库不存在")
    
    def search(self, query, k=3):
        """检索最相关的文本块"""
        if not self.vector_db:
            return []
        
        results = self.vector_db.similarity_search(query, k=k)
        return results
    
    def get_documents_count(self):
        """获取向量数据库中文档数量"""
        if self.vector_db:
            return len(self.vector_db.get()["ids"])
        return 0

def main():
    # 测试知识库构建
    kb = KnowledgeBase()
    
    # 加载文档
    documents = kb.load_documents_from_folder("documents")
    
    # 构建向量数据库
    kb.build_vector_db(documents)
    
    # 测试检索功能
    query = "Transformer是什么？"
    results = kb.search(query, k=3)
    print(f"\n检索结果 ({query}):")
    for i, doc in enumerate(results, 1):
        print(f"\n结果 {i}:")
        print(doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content)

if __name__ == "__main__":
    main()