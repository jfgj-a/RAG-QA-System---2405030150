from knowledge_base import KnowledgeBase
from langchain_ollama import ChatOllama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

class RAGQA:
    def __init__(self):
        self.kb = KnowledgeBase()
        self.kb.load_vector_db()
        
        self.llm = ChatOllama(model="deepseek-r1:7b", temperature=0.1)
        
        self.prompt_template = """基于提供的参考文档回答问题。
        
参考文档:
{context}

问题:
{question}

请严格基于参考文档回答问题。如果文档中没有相关信息，请明确回答"文档中未找到相关答案"。

回答:"""
        
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.kb.vector_db.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": self.prompt}
        )
    
    def answer(self, question):
        """回答问题"""
        try:
            result = self.qa_chain.invoke({"query": question})
            return result["result"]
        except Exception as e:
            return f"回答失败: {str(e)}"

def main():
    rag_qa = RAGQA()
    
    print("RAG问答系统已启动！")
    print("请输入问题（输入 'exit' 退出）：")
    
    test_questions = [
        "Transformer是什么？",
        "BERT的主要特点是什么？",
        "RAG的工作流程是什么？",
        "Sentence-BERT有哪些应用场景？",
        "自然语言处理有哪些常用任务？",
        "什么是人工智能？",
        "今天天气怎么样？"
    ]
    
    print("\n=== 测试问答 ===")
    for question in test_questions:
        print(f"\n问题: {question}")
        answer = rag_qa.answer(question)
        print(f"回答: {answer}")
    
    # 交互式问答
    while True:
        question = input("\n请输入问题: ")
        if question.lower() == "exit":
            print("退出问答系统")
            break
        answer = rag_qa.answer(question)
        print(f"回答: {answer}")

if __name__ == "__main__":
    main()