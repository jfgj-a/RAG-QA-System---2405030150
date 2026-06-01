import streamlit as st
import os
import tempfile
from knowledge_base import KnowledgeBase
from langchain_ollama import ChatOllama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

def init_session_state():
    """初始化会话状态"""
    if 'kb' not in st.session_state:
        st.session_state.kb = KnowledgeBase()
        st.session_state.kb.load_vector_db()
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'qa_chain' not in st.session_state:
        init_qa_chain()

def init_qa_chain():
    """初始化问答链"""
    llm = ChatOllama(model="qwen2:0.5b", temperature=0.1)
    
    prompt_template = """基于提供的参考文档回答问题。

参考文档:
{context}

问题:
{question}

请严格基于参考文档回答问题。如果文档中没有相关信息，请明确回答"文档中未找到相关答案"。

回答:"""
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    if st.session_state.kb.vector_db:
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=st.session_state.kb.vector_db.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": prompt}
        )
    else:
        st.session_state.qa_chain = None

def answer_question(question):
    """回答问题"""
    if not st.session_state.qa_chain:
        return "请先上传文档并构建知识库"
    
    try:
        result = st.session_state.qa_chain.invoke({"query": question})
        return result["result"]
    except Exception as e:
        return f"回答失败: {str(e)}"

def main():
    st.set_page_config(page_title="RAG智能问答系统", page_icon="📚", layout="wide")
    
    st.title("📚 基于本地知识库的RAG智能问答系统")
    
    # 初始化会话状态
    init_session_state()
    
    # 侧边栏
    with st.sidebar:
        st.header("知识库管理")
        
        # 文件上传
        uploaded_files = st.file_uploader(
            "上传文档",
            type=["txt", "pdf", "docx"],
            accept_multiple_files=True
        )
        
        # 构建知识库按钮
        if st.button("📥 构建知识库"):
            if uploaded_files:
                with st.spinner("正在处理文档..."):
                    try:
                        # 创建临时目录
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            # 保存上传的文件
                            for uploaded_file in uploaded_files:
                                file_path = os.path.join(tmp_dir, uploaded_file.name)
                                with open(file_path, "wb") as f:
                                    f.write(uploaded_file.getbuffer())
                                st.info(f"已保存文件: {uploaded_file.name}")
                        
                            # 加载并构建知识库
                            documents = st.session_state.kb.load_documents_from_folder(tmp_dir)
                            st.info(f"加载到 {len(documents)} 个文档")
                            if not documents:
                                st.error("未能加载任何文档，请检查文件格式是否正确")
                                st.stop()
                            
                            st.session_state.kb.build_vector_db(documents)
                            init_qa_chain()
                    
                        st.success(f"成功处理 {len(uploaded_files)} 个文档！")
                        st.info(f"共生成 {st.session_state.kb.get_documents_count()} 个文本块")
                    except Exception as e:
                        st.error(f"构建知识库失败: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
            else:
                st.warning("请先上传文档")
        
        # 使用示例文档测试
        if st.button("📋 使用示例文档"):
            with st.spinner("正在加载示例文档..."):
                try:
                    documents = st.session_state.kb.load_documents_from_folder("documents")
                    if not documents:
                        st.error("示例文档目录为空")
                        st.stop()
                    
                    st.session_state.kb.build_vector_db(documents)
                    init_qa_chain()
                    
                    st.success(f"成功加载 {len(documents)} 个示例文档！")
                    st.info(f"共生成 {st.session_state.kb.get_documents_count()} 个文本块")
                except Exception as e:
                    st.error(f"加载示例文档失败: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # 知识库状态
        st.subheader("知识库状态")
        doc_count = st.session_state.kb.get_documents_count()
        st.info(f"当前知识库文本块数量: {doc_count}")
        
        if doc_count == 0:
            st.warning("知识库为空，请上传文档")
    
    # 主区域 - 问答交互
    st.header("💬 问答交互")
    
    # 显示对话历史
    for i, (question, answer) in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.write(answer)
    
    # 输入框
    question = st.chat_input("请输入您的问题...")
    
    if question:
        # 添加到对话历史
        with st.chat_message("user"):
            st.write(question)
        
        # 获取回答
        with st.chat_message("assistant"):
            with st.spinner("正在思考..."):
                answer = answer_question(question)
                st.write(answer)
        
        # 保存到会话历史
        st.session_state.chat_history.append((question, answer))

if __name__ == "__main__":
    main()