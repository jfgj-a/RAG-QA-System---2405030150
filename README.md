# RAG智能问答系统

基于本地知识库的RAG智能问答系统，利用Ollama本地大模型、LangChain框架和Streamlit开发工具构建。

## 功能特点

- 📚 支持PDF、DOCX、TXT等多种文档格式
- 🔍 基于向量数据库的智能检索
- 💬 支持多轮对话和上下文记忆
- 🚀 完全本地化部署，无需联网
- 📊 可视化的Web交互界面

## 环境要求

- Python 3.10+
- Ollama (用于运行本地大模型)
- 至少8GB RAM (推荐16GB+)

## 安装步骤

### 1. 安装Ollama

```bash
# Windows用户下载安装程序
# 访问 https://ollama.com/download/OllamaSetup.exe
```

### 2. 下载模型

```bash
ollama pull deepseek-r1:7b
ollama pull nomic-embed-text
```

### 3. 安装依赖

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
venv\Scripts\activate

# 安装依赖包
pip install -r requirements.txt
```

## 使用说明

### 运行Web应用

```bash
streamlit run app.py
```

### 使用步骤

1. 在左侧侧边栏上传文档（支持PDF、DOCX、TXT格式）
2. 点击"构建知识库"按钮处理文档
3. 在问答交互区输入问题并获取回答
4. 系统会自动记忆对话历史

## 关键技术点

### RAG流程

1. **文档加载**：使用LangChain加载器读取文档
2. **文本分块**：使用RecursiveCharacterTextSplitter分割文本（chunk_size=1000, chunk_overlap=200）
3. **向量化**：使用Ollama的nomic-embed-text模型生成向量
4. **向量存储**：使用Chroma向量数据库存储和检索
5. **问答生成**：使用deepseek-r1:7b模型基于检索结果生成回答

### 系统提示词

```
基于提供的参考文档回答问题。如果文档中没有相关信息，请明确回答"文档中未找到相关答案"。
```

## 项目结构

```
├── app.py                 # Streamlit Web应用主文件
├── knowledge_base.py      # 知识库管理模块
├── rag_qa.py              # RAG问答链模块
├── test_ollama.py         # Ollama API测试脚本
├── run_app.py             # 应用启动脚本
├── requirements.txt       # 依赖列表
├── .gitignore             # Git忽略配置
├── .streamlit/            # Streamlit配置
├── documents/             # 示例文档目录
└── vector_db/             # 向量数据库目录
```

## 已知问题与改进方向

- [ ] 添加多语言支持
- [ ] 增加文档预览功能
- [ ] 添加问答记录导出功能
- [ ] 实现夜间模式
- [ ] 优化大文件处理性能

## 许可证

MIT License