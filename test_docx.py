from knowledge_base import KnowledgeBase

kb = KnowledgeBase()
docs = kb.load_documents_from_folder('documents')
print(f'Loaded {len(docs)} documents')
if docs:
    print(f'Document content preview: {docs[0].page_content[:200]}...')
else:
    print('No documents loaded')
