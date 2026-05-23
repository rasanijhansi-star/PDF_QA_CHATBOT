import re

def clean_text(text):
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    return text.strip()

from langchain_text_splitters import RecursiveCharacterTextSplitter
def chunk_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    # 🔥 CLEAN EACH CHUNK
    for chunk in chunks:
        chunk.page_content = clean_text(chunk.page_content)

    return chunks