import json
from langchain.docstore.document import Document

def load_json_as_documents(path: str):
    """Loads JSON file and converts top-level objects into Documents.
    Supports list of objects or a single object. Converts each object's key-values to text.
    """
    docs = []
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        for i, obj in enumerate(data):
            text = _obj_to_text(obj)
            docs.append(Document(page_content=text, metadata={'source': f'{path}::item_{i}'}))
    elif isinstance(data, dict):
        text = _obj_to_text(data)
        docs.append(Document(page_content=text, metadata={'source': path}))
    else:
        # fallback: stringify
        docs.append(Document(page_content=str(data), metadata={'source': path}))
    return docs

def _obj_to_text(obj):
    parts = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            parts.append(f"{k}: {v}")
    else:
        parts.append(str(obj))
    return "\n".join(parts)
