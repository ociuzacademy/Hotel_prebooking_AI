"""Build the chatbot's knowledge base (the FAISS vector database).

Two kinds of knowledge go in:
  1. Files in the rag_data/ folder (PDF, DOCX, TXT, MD), e.g. the help guide.
  2. Restaurants and menu items from the database (approved restaurants only).

Things that change all the time (stock quantity, ratings, reviews) are NOT
stored here. They are added live from the database when a question is asked,
so answers are always up to date without rebuilding.

Run it with:  python manage.py build_rag_index
The chatbot also rebuilds automatically when restaurants or menus change."""

import hashlib
import json
import logging
import threading

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

log = logging.getLogger(__name__)

FINGERPRINT_FILE = 'fingerprint.json'
_build_lock = threading.Lock()


# -----------------------------
# Load files from rag_data/
# -----------------------------

def _load_docx(path):
    import docx  # python-docx
    document = docx.Document(str(path))
    text = '\n'.join(p.text for p in document.paragraphs if p.text.strip())
    return [Document(page_content=text, metadata={'source': path.name})]


def load_file_documents():
    documents = []
    folder = config.data_dir()
    if not folder.exists():
        return documents

    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        try:
            if suffix == '.pdf':
                from langchain_community.document_loaders import PyPDFLoader
                for doc in PyPDFLoader(str(path)).load():
                    doc.metadata['source'] = path.name
                    documents.append(doc)
            elif suffix == '.docx':
                documents.extend(_load_docx(path))
            elif suffix in ('.txt', '.md'):
                text = path.read_text(encoding='utf-8', errors='ignore')
                documents.append(Document(page_content=text, metadata={'source': path.name}))
        except Exception as exc:
            log.warning('Could not read %s: %s', path.name, exc)
    return documents


# -----------------------------
# Load restaurants and menus from the database
# -----------------------------

def _approved_restaurants():
    from ..models import tbl_restaurant
    return tbl_restaurant.objects.filter(status='approved').order_by('id')


def load_database_documents():
    from ..models import tbl_menu

    documents = []
    restaurants = list(_approved_restaurants())

    for r in restaurants:
        items = tbl_menu.objects.filter(restaurant_id=r).order_by('foodcategory')
        dish_list = ', '.join(f'{m.foodcategory} ({m.description.strip()}) - Rs. {m.price}' for m in items)
        text = (
            f'Restaurant: {r.name}\n'
            f'Place / city: {r.plc}\n'
            f'Address: {r.adrs}\n'
            f'Phone: {r.phn}\n'
            f'Table booking: available through the "Book Table" page.\n'
            f'Menu: {dish_list or "No menu items added yet."}'
        )
        documents.append(Document(
            page_content=text,
            metadata={'source': f'Restaurant: {r.name}', 'type': 'restaurant', 'restaurant_id': r.id},
        ))

    approved_ids = [r.id for r in restaurants]
    for m in tbl_menu.objects.filter(restaurant_id__in=approved_ids).select_related('restaurant_id'):
        r = m.restaurant_id
        text = (
            f'Dish / food item: {m.foodcategory}\n'
            f'Description: {m.description.strip()}\n'
            f'Price: Rs. {m.price}\n'
            f'Served at: {r.name}, {r.plc}\n'
            f'How to order: open the restaurant\'s menu, choose the item and add it to the cart.'
        )
        documents.append(Document(
            page_content=text,
            metadata={'source': f'Menu: {m.foodcategory} - {r.name}', 'type': 'menu', 'menu_id': m.id, 'restaurant_id': r.id},
        ))
    return documents


# -----------------------------
# Fingerprint: has anything changed since the last build?
# -----------------------------

def current_fingerprint():
    from ..models import tbl_menu

    h = hashlib.sha256()
    for r in _approved_restaurants().values_list('id', 'name', 'plc', 'adrs', 'phn'):
        h.update(repr(r).encode())
    approved = _approved_restaurants().values_list('id', flat=True)
    for m in tbl_menu.objects.filter(restaurant_id__in=approved).order_by('id').values_list(
            'id', 'foodcategory', 'description', 'price', 'restaurant_id'):
        h.update(repr(m).encode())
    folder = config.data_dir()
    if folder.exists():
        for path in sorted(folder.iterdir()):
            if path.is_file():
                stat = path.stat()
                h.update(f'{path.name}|{stat.st_size}|{stat.st_mtime_ns}'.encode())
    return h.hexdigest()


def saved_fingerprint():
    path = config.vectorstore_dir() / FINGERPRINT_FILE
    try:
        return json.loads(path.read_text())['fingerprint']
    except (OSError, ValueError, KeyError):
        return None


def index_is_stale():
    if not (config.vectorstore_dir() / 'index.faiss').exists():
        return True
    return saved_fingerprint() != current_fingerprint()


# -----------------------------
# Split documents
# -----------------------------

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=['\n\n', '\n', '. ', ' ', ''],
    )
    return text_splitter.split_documents(documents)


# -----------------------------
# Create vector database
# -----------------------------

def create_vectorstore(verbose=False):
    """Build and save the FAISS index. Returns a short summary dict."""
    from langchain_community.vectorstores import FAISS

    with _build_lock:
        fingerprint = current_fingerprint()
        file_docs = load_file_documents()
        db_docs = load_database_documents()
        documents = file_docs + db_docs
        if not documents:
            documents = [Document(
                page_content='No restaurants or help documents have been added yet.',
                metadata={'source': 'System'},
            )]

        chunks = split_documents(documents)
        if verbose:
            print(f'Files: {len(file_docs)} document(s) / pages')
            print(f'Database: {len(db_docs)} restaurant and menu entries')
            print(f'Total chunks: {len(chunks)}')
            print('Creating embeddings (the first run downloads the model)...')

        vectorstore = FAISS.from_documents(chunks, config.get_embeddings())

        folder = config.vectorstore_dir()
        folder.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(folder))
        (folder / FINGERPRINT_FILE).write_text(json.dumps({'fingerprint': fingerprint}))

        from . import retrieval
        retrieval.reset_cache()

        return {'files': len(file_docs), 'database': len(db_docs), 'chunks': len(chunks)}
