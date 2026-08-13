from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
import pypdf
import argparse
import hashlib
import os
import re
from config import Config

cfg = Config()

def clean_text(text):
    text = text.replace("\x00", " ")
    # Collapse whitespace inside each line but keep newlines: the splitter's
    # separators are ["\n\n", "\n", " ", ""], so flattening them would force
    # every split onto a space and break chunks mid-sentence.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

PAGE_SEPARATOR = "\n\n"

# ". " ranks above "\n" because pdf extraction breaks every visual line,
# so splitting on "\n" alone lands mid-sentence.
SPLIT_SEPARATORS = ["\n\n", ". ", "\n", " ", ""]


def load_pdf_documents(folder_path):
    filenames = [
        f.name for f in os.scandir(folder_path)
        if f.is_file() and f.name.lower().endswith(".pdf")
    ]

    documents = []

    for filename in sorted(filenames):
        path = os.path.join(folder_path, filename)

        try:
            reader = pypdf.PdfReader(path, strict=False)
        except Exception as e:
            print(f"Error opening {filename}: {e}")
            continue

        # One Document per PDF, not per page, so chunks can span page breaks.
        # page_spans maps a character offset back to its page for citations.
        pages = []
        page_spans = []
        offset = 0

        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if not text:
                    continue

                text = clean_text(text)
                if len(text) < 20:
                    continue

                pages.append(text)
                page_spans.append((offset, i + 1))
                offset += len(text) + len(PAGE_SEPARATOR)

            except Exception as e:
                print(f"Error reading {filename}, page {i + 1}: {e}")
                continue

        if not pages:
            print(f"No extractable text in {filename}")
            continue

        documents.append(
            Document(
                page_content=PAGE_SEPARATOR.join(pages),
                metadata={"source": filename, "page_spans": page_spans},
            )
        )

    return documents


def page_for_offset(page_spans, offset):
    page = page_spans[0][1]
    for start, page_number in page_spans:
        if start > offset:
            break
        page = page_number
    return page


def chunk_ids(chunks):
    # Content-derived ids make re-ingesting an upsert instead of a duplicate.
    return [
        hashlib.sha256(
            f"{c.metadata['source']}:{c.metadata['page_number']}:{c.page_content}".encode()
        ).hexdigest()
        for c in chunks
    ]


def assign_page_numbers(chunks):
    for chunk in chunks:
        page_spans = chunk.metadata.pop("page_spans")
        start_index = chunk.metadata.pop("start_index")
        chunk.metadata["page_number"] = page_for_offset(page_spans, start_index)
    return chunks


def ingest_pdf_documents(documents,
                         chunk_size = cfg.chunk_size,
                         chunk_overlap = cfg.chunk_overlap,
                         embed_model = cfg.embed_model,
                         ollama_url = cfg.ollama_url,
                         chroma_directory = cfg.chroma_dir,
                         collection_configuration = cfg.collection_configuration):

    text_splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size,
                                                   chunk_overlap = chunk_overlap,
                                                   add_start_index = True,
                                                   separators = SPLIT_SEPARATORS,
                                                   keep_separator = "end")

    chunks = assign_page_numbers(text_splitter.split_documents(documents))

    embeddings = OllamaEmbeddings(model = embed_model,
                                  base_url = ollama_url)

    Chroma.from_documents(documents = chunks,
                          embedding = embeddings,
                          ids = chunk_ids(chunks),
                          persist_directory = str(chroma_directory),
                          collection_name = cfg.collection_name,
                          collection_configuration = collection_configuration)

    print(f"Stored {len(chunks)} chunks in ChromaDB")


class BatchedOllamaEmbeddings(OllamaEmbeddings):
    """SemanticChunker embeds a whole document's sentences in one call, and PDF
    tables can produce single entries long enough to overrun the embedding
    model's context. Ollama answers both with EOF, so cap size and length."""

    batch_size: int = 128
    max_text_chars: int = 2000

    def embed_documents(self, texts):
        texts = [text[:self.max_text_chars] for text in texts]
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(super().embed_documents(texts[i:i + self.batch_size]))
        return vectors


def ingest_pdf_documents_semantic(documents,
                         embed_model = cfg.embed_model,
                         ollama_url = cfg.ollama_url,
                         chroma_directory = cfg.chroma_dir,
                         collection_configuration = cfg.collection_configuration,
                         breakpoint_percentile = 60,
                         min_chunk_size = 250):

    embeddings = BatchedOllamaEmbeddings(model = embed_model,
                                         base_url = ollama_url)

    # The default 95th-percentile breakpoint leaves one chunk holding ~80% of a
    # paper and the rest a few characters long; 60 + a floor keeps them usable.
    text_splitter = SemanticChunker(embeddings = embeddings,
                                    add_start_index = True,
                                    breakpoint_threshold_type = "percentile",
                                    breakpoint_threshold_amount = breakpoint_percentile,
                                    min_chunk_size = min_chunk_size)

    chunks = assign_page_numbers(text_splitter.split_documents(documents))

    Chroma.from_documents(documents = chunks,
                          embedding = embeddings,
                          ids = chunk_ids(chunks),
                          persist_directory = str(chroma_directory),
                          collection_name = cfg.collection_name,
                          collection_configuration = collection_configuration)

    print(f"Stored {len(chunks)} semantic chunks in ChromaDB")
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest data/pdf into a Chroma index.")
    parser.add_argument("--splitter", default="recursive", choices=["recursive", "semantic"])
    parser.add_argument("--chunk-size", type=int, default=cfg.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=cfg.chunk_overlap)
    parser.add_argument("--chroma-dir", default=str(cfg.chroma_dir))
    args = parser.parse_args()

    documents = load_pdf_documents(str(cfg.pdf_dir))

    if args.splitter == "semantic":
        print(f"splitter=semantic -> {args.chroma_dir}")
        ingest_pdf_documents_semantic(documents, chroma_directory=args.chroma_dir)
    else:
        print(f"chunk_size={args.chunk_size} chunk_overlap={args.chunk_overlap} -> {args.chroma_dir}")
        ingest_pdf_documents(documents,
                             chunk_size=args.chunk_size,
                             chunk_overlap=args.chunk_overlap,
                             chroma_directory=args.chroma_dir)