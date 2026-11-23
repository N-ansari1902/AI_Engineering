import os
import warnings

# 1. Silence all Python and HuggingFace warnings BEFORE importing libraries
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

text = """The man who did the crime was John. Nobody in the village trusted him, but he had disappeared three days before the murder. The detective immediately realized that finding John was the top priority.

The next morning, the detective returned to the house. Behind a loose brick, he discovered a photograph of John standing beside the victim. Meanwhile, across town, the local bakery was preparing its famous sourdough bread for the morning rush."""


# ==========================================
# 1. FIXED SIZE CHUNKING
# ==========================================
fixed = CharacterTextSplitter(
    separator="",
    chunk_size=100,
    chunk_overlap=0
)

print("\n========== 1. FIXED SIZE ==========")
for i, chunk in enumerate(fixed.split_text(text), 1):
    print(f"Chunk {i}: {chunk}")


# ==========================================
# 2. PARAGRAPH CHUNKING
# ==========================================
paragraph = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=100,
    chunk_overlap=0
)

print("\n========== 2. PARAGRAPH ==========")
for i, chunk in enumerate(paragraph.split_text(text), 1):
    print(f"Chunk {i}: {chunk}")


# ==========================================
# 3. RECURSIVE CHUNKING WITH OVERLAP
# ==========================================
recursive = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=25
)

print("\n========== 3. RECURSIVE + OVERLAP ==========")
for i, chunk in enumerate(recursive.split_text(text), 1):
    print(f"Chunk {i}: {chunk}")


# ==========================================
# 4. SEMANTIC CHUNKING
# ==========================================
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
semantic = SemanticChunker(embeddings)

print("\n========== 4. SEMANTIC ==========")
for i, chunk in enumerate(semantic.split_text(text), 1):
    print(f"Chunk {i}: {chunk}")
