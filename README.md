# VectorForge

### AI-Powered Hybrid Image Search Engine

VectorForge is a multimodal image retrieval system combining
a custom C++ vector database, deep learning, semantic query
understanding, and multi-source image retrieval.

It enables users to search image collections using natural
language descriptions or reference images.

## Key Features

- Semantic text-to-image and image-to-image search
- Custom C++ HNSW vector database
- 512-dimensional CLIP embeddings
- BLIP-based relevance verification
- Scene graph-based relationship reasoning
- Intelligent spelling and query correction
- Local-first hybrid image retrieval
- Openverse, Wikimedia and Flickr integration
- Automatic image indexing
- Duplicate detection and result grouping
- External image downloading and local collection import
- Persistent caching and concurrent downloads
- Interactive Streamlit interface

## System Architecture

    User Query
        |
        v
    Intelligent Query Understanding
        |
        v
    CLIP Embedding Generation
        |
        v
    C++ HNSW Vector Database
        |
        v
    Hybrid Relevance Verification
        |
        v
    Local Search Results
        |
        v
    External Retrieval (if required)
        |
        v
    CLIP + BLIP Verification
        |
        v
    Duplicate Filtering
        |
        v
    Combined Search Results

## Technology Stack

| Component | Technology |
|---|---|
| Languages | C++, Python |
| Vector Database | VectorForge C++ Engine |
| ANN Algorithm | HNSW |
| Semantic Embeddings | OpenCLIP ViT-B-32 |
| Relevance Verification | BLIP |
| Deep Learning | PyTorch, Transformers |
| Query Understanding | spaCy, NLTK, SymSpell |
| Image Processing | OpenCV, Pillow |
| Caching | SQLite, NumPy |
| User Interface | Streamlit |
| Build System | CMake |

## Performance Benchmarks

| Metric | Result |
|---|---|
| Indexed development images | 1,737 |
| Embedding dimensions | 512 |
| BLIP relevance inference speedup | 6.49x |
| BLIP benchmark score agreement | 72/72 |
| Download scheduling speedup | 2.50x |
| Precomputed visual features | 1,737 images |

Measurements were obtained from controlled CPU-based
development benchmarks.

The BLIP speedup measures relevance inference rather than
complete search latency. External retrieval performance
depends on network conditions and provider availability.

## Engineering Contributions

- Native C++ vector indexing
- Approximate nearest-neighbor search
- Persistent storage and write-ahead logging
- Python bindings for the native database
- Hybrid semantic and visual relevance scoring
- Scene graph evidence integration
- Visual feature precomputation
- Concurrent external image retrieval
- HTTP connection reuse
- Persistent image and relevance caching

## Development Environment

- Ubuntu / WSL2
- Python 3.14.4
- CMake and C++ build tools
- CPU-based PyTorch inference

## Installation

Clone the repository:

    git clone https://github.com/quantum-trace/Vector-Forge.git
    cd Vector-Forge

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements-cpu.txt
    python -m pip install -r requirements.txt
    python -m spacy download en_core_web_sm

Build the native library:

    python -c "from build_vectorforge import ensure_vectorforge_built; print(ensure_vectorforge_built())"

## Running the Application

After preparing the required models, datasets, generated
query resources and local image index:

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

## Performance Optimizations

Optional optimization flags:

- VF_FAST_BLIP=1
- VF_FAST_DOWNLOAD=1
- VF_HTTP_REUSE=1
- VF_EXTERNAL_CACHE=1

Fast BLIP inference requires precomputed visual features
for maximum benefit.

## Datasets and External Sources

- COCO
- Visual Genome
- Openverse
- Wikimedia Commons
- Flickr

Third-party images, annotations and pretrained models
remain subject to their respective licenses.

Downloaded datasets, model weights, personal images,
generated indexes and runtime caches are excluded from
the release snapshot.

The complete fresh-install resource preparation workflow
is pending validation.

## Real-World Applications

- Enterprise digital asset management
- E-commerce product image retrieval
- Media and photography collections
- Educational and research image archives
- Personal image collection management

## Current Limitations

- CPU inference may increase fresh search latency.
- External retrieval depends on provider availability.
- Scene graph reasoning depends on annotation coverage.
- Complex visual relationships may not always be resolved.
- Insufficient relevant images may reduce result counts.

## Future Scope

- GPU-accelerated inference
- Larger image collections
- Persistent external embedding caching
- Additional external image providers
- Further retrieval accuracy improvements

## Project Status

Version 1.0 - Functional academic project.
