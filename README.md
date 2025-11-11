# Word Embedding Playground

A simple interactive tool to explore word vector arithmetic using pre-trained GloVe embeddings.

## Features

- 🔤 **Interactive word arithmetic**: Enter formulas like `king - man + woman`
- 📊 **Visual similarity scores**: See top results with cosine similarity percentages
- 🎯 **Pre-loaded examples**: Quick-start with common word arithmetic patterns
- 💡 **Educational**: Learn how word embeddings capture semantic relationships

## Quick Start

### Prerequisites

- Python 3.11 or higher
- [uv](https://github.com/astral-sh/uv) package manager

### Installation & Running

1. Clone or download this repository

2. Install dependencies and run the app:

```bash
# Install dependencies
uv pip install -e .

# Run the Streamlit app
uv run streamlit run word_embeddings.py
```

Alternatively, use a single command:

```bash
uv run --with streamlit --with gensim --with numpy streamlit run word_embeddings.py
```

3. The app will open in your browser at `http://localhost:8501`

**Note**: On first run, the app will download the GloVe embeddings (~66MB). This is cached for future use.

## Usage

### Try the Examples

Click any of the pre-loaded example buttons:
- `king - man + woman` → queen
- `paris - france + germany` → berlin
- `walking - walk + swim` → swimming

### Create Your Own Formulas

Enter a word arithmetic formula in the text box:

```
word1 + word2 - word3
```

**Tips**:
- Use lowercase words
- Use common, simple words (they're more likely to be in the vocabulary)
- Experiment with different combinations!

### Understanding Results

Results show:
- **Rank**: Position in similarity ranking
- **Word**: The most similar word to your computed vector
- **Similarity Score**: Cosine similarity percentage (higher = more similar)
- **Visual Bar**: Quick visual representation of similarity

## How It Works

### Word Embeddings

This playground uses **GloVe** (Global Vectors for Word Representation), which represents words as vectors in a 50-dimensional space. Words with similar meanings have vectors pointing in similar directions.

### Vector Arithmetic

The magic of word embeddings is that semantic relationships are preserved in vector space:

```
vector(king) - vector(man) + vector(woman) ≈ vector(queen)
```

This works because:
- `king - man` captures "royalty" without gender
- Adding `woman` reintroduces gender
- The result is closest to `queen`

### Similarity Calculation

We use **cosine similarity** to find the most similar words:
- Score of 1.0 = identical vectors
- Score of 0.5-1.0 = highly similar
- Score near 0 = unrelated

## Technical Details

- **Model**: GloVe Wiki-Gigaword-50
- **Dimensions**: 50
- **Vocabulary**: ~400,000 words
- **Training Data**: Wikipedia + Gigaword corpus
- **Library**: gensim for word embeddings

## Troubleshooting

### "Word not in vocabulary" error

Try:
- Use simpler, more common words
- Use lowercase
- Avoid proper nouns (unless very common)
- Try singular instead of plural forms

### Slow first run

The first time you run the app, it downloads the embedding model (~66MB). Subsequent runs will be much faster as the model is cached.

## Examples to Try

Here are some interesting word arithmetic patterns:

**Gender relationships**:
- `king - man + woman` → queen
- `uncle - man + woman` → aunt
- `brother - boy + girl` → sister

**Geography**:
- `paris - france + germany` → berlin
- `tokyo - japan + china` → beijing

**Grammar/Tense**:
- `walking - walk + swim` → swimming
- `ran - run + walk` → walked

**Comparatives**:
- `bigger - big + small` → smaller
- `best - good + bad` → worst

**Concepts**:
- `rich - money + health` → healthy
- `hot - fire + ice` → cold

## License

MIT License - feel free to use and modify!
