#!/usr/bin/env python3
"""
Word Embedding Playground
A simple interactive tool to explore word vector arithmetic using pre-trained embeddings.
"""

import streamlit as st
import gensim.downloader as api
from gensim.models import KeyedVectors
import numpy as np


@st.cache_resource
def load_model():
    """Load pre-trained GloVe embeddings (cached to avoid reloading)."""
    with st.spinner("Loading word embeddings (first run may take a minute)..."):
        # Using glove-wiki-gigaword-50 (66MB) - smaller and faster
        # Alternative: glove-wiki-gigaword-100 for better quality
        model = api.load("glove-wiki-gigaword-50")
    return model


def parse_word_arithmetic(formula: str) -> tuple[list[str], list[str]]:
    """
    Parse a word arithmetic formula like "king - man + woman"

    Returns:
        tuple: (positive_words, negative_words)
    """
    formula = formula.strip().lower()
    positive_words = []
    negative_words = []

    # Split by + and - while keeping track of operations
    parts = formula.replace('+', ' + ').replace('-', ' - ').split()

    current_sign = '+'
    for part in parts:
        part = part.strip()
        if part == '+':
            current_sign = '+'
        elif part == '-':
            current_sign = '-'
        elif part:  # actual word
            if current_sign == '+':
                positive_words.append(part)
            else:
                negative_words.append(part)

    return positive_words, negative_words


def perform_word_arithmetic(model: KeyedVectors, positive: list[str],
                           negative: list[str], topn: int = 10) -> list[tuple[str, float]]:
    """
    Perform word arithmetic and return top similar words.

    Args:
        model: Loaded word embeddings model
        positive: List of words to add
        negative: List of words to subtract
        topn: Number of results to return

    Returns:
        List of (word, similarity_score) tuples
    """
    # Check if all words exist in vocabulary
    missing_words = []
    for word in positive + negative:
        if word not in model:
            missing_words.append(word)

    if missing_words:
        raise ValueError(f"Words not in vocabulary: {', '.join(missing_words)}")

    # Perform the arithmetic
    results = model.most_similar(positive=positive, negative=negative, topn=topn)
    return results


def main():
    st.set_page_config(
        page_title="Word Embedding Playground",
        page_icon="🔤",
        layout="centered"
    )

    st.title("🔤 Word Embedding Playground")
    st.markdown("""
    Explore word vector arithmetic using pre-trained GloVe embeddings.

    Enter a formula like `king - man + woman` to see which words are most similar
    to the resulting vector.
    """)

    # Load model
    try:
        model = load_model()
        vocab_size = len(model)
        st.success(f"✓ Model loaded ({vocab_size:,} words in vocabulary)")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return

    # Pre-loaded examples
    st.subheader("📝 Try these examples:")
    examples = [
        "king - man + woman",
        "paris - france + germany",
        "walking - walk + swim",
        "bigger - big + small",
        "uncle - man + woman",
    ]

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button(examples[0]):
            st.session_state.formula = examples[0]
        if st.button(examples[3]):
            st.session_state.formula = examples[3]
    with col2:
        if st.button(examples[1]):
            st.session_state.formula = examples[1]
        if st.button(examples[4]):
            st.session_state.formula = examples[4]
    with col3:
        if st.button(examples[2]):
            st.session_state.formula = examples[2]

    st.markdown("---")

    # Input formula
    default_formula = st.session_state.get('formula', 'king - man + woman')
    formula = st.text_input(
        "Enter word arithmetic formula:",
        value=default_formula,
        placeholder="e.g., king - man + woman"
    )

    # Number of results slider
    topn = st.slider("Number of results to show:", min_value=5, max_value=20, value=10)

    if st.button("Calculate", type="primary") or formula:
        if not formula.strip():
            st.warning("Please enter a formula")
            return

        try:
            # Parse the formula
            positive_words, negative_words = parse_word_arithmetic(formula)

            if not positive_words:
                st.warning("Formula must contain at least one word to add (+)")
                return

            # Display what we're computing
            st.subheader("🧮 Computing:")
            formula_display = " + ".join(positive_words)
            if negative_words:
                formula_display += " - " + " - ".join(negative_words)
            st.code(formula_display, language=None)

            # Perform arithmetic
            with st.spinner("Calculating..."):
                results = perform_word_arithmetic(model, positive_words, negative_words, topn)

            # Display results
            st.subheader(f"🎯 Top {topn} Results:")

            # Create a nice table
            for i, (word, score) in enumerate(results, 1):
                col1, col2, col3 = st.columns([1, 4, 2])
                with col1:
                    st.markdown(f"**#{i}**")
                with col2:
                    st.markdown(f"**{word}**")
                with col3:
                    # Show similarity as percentage and bar
                    similarity_pct = score * 100
                    st.markdown(f"`{similarity_pct:.1f}%`")

                # Progress bar for visual representation
                st.progress(float(score))

            # Additional info
            with st.expander("ℹ️ About similarity scores"):
                st.markdown("""
                Similarity scores are calculated using **cosine similarity** between word vectors.

                - **1.0**: Identical vectors (100% similar)
                - **0.5-1.0**: Highly similar
                - **0.0-0.5**: Somewhat similar
                - **< 0.0**: Dissimilar (vectors point in opposite directions)

                Higher scores indicate the result word is more semantically similar to the
                computed vector from your formula.
                """)

        except ValueError as e:
            st.error(f"❌ {str(e)}")
            st.info("💡 Try using simpler, more common words. All words should be lowercase.")
        except Exception as e:
            st.error(f"An error occurred: {e}")

    # Footer with info
    st.markdown("---")
    with st.expander("📚 How does this work?"):
        st.markdown("""
        ### Word Embeddings

        This playground uses **GloVe** (Global Vectors for Word Representation) embeddings,
        which represent words as dense vectors in a high-dimensional space.

        ### Vector Arithmetic

        Words with similar meanings have vectors that point in similar directions.
        This allows us to perform arithmetic operations:

        - `king - man + woman ≈ queen`
        - `paris - france + germany ≈ berlin`

        We calculate the resulting vector and find words with the most similar vectors
        using cosine similarity.

        ### Model Details

        - **Model**: GloVe Wiki-Gigaword-50
        - **Dimensions**: 50
        - **Vocabulary**: ~400,000 words
        - **Trained on**: Wikipedia + Gigaword corpus
        """)


if __name__ == "__main__":
    main()
