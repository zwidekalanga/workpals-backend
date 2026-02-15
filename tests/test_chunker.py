from app.services.scoring.chunker import chunk_text


class TestChunkText:
    def test_empty_text(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_short_text_single_chunk(self):
        text = "This is a short document."
        chunks = chunk_text(text, max_tokens=300)

        assert len(chunks) == 1
        assert chunks[0] == text

    def test_splits_long_text(self):
        words = ["word"] * 600
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=300, overlap=50)

        assert len(chunks) >= 2
        # Each chunk should be at most max_tokens words
        for chunk in chunks:
            assert len(chunk.split()) <= 300

    def test_overlap_between_chunks(self):
        words = [f"w{i}" for i in range(600)]
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=300, overlap=50)

        assert len(chunks) >= 2

        # Check overlap: end of first chunk should overlap with start of second
        first_words = set(chunks[0].split()[-50:])
        second_words = set(chunks[1].split()[:50])
        overlap = first_words & second_words
        assert len(overlap) == 50

    def test_exact_boundary(self):
        words = ["word"] * 300
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=300)

        assert len(chunks) == 1

    def test_one_over_boundary(self):
        words = ["word"] * 301
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=300, overlap=50)

        assert len(chunks) == 2

    def test_all_text_covered(self):
        words = [f"w{i}" for i in range(500)]
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=200, overlap=30)

        # All original words should appear in at least one chunk
        all_chunk_words = set()
        for chunk in chunks:
            all_chunk_words.update(chunk.split())

        assert all_chunk_words == set(words)

    def test_custom_parameters(self):
        words = ["word"] * 100
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=30, overlap=10)

        assert len(chunks) >= 3
        for chunk in chunks:
            assert len(chunk.split()) <= 30
