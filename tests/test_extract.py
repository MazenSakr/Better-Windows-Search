import zipfile

import pytest
from conftest import write

from bws import extract


def test_chunks_respect_size_and_cover_text():
    paras = [f"Paragraph {i} " + "word " * 80 for i in range(20)]
    chunks = extract.chunk_text("\n\n".join(paras))
    assert len(chunks) > 3
    assert all(len(c.text) <= extract.CHUNK_CHARS + 2 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"Paragraph {i} " in joined for i in range(20))


def test_one_huge_line_is_split():
    chunks = extract.chunk_text("x" * 5000 + " tail words here to keep")
    assert len(chunks) >= 3
    assert max(len(c.text) for c in chunks) <= extract.CHUNK_CHARS


def test_noise_is_dropped():
    assert extract.chunk_text("   \n\n -- \n") == []


def test_decode_variants():
    assert extract.decode_bytes("héllo".encode("utf-8")) == "héllo"
    assert extract.decode_bytes(b"\xff\xfe" + "héllo".encode("utf-16-le")) == "héllo"
    assert extract.decode_bytes("plain text here".encode("utf-16-le")) == "plain text here"
    assert extract.decode_bytes("caf\xe9".encode("cp1252")) == "café"
    assert extract.decode_bytes(b"\x00\x01\x02\x03binary\x00\x00\x07" * 50) is None


def test_binary_file_raises(tmp_path):
    p = write(tmp_path / "blob.txt", bytes(range(256)) * 20)
    with pytest.raises(extract.NoText):
        extract.extract_chunks(str(p), "txt")


def test_html(tmp_path):
    p = write(
        tmp_path / "page.html",
        "<html><head><style>p{color:red}</style><script>var hidden=1</script></head>"
        "<body><h1>Sourdough starter</h1><p>Feed it flour &amp; water daily.</p></body></html>",
    )
    text = " ".join(c.text for c in extract.extract_chunks(str(p), "html"))
    assert "Sourdough starter" in text and "flour & water" in text
    assert "hidden" not in text and "color" not in text


def test_docx(tmp_path):
    p = tmp_path / "letter.docx"
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        "<w:p><w:r><w:t>Dear landlord,</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>the boiler has </w:t></w:r><w:r><w:t>stopped working again.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("word/document.xml", xml)
    chunks = extract.extract_chunks(str(p), "docx")
    assert "Dear landlord," in chunks[0].text
    assert "the boiler has stopped working again." in chunks[0].text


def test_pptx_keeps_slide_numbers(tmp_path):
    p = tmp_path / "deck.pptx"
    ns = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("ppt/slides/slide2.xml", f"<s {ns}><a:p><a:t>Quarterly revenue grew strongly</a:t></a:p></s>")
        z.writestr("ppt/slides/slide1.xml", f"<s {ns}><a:p><a:t>Welcome to the annual review</a:t></a:p></s>")
    chunks = extract.extract_chunks(str(p), "pptx")
    assert [(c.page, c.text) for c in chunks] == [
        (1, "Welcome to the annual review"),
        (2, "Quarterly revenue grew strongly"),
    ]


def test_notebook(tmp_path):
    p = write(tmp_path / "nb.ipynb", '{"cells":[{"source":["import pandas as pd\\n","df = pd.read_csv(path)"]}]}')
    assert "pd.read_csv" in extract.extract_chunks(str(p), "ipynb")[0].text


def test_csv_reads_only_the_head(tmp_path):
    p = write(tmp_path / "big.csv", "name,amount\n" + "widget,12\n" * 100_000)
    chunks = extract.extract_chunks(str(p), "csv")
    assert sum(len(c.text) for c in chunks) < extract.DATA_HEAD_BYTES * 1.3
