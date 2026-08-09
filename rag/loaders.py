from pathlib import Path


def load_path(path: str) -> list[dict]:
    target = Path(path)
    if target.is_dir():
        return load_folder(target)
    return [load_file(target)]


def load_folder(folder: Path) -> list[dict]:
    documents = []
    for file in sorted(folder.rglob("*")):
        if file.suffix.lower() in {".pdf", ".txt", ".md"}:
            try:
                documents.append(load_file(file))
            except Exception as error:
                print(f"skipped {file.name}: {error}")
    return documents


def load_file(file: Path) -> dict:
    suffix = file.suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf(file)
    else:
        text = file.read_text(encoding="utf-8", errors="ignore")
    return {"id": file.stem, "text": text, "metadata": {"source": str(file)}}


def _read_pdf(file: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(file))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)
