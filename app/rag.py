import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import fitz
import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_PDF_DIR = os.getenv("PDF_DIR", "data/pdfs")
DEFAULT_CONFIG_PATH = os.getenv("PDF_CONFIG_PATH", "data/pdf_config.json")
DEFAULT_INDEX_DIR = os.getenv("INDEX_DIR", "data")
DEFAULT_INDEX_PATH = os.getenv("INDEX_PATH", "data/index.npz")
DEFAULT_DOCS_PATH = os.getenv("DOCS_PATH", "data/docs.json")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
DEFAULT_EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
DEFAULT_EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))


@dataclass
class SourceChunk:
    text: str
    source: str
    subject: str
    page: int


def _load_config(config_path: str) -> Dict[str, Dict[str, object]]:
    with open(config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _slugify(value: str) -> str:
    return (
        value.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("-", "_")
    )


def _index_paths(exam: str, index_dir: str, subject: Optional[str] = None) -> Tuple[str, str]:
    exam_slug = _slugify(exam)
    if subject:
        subject_slug = _slugify(subject)
        slug = f"{exam_slug}__{subject_slug}"
    else:
        slug = exam_slug
    return (
        os.path.join(index_dir, f"index_{slug}.npz"),
        os.path.join(index_dir, f"docs_{slug}.json"),
    )


def _question_count(text: str) -> int:
    import re

    pattern = re.compile(r"^\s*(\d{1,3})\s*[\.)]", re.MULTILINE)
    matches = pattern.findall(text)
    if not matches:
        return 0
    unique_numbers = set(matches)
    return len(unique_numbers)


def _extract_pages(pdf_path: str, page_indices: List[int]) -> List[SourceChunk]:
    doc = fitz.open(pdf_path)
    chunks: List[SourceChunk] = []
    for page_index in page_indices:
        if page_index < 0 or page_index >= doc.page_count:
            continue
        page = doc.load_page(page_index)
        text = page.get_text("text").strip()
        if not text:
            continue
        chunks.append(
            SourceChunk(
                text=text,
                source=os.path.basename(pdf_path),
                subject="",
                page=page_index + 1,
            )
        )
    doc.close()
    return chunks


def build_index(
    pdf_dir: str = DEFAULT_PDF_DIR,
    config_path: str = DEFAULT_CONFIG_PATH,
    index_dir: str = DEFAULT_INDEX_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_device: str = DEFAULT_EMBED_DEVICE,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
) -> Dict[str, object]:
    config_data = _load_config(config_path)
    chunks_by_exam_subject: Dict[Tuple[str, str], List[SourceChunk]] = {}

    for pdf_name, config in config_data.items():
        pdf_path = os.path.join(pdf_dir, pdf_name)
        if not os.path.exists(pdf_path):
            continue
        exam = str(config.get("exam", "default"))
        doc = fitz.open(pdf_path)
        total_pages = doc.page_count
        doc.close()

        ignore_first = int(config.get("ignore_first", 0))
        ignore_last = int(config.get("ignore_last", 0))
        skip_last_pages = [int(x) for x in config.get("skip_last_pages", [])]

        start_index = ignore_first
        end_index = total_pages - ignore_last - 1
        candidate_pages = list(range(start_index, max(start_index, end_index + 1)))

        excluded = set()
        for offset in skip_last_pages:
            page_index = total_pages - offset
            if 0 <= page_index < total_pages:
                excluded.add(page_index)

        page_indices = [idx for idx in candidate_pages if idx not in excluded]
        chunks = _extract_pages(pdf_path, page_indices)
        if not chunks:
            continue

        subjects = config.get("subjects", [])
        answer_key_start = config.get("answer_key_start")
        if answer_key_start:
            for page_num in range(int(answer_key_start), total_pages + 1):
                excluded.add(page_num - 1)
        if subjects:
            question_targets = [int(item.get("questions", 0)) for item in subjects]
            subject_names = [item.get("name", "") for item in subjects]
            subject_indexed = [bool(item.get("index", True)) for item in subjects]
            subject_starts = [item.get("start") for item in subjects]

            if all(isinstance(x, int) for x in subject_starts):
                ranges: List[Tuple[int, int, str, bool]] = []
                for idx, start_page in enumerate(subject_starts):
                    start_idx = int(start_page) - 1
                    if idx + 1 < len(subject_starts):
                        end_idx = int(subject_starts[idx + 1]) - 2
                    else:
                        end_idx = max(page_indices) if page_indices else start_idx
                    ranges.append((start_idx, end_idx, subject_names[idx], subject_indexed[idx]))

                for chunk in chunks:
                    for start_idx, end_idx, name, include in ranges:
                        if start_idx <= (chunk.page - 1) <= end_idx:
                            chunk.subject = name
                            if include:
                                chunks_by_exam_subject.setdefault((exam, name), []).append(chunk)
                            break
                continue

            counts_per_page = [_question_count(chunk.text) for chunk in chunks]
            total_detected = sum(counts_per_page)

            if total_detected == 0:
                total_questions = sum(question_targets) or len(chunks)
                proportions = [q / total_questions for q in question_targets]
                pages_per_subject = [max(1, round(p * len(chunks))) for p in proportions]
                while sum(pages_per_subject) > len(chunks):
                    pages_per_subject[-1] -= 1
                while sum(pages_per_subject) < len(chunks):
                    pages_per_subject[-1] += 1

                cursor = 0
                for name, count in zip(subject_names, pages_per_subject):
                    for chunk in chunks[cursor : cursor + count]:
                        chunk.subject = name
                    cursor += count
            else:
                subject_idx = 0
                current_count = 0
                for idx, chunk in enumerate(chunks):
                    if subject_idx >= len(subject_names):
                        chunk.subject = subject_names[-1]
                        continue
                    chunk.subject = subject_names[subject_idx]
                    current_count += counts_per_page[idx]
                    if current_count >= question_targets[subject_idx]:
                        subject_idx += 1
                        current_count = 0

            for chunk in chunks:
                try:
                    idx = subject_names.index(chunk.subject)
                except ValueError:
                    idx = -1
                if idx == -1 or subject_indexed[idx]:
                    chunks_by_exam_subject.setdefault((exam, chunk.subject), []).append(chunk)
        else:
            for chunk in chunks:
                chunks_by_exam_subject.setdefault((exam, chunk.subject), []).append(chunk)

    if not chunks_by_exam_subject:
        return {"total": 0, "per_exam": {}}

    model = SentenceTransformer(embed_model, device=embed_device)
    os.makedirs(index_dir, exist_ok=True)

    total_count = 0
    per_exam: Dict[str, int] = {}
    per_exam_subject: Dict[str, Dict[str, int]] = {}

    for (exam, subject), chunks in chunks_by_exam_subject.items():
        if not chunks:
            continue
        embeddings = model.encode(
            [chunk.text for chunk in chunks],
            show_progress_bar=True,
            batch_size=embed_batch_size,
        )
        embeddings = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        embeddings = embeddings / norms

        docs = [
            {
                "text": chunk.text,
                "source": chunk.source,
                "subject": chunk.subject,
                "page": chunk.page,
                "exam": exam,
            }
            for chunk in chunks
        ]

        index_path, docs_path = _index_paths(exam, index_dir, subject)
        np.savez_compressed(index_path, embeddings=embeddings)
        with open(docs_path, "w", encoding="utf-8") as handle:
            json.dump(docs, handle, ensure_ascii=False)

        per_exam[exam] = per_exam.get(exam, 0) + len(chunks)
        per_exam_subject.setdefault(exam, {})[subject or ""] = len(chunks)
        total_count += len(chunks)

    return {"total": total_count, "per_exam": per_exam, "per_exam_subject": per_exam_subject}


def query_index(
    query: str,
    exam: Optional[str] = None,
    subject: Optional[str] = None,
    top_k: int = 4,
    index_dir: str = DEFAULT_INDEX_DIR,
    index_path: str = DEFAULT_INDEX_PATH,
    docs_path: str = DEFAULT_DOCS_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_device: str = DEFAULT_EMBED_DEVICE,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
) -> Tuple[str, List[Dict[str, str]]]:
    def load_index(path_index: str, path_docs: str) -> Tuple[np.ndarray, List[Dict[str, object]]]:
        data = np.load(path_index)
        embeddings_local = data["embeddings"]
        with open(path_docs, "r", encoding="utf-8") as handle:
            docs_local = json.load(handle)
        return embeddings_local, docs_local

    def filter_docs(
        embeddings_local: np.ndarray,
        docs_local: List[Dict[str, object]],
    ) -> Tuple[np.ndarray, List[Dict[str, object]]]:
        if not subject:
            return embeddings_local, docs_local
        filtered = [
            (idx, doc)
            for idx, doc in enumerate(docs_local)
            if doc.get("subject", "").lower() == subject.lower()
        ]
        if not filtered:
            return np.array([]), []
        indices = [idx for idx, _ in filtered]
        docs_filtered = [doc for _, doc in filtered]
        return embeddings_local[indices], docs_filtered

    model = SentenceTransformer(embed_model, device=embed_device)
    query_embedding = model.encode([query], batch_size=embed_batch_size)[0]
    query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)

    candidates: List[Tuple[float, Dict[str, object]]] = []

    if exam and subject:
        path_index, path_docs = _index_paths(exam, index_dir, subject)
        if not os.path.exists(path_index) or not os.path.exists(path_docs):
            return "", []
        embeddings_local, docs_local = load_index(path_index, path_docs)
        embeddings_local, docs_local = filter_docs(embeddings_local, docs_local)
        if embeddings_local.size == 0:
            return "", []
        scores = embeddings_local @ query_embedding
        top_indices = np.argsort(scores)[-top_k:][::-1]
        for idx in top_indices:
            candidates.append((float(scores[idx]), docs_local[idx]))
    elif exam:
        exam_slug = _slugify(exam)
        index_files = [
            f
            for f in os.listdir(index_dir)
            if f.startswith(f"index_{exam_slug}__") and f.endswith(".npz")
        ]
        if not index_files:
            return "", []
        for index_file in index_files:
            slug = index_file.replace("index_", "").replace(".npz", "")
            path_index = os.path.join(index_dir, index_file)
            path_docs = os.path.join(index_dir, f"docs_{slug}.json")
            if not os.path.exists(path_docs):
                continue
            embeddings_local, docs_local = load_index(path_index, path_docs)
            embeddings_local, docs_local = filter_docs(embeddings_local, docs_local)
            if embeddings_local.size == 0:
                continue
            scores = embeddings_local @ query_embedding
            top_indices = np.argsort(scores)[-top_k:][::-1]
            for idx in top_indices:
                candidates.append((float(scores[idx]), docs_local[idx]))
    else:
        index_files = [
            f for f in os.listdir(index_dir) if f.startswith("index_") and f.endswith(".npz")
        ]
        if not index_files and os.path.exists(index_path) and os.path.exists(docs_path):
            embeddings_local, docs_local = load_index(index_path, docs_path)
            embeddings_local, docs_local = filter_docs(embeddings_local, docs_local)
            if embeddings_local.size == 0:
                return "", []
            scores = embeddings_local @ query_embedding
            top_indices = np.argsort(scores)[-top_k:][::-1]
            for idx in top_indices:
                candidates.append((float(scores[idx]), docs_local[idx]))
        else:
            for index_file in index_files:
                slug = index_file.replace("index_", "").replace(".npz", "")
                path_index = os.path.join(index_dir, index_file)
                path_docs = os.path.join(index_dir, f"docs_{slug}.json")
                if not os.path.exists(path_docs):
                    continue
                embeddings_local, docs_local = load_index(path_index, path_docs)
                embeddings_local, docs_local = filter_docs(embeddings_local, docs_local)
                if embeddings_local.size == 0:
                    continue
                scores = embeddings_local @ query_embedding
                top_indices = np.argsort(scores)[-top_k:][::-1]
                for idx in top_indices:
                    candidates.append((float(scores[idx]), docs_local[idx]))

    if not candidates:
        return "", []

    candidates = sorted(candidates, key=lambda item: item[0], reverse=True)[:top_k]
    context_docs = [doc["text"] for _, doc in candidates]
    context = "\n\n".join(context_docs)
    sources = [
        {
            "source": doc.get("source", ""),
            "subject": doc.get("subject", ""),
            "page": str(doc.get("page", "")),
            "exam": doc.get("exam", ""),
        }
        for _, doc in candidates
    ]

    return context, sources
