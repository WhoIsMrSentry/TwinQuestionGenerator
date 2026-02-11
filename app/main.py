import json

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv

from app.llm_local import answer_question, generate_question
from app.rag import build_index, query_index
from app.plotting import plot_to_base64


load_dotenv()

app = FastAPI(title="TwinQuestion")
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

EXAMS = ["AYT-SAY", "AYT-EA", "AYT-SOZ", "TYT", "YDT"]


def _load_subjects_by_exam() -> dict[str, list[str]]:
    try:
        with open("data/pdf_config.json", "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except FileNotFoundError:
        return {}

    subjects_by_exam: dict[str, list[str]] = {exam: [] for exam in EXAMS}
    for _, cfg in config.items():
        exam = cfg.get("exam")
        if exam not in subjects_by_exam:
            continue
        subjects = cfg.get("subjects", [])
        for subject in subjects:
            if subject.get("index", True):
                name = subject.get("name")
                if name and name not in subjects_by_exam[exam]:
                    subjects_by_exam[exam].append(name)
    return subjects_by_exam


SUBJECTS_BY_EXAM = _load_subjects_by_exam()


class GenerateRequest(BaseModel):
    topic: str
    subject: str | None = None
    exam: str | None = None


class AnswerRequest(BaseModel):
    question: str
    subject: str | None = None
    exam: str | None = None


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "topic": "",
            "mode": "generate",
            "subject": "",
            "exam": "",
            "message": "",
            "exams": EXAMS,
            "subjects_by_exam": SUBJECTS_BY_EXAM,
        },
    )


@app.post("/generate", response_class=HTMLResponse)
def generate(
    request: Request,
    topic: str = Form(...),
    mode: str = Form("generate"),
    subject: str = Form(""),
    exam: str = Form(""),
):
    context, sources = query_index(topic, exam=exam or None, subject=subject or None)
    if mode == "answer":
        data = answer_question(topic, context=context, sources=sources)
    else:
        data = generate_question(topic, context=context, sources=sources)

    plot_png = plot_to_base64(data.get("graph", {})) if data.get("mode") != "answer" else ""
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": data,
            "plot_png": plot_png,
            "topic": topic,
            "mode": mode,
            "subject": subject,
            "exam": exam,
            "message": data.get("error", "") if data.get("mode") == "error" else "",
            "exams": EXAMS,
            "subjects_by_exam": SUBJECTS_BY_EXAM,
        },
    )


@app.post("/api/generate")
def api_generate(payload: GenerateRequest):
    context, sources = query_index(payload.topic, exam=payload.exam, subject=payload.subject)
    data = generate_question(payload.topic, context=context, sources=sources)
    return data


@app.post("/api/answer")
def api_answer(payload: AnswerRequest):
    context, sources = query_index(payload.question, exam=payload.exam, subject=payload.subject)
    data = answer_question(payload.question, context=context, sources=sources)
    return data


@app.post("/api/index")
def api_index():
    result = build_index()
    return result


@app.post("/index", response_class=HTMLResponse)
def index_pdfs(request: Request):
    result = build_index()
    total = result.get("total", 0)
    per_exam = result.get("per_exam", {})
    summary = ", ".join([f"{exam}: {count}" for exam, count in per_exam.items()])
    message = f"Index tamamlandı. Toplam: {total}. {summary}" if summary else f"Index tamamlandı. Toplam: {total}"
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "plot_png": "",
            "topic": "",
            "mode": "generate",
            "subject": "",
            "exam": "",
            "message": message,
            "exams": EXAMS,
            "subjects_by_exam": SUBJECTS_BY_EXAM,
        },
    )
