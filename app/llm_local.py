import json
import os
import urllib.request
from typing import Any, Dict, List, Optional


DEFAULT_STUB_RESPONSE = {
    "question": "Bir parabolün tepe noktası (2, -1) ve y-eksenini kestiği nokta 3 ise, denklemi nedir?",
    "solution_steps": [
        "Parabolün tepe noktası formu: y = a(x-2)^2 - 1.",
        "y-eksenini kestiği noktada x=0 ve y=3: 3 = a(0-2)^2 - 1.",
        "3 = 4a - 1 => 4a = 4 => a = 1.",
        "Denklem: y = (x-2)^2 - 1 = x^2 - 4x + 3."
    ],
    "options": {
        "A": "y = x^2 - 4x + 3",
        "B": "y = x^2 + 4x + 3",
        "C": "y = x^2 - 2x + 3",
        "D": "y = x^2 - 4x - 3",
        "E": "y = x^2 + 2x - 3"
    },
    "correct_option": "A",
    "graph": {
        "type": "function_plot",
        "title": "Parabol Grafiği",
        "axes": {"x_label": "x", "y_label": "y", "grid": True},
        "functions": [
            {
                "label": "y = (x-2)^2 - 1",
                "expression": "(x-2)**2 - 1",
                "color": "tab:blue",
                "domain": {"min": -2, "max": 6, "step": 0.1}
            }
        ]
    }
}


def _invoke_ollama(prompt: str, model: str) -> str:
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    timeout = int(os.getenv("OLLAMA_TIMEOUT", "300"))
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.3},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    response_json = json.loads(body)
    return response_json.get("response", "").strip()


def _parse_json_response(response: str) -> Dict[str, Any]:
    if not response:
        raise ValueError("LLM boş yanıt döndürdü.")
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        start = response.find("{")
        end = response.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = response[start : end + 1]
            return json.loads(candidate)
        raise


def generate_question(
    topic: str,
    context: Optional[str] = None,
    sources: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Yerel LLM entegrasyonunu buradan yap.
    Şimdilik hızlı bir stub yanıtı döndürür.

    ENV:
      LOCAL_LLM_MODE=stub | custom
      LOCAL_LLM_JSON_PATH=path (custom modunda JSON dosyası yolu)
    """
    mode = os.getenv("LOCAL_LLM_MODE", "stub").lower()
    if mode == "custom":
        json_path = os.getenv("LOCAL_LLM_JSON_PATH")
        if not json_path:
            raise ValueError("LOCAL_LLM_JSON_PATH tanımlı değil.")
        with open(json_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    if mode == "ollama":
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        schema = {
            "question": "string",
            "solution_steps": ["string"],
            "options": {"A": "string", "B": "string", "C": "string", "D": "string", "E": "string"},
            "correct_option": "A|B|C|D|E",
            "graph": {
                "type": "function_plot",
                "title": "string",
                "axes": {"x_label": "string", "y_label": "string", "grid": "boolean"},
                "functions": [
                    {
                        "label": "string",
                        "expression": "string",
                        "color": "string",
                        "domain": {"min": "number", "max": "number", "step": "number"}
                    }
                ]
            }
        }

        context_snippet = (context or "")[:6000]
        prompt = (
            "Sen bir ÖSYM sınav uzmanısın. Aşağıdaki bağlamı kullanarak yeni soru üret.\n\n"
            f"KONU: {topic}\n"
            "KURAL: Soru SADECE bu konu ile ilgili olacak. Konu dışına çıkma.\n\n"
            f"BAĞLAM:\n{context_snippet or 'Yok'}\n\n"
            "GÖREV:\n"
            "1) Yeni bir soru üret (konu dışı içerik YASAK).\n"
            "2) 1 doğru 4 yanlış seçenek ver.\n"
            "3) Çözüm adımlarını listele.\n"
            "4) Grafik için fonksiyon(lar)ı şemaya uygun ver.\n\n"
            "SADECE geçerli JSON döndür. Şema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        )

        response = _invoke_ollama(prompt, model)
        try:
            data = _parse_json_response(response)
        except Exception as exc:
            return {
                "mode": "error",
                "error": f"JSON parse hatası: {exc}",
                "raw": response,
            }
        data["mode"] = "generate"
        if sources:
            data["sources"] = sources
        return data

    result = DEFAULT_STUB_RESPONSE.copy()
    result["question"] = f"{topic} konusunda grafikli bir soru: {result['question']}"
    result["mode"] = "generate"
    if sources:
        result["sources"] = sources
    if context:
        result["context_hint"] = context[:400]
    return result


def answer_question(
    question: str,
    context: Optional[str] = None,
    sources: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    mode = os.getenv("LOCAL_LLM_MODE", "stub").lower()
    if mode == "custom":
        json_path = os.getenv("LOCAL_LLM_JSON_PATH")
        if not json_path:
            raise ValueError("LOCAL_LLM_JSON_PATH tanımlı değil.")
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data["mode"] = "answer"
        return data

    if mode == "ollama":
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        context_snippet = (context or "")[:6000]
        prompt = (
            "Aşağıdaki bağlama göre soruyu kısaca cevapla.\n\n"
            f"SORU: {question}\n\n"
            f"BAĞLAM:\n{context_snippet or 'Yok'}"
        )
        response = _invoke_ollama(prompt, model)
        return {"mode": "answer", "answer": response, "sources": sources or []}

    answer = "Yerel LLM bağlanınca burada gerçek cevap üretilecek."
    if context:
        answer = f"Bağlamdan özet: {context[:600]}"
    return {
        "mode": "answer",
        "answer": answer,
        "sources": sources or [],
    }
