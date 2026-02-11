from app.rag import build_index


if __name__ == "__main__":
    result = build_index()
    total = result.get("total", 0)
    per_exam = result.get("per_exam", {})
    per_exam_subject = result.get("per_exam_subject", {})
    print(f"Indexlenen sayfa sayısı: {total}")
    for exam, count in per_exam.items():
        print(f"- {exam}: {count}")
        subjects = per_exam_subject.get(exam, {})
        for subject, sub_count in subjects.items():
            print(f"  - {subject}: {sub_count}")
