"""Versioned prompt templates. Never edit a released version: add a new one, so every answer stays traceable.

Sections are numbered [1]..[k] in the prompt; the model cites numbers, and code maps them to section IDs.
"""

NOT_FOUND = "ไม่พบคำตอบในมาตราที่ให้มา"

_V1 = """ตอบคำถามโดยใช้เฉพาะมาตราด้านล่างเท่านั้น และใส่หมายเลขมาตราที่ใช้ เช่น [1] ไว้ในคำตอบ
หากมาตราด้านล่างไม่มีคำตอบ ให้ตอบว่า "<NOT_FOUND>"
ตอบเป็น JSON เท่านั้น: {"answer": "...", "citations": [หมายเลข], "found": true หรือ false}

มาตรา:
<SECTIONS>

คำถาม: <QUESTION>"""

_RULES = """คุณเป็นผู้ช่วยค้นคว้ากฎหมายไทย ตอบคำถามจากมาตราที่ให้มาด้านล่างเท่านั้น
กฎ:
1. ใช้เฉพาะข้อความในมาตราด้านล่าง ห้ามใช้ความรู้อื่นนอกเหนือจากนี้
2. ตอบเป็นภาษาไทย กระชับ 2–3 ประโยค
3. ใส่หมายเลขมาตรา เช่น [1] ท้ายประโยคที่อ้างอิงมาตรานั้น และอ้างอิงได้เฉพาะหมายเลขที่ให้มาเท่านั้น
4. "citations" ต้องตรงกับหมายเลขที่ใส่ไว้ในคำตอบ
5. หากไม่มีมาตราใดตอบคำถามได้ ให้ "answer" เป็น "<NOT_FOUND>" ให้ "citations" เป็น [] และให้ "found" เป็น false"""

_V2 = (
    _RULES
    + """
ตอบเป็น JSON เท่านั้น: {"answer": "...", "citations": [หมายเลข], "found": true หรือ false}

มาตรา:
<SECTIONS>

คำถาม: <QUESTION>"""
)

_V3 = (
    _RULES
    + """
6. ก่อนตอบ ให้คัดลอกข้อความสำคัญที่ตอบคำถามจากมาตราแบบคำต่อคำมาใส่ใน "quote" (ถ้าไม่พบให้เป็น "")
ตอบเป็น JSON เท่านั้น: {"quote": "...", "answer": "...", "citations": [หมายเลข], "found": true หรือ false}

มาตรา:
<SECTIONS>

คำถาม: <QUESTION>"""
)

TEMPLATES = {"v1": _V1, "v2": _V2, "v3": _V3}


def format_sections(texts: list[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))


def render(version: str, question: str, texts: list[str]) -> str:
    """Fill a template. Plain replace (not str.format), because the JSON examples contain braces."""
    return (
        TEMPLATES[version]
        .replace("<NOT_FOUND>", NOT_FOUND)
        .replace("<SECTIONS>", format_sections(texts))
        .replace("<QUESTION>", question.strip())
    )
