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

# v4-v6 (M6, 2 Dec): v1-v3 said "หมายเลขมาตรา" (= "section number" in Thai legal usage), so the model
# sometimes cited the law's own number (e.g. 700) instead of [1]..[k]. Now sections are labelled
# "เอกสาร [n]" and cited by "หมายเลขเอกสาร"; inline [n] markers in the answer are no longer asked for.
_V4 = """ตอบคำถามโดยใช้เฉพาะเอกสารด้านล่างเท่านั้น
หากเอกสารด้านล่างไม่มีคำตอบ ให้ตอบว่า "<NOT_FOUND>"
ตอบเป็น JSON เท่านั้น: {"answer": "...", "citations": [หมายเลขเอกสาร], "found": true หรือ false}
"citations" คือหมายเลขเอกสาร 1 ถึง <K> ที่ใช้ตอบ ไม่ใช่เลขมาตราของกฎหมาย

เอกสาร:
<SECTIONS>

คำถาม: <QUESTION>"""

_RULES_DOC = """คุณเป็นผู้ช่วยค้นคว้ากฎหมายไทย ตอบคำถามจากเอกสารด้านล่างเท่านั้น (แต่ละเอกสารคือมาตราหนึ่งของกฎหมาย)
กฎ:
1. ใช้เฉพาะข้อความในเอกสารด้านล่าง ห้ามใช้ความรู้อื่นนอกเหนือจากนี้
2. ตอบเป็นภาษาไทย กระชับ 2–3 ประโยค
3. "citations" คือรายการหมายเลขเอกสาร 1 ถึง <K> ที่ใช้ตอบ ไม่ใช่เลขมาตราของกฎหมาย
4. หากไม่มีเอกสารใดตอบคำถามได้ ให้ "answer" เป็น "<NOT_FOUND>" ให้ "citations" เป็น [] และให้ "found" เป็น false"""

_V5 = (
    _RULES_DOC
    + """
ตอบเป็น JSON เท่านั้น: {"answer": "...", "citations": [หมายเลขเอกสาร], "found": true หรือ false}

เอกสาร:
<SECTIONS>

คำถาม: <QUESTION>"""
)

_V6 = (
    _RULES_DOC
    + """
5. ก่อนตอบ ให้คัดลอกข้อความสำคัญที่ตอบคำถามจากเอกสารแบบคำต่อคำมาใส่ใน "quote" (ถ้าไม่พบให้เป็น "")
ตอบเป็น JSON เท่านั้น: {"quote": "...", "answer": "...", "citations": [หมายเลขเอกสาร], "found": true หรือ false}

เอกสาร:
<SECTIONS>

คำถาม: <QUESTION>"""
)

# No-retrieval baseline (M7 setup a): the model answers from memory and names the law itself (not checkable).
_NR1 = """ตอบคำถามกฎหมายไทยต่อไปนี้จากความรู้ของคุณ ตอบเป็นภาษาไทย กระชับ 2–3 ประโยค และระบุชื่อกฎหมายและมาตราที่เกี่ยวข้องไว้ในคำตอบ
หากไม่ทราบคำตอบ ให้ "answer" เป็น "<NOT_FOUND>" และให้ "found" เป็น false
ตอบเป็น JSON เท่านั้น: {"answer": "...", "found": true หรือ false}

คำถาม: <QUESTION>"""

TEMPLATES = {"v1": _V1, "v2": _V2, "v3": _V3, "v4": _V4, "v5": _V5, "v6": _V6, "nr1": _NR1}
DOC_LABEL = {"v4", "v5", "v6"}  # versions whose sections are labelled "เอกสาร [n]"


def format_sections(texts: list[str], label: str = "") -> str:
    return "\n\n".join(f"{label}[{i}] {t}" for i, t in enumerate(texts, start=1))


def render(version: str, question: str, texts: list[str]) -> str:
    """Fill a template. Plain replace (not str.format), because the JSON examples contain braces."""
    label = "เอกสาร " if version in DOC_LABEL else ""
    return (
        TEMPLATES[version]
        .replace("<NOT_FOUND>", NOT_FOUND)
        .replace("<K>", str(len(texts)))
        .replace("<SECTIONS>", format_sections(texts, label))
        .replace("<QUESTION>", question.strip())
    )
