"""추출 범위 — 모델에 보낼 텍스트에서 참고문헌·반복 문구를 결정적으로 뺀다.

기술 논문 50건 검수(2026-12-13)에서 오류의 한 부류가 범위 문제였다:
참고문헌 목록에서 "논문 → 학회 이름(trainedOn)" 이 나오고(6/50), 페이지마다
반복되는 라이선스 문구가 청크에 섞였다. 모델에게 "참고문헌은 무시하라"고
타이르는 대신 보내기 전에 뺀다 — chunk_quality 와 같은 원칙(구조로 판정).

청크는 지우지 않는다. 여기서 바뀌는 것은 **추출 프롬프트에 들어가는 텍스트**
뿐이고, 원문 청크는 그대로 저장돼 검색·인용에 남는다(축 2 불변식 보존).

순수 함수 · 표준 라이브러리만 · 던지지 않는다.
"""

import re
from collections import Counter
from typing import Iterable, List, Optional, Set, Tuple

# 참고문헌 제목. 두 형태만 받는다:
#  - 대문자 REFERENCES/BIBLIOGRAPHY — PDF 추출이 줄바꿈을 잃어 문장 끝에
#    붙어도("StressScore.REFERENCES") 잡는다. 대문자 단어는 본문에 거의 없다.
#  - 한 줄을 통째로 차지하는 제목(번호 허용) — "References", "참고문헌".
#    문장 속 "the references below" 는 줄 전체가 아니라서 안 걸린다.
_UPPER_HEADING = re.compile(
    r"(?m)(?:^[ \t]*(?:[IVXLC]+|\d+)\.[ \t]*)?"      # 줄머리 번호(VIII.)는 제목에 포함
    r"(?<![A-Za-z])(?:REFERENCES|BIBLIOGRAPHY)(?![A-Za-z])")
_LINE_HEADING = re.compile(
    r"(?m)^[ \t]*(?:(?:[IVXLC]+|\d+)\.[ \t]*)?"
    r"(References|Reference|Bibliography|참고문헌|참고 문헌)[ \t]*$")

# 참고문헌 항목의 보편 형태: 줄머리의 [n]. 본문 인용("as shown in [3]")은
# 줄머리가 아니라서 세지 않는다.
_CITATION_LINE = re.compile(r"(?m)^[ \t]*\[\d{1,3}\]")

# 제목 없이 참고문헌이 이어지는 청크 판정 — 항목 3개면 800자 청크의 절반 이상
DENSE_CITATIONS = 3
# 제목 앞에 남은 본문이 이보다 짧으면 추출할 것이 없다
MIN_BODY_CHARS = 40
# 반복 줄: 청크 겹침(overlap) 때문에 두 번은 흔하다 → 세 번부터
REPEAT_MIN_COUNT = 3
REPEAT_MIN_LEN = 30

REASON_REFERENCES = "references"

# 참고문헌 구간을 끝내는 신호: 대문자로만 된 제목 줄(APPENDIX, APPENDIX A)
# 또는 '부록' 제목 줄. 줄머리 [n] 이 없다고 끝내면 안 된다 — 창 분할이 항목을
# 중간에서 잘라 [n] 없는 꼬리 청크가 생긴다(시험에서 실측).
_SECTION_AFTER_REFS = re.compile(
    r"(?m)^[ \t]*(?:[A-Z][A-Z]{3,}(?:[ \t]+[A-Z0-9]{1,3})?|부록[^\n]{0,20})[ \t]*$")


def references_start(text: Optional[str]) -> Optional[int]:
    """참고문헌 제목이 시작하는 문자 위치, 없으면 None."""
    if not isinstance(text, str) or not text:
        return None
    hits = [m.start() for m in (_UPPER_HEADING.search(text),) if m]
    line = _LINE_HEADING.search(text)
    if line:
        hits.append(line.start(1))
    return min(hits) if hits else None


def citation_markers(text: Optional[str]) -> int:
    """줄머리 [n] 개수 — 참고문헌 항목 수."""
    if not isinstance(text, str):
        return 0
    return len(_CITATION_LINE.findall(text))


def repeated_lines(texts: Iterable[str], min_count: int = REPEAT_MIN_COUNT,
                   min_len: int = REPEAT_MIN_LEN) -> Set[str]:
    """한 문서의 여러 청크에 그대로 반복되는 줄 — 머리말·꼬리말·라이선스.

    어휘 목록이 아니라 반복으로 판정한다: 출판사마다 문구가 다르지만
    '페이지마다 똑같이 나온다'는 성질은 같다.
    """
    counts: Counter = Counter()
    for text in texts:
        if not isinstance(text, str):
            continue
        counts.update({ln.strip() for ln in text.split("\n")
                       if len(ln.strip()) >= min_len})
    return {ln for ln, n in counts.items() if n >= min_count}


def _is_repeated(line: str, drop: Set[str]) -> bool:
    """반복 줄이거나, 청크 경계에서 잘린 반복 줄의 조각(30자 이상)인가."""
    ln = line.strip()
    if ln in drop:
        return True
    return len(ln) >= REPEAT_MIN_LEN and any(ln in full for full in drop)


def _strip_lines(text: str, drop: Set[str]) -> str:
    if not drop:
        return text
    return "\n".join(ln for ln in text.split("\n") if not _is_repeated(ln, drop))


def plan_scope(texts: List[str]) -> List[Tuple[Optional[str], str]]:
    """문서 하나의 청크 텍스트(순서대로) → [(추출용 텍스트 | None, 제외 사유)].

    사유 "" = 추출한다(텍스트는 반복 줄을 뺀 것). None = 추출하지 않는다.
    참고문헌 제목을 만나면 그 뒤를 자르고, 다음 청크들은 새 절 제목(대문자
    줄·'부록')이 나올 때까지 참고문헌으로 본다.
    """
    try:
        drop = repeated_lines(texts)
        plan: List[Tuple[Optional[str], str]] = []
        in_refs = False
        for raw in texts:
            text = _strip_lines(raw if isinstance(raw, str) else "", drop)
            if in_refs:
                if not _SECTION_AFTER_REFS.search(text):
                    plan.append((None, REASON_REFERENCES))
                    continue
                in_refs = False
            start = references_start(text)
            if start is not None:
                in_refs = True
                head = text[:start].rstrip()
                if len(head.strip()) < MIN_BODY_CHARS:
                    plan.append((None, REASON_REFERENCES))
                else:
                    plan.append((head, ""))
                continue
            if citation_markers(text) >= DENSE_CITATIONS:
                plan.append((None, REASON_REFERENCES))
                continue
            plan.append((text, ""))
        return plan
    except Exception:
        # 판정 실패로 빌드를 멈추지 않는다 — 원문 그대로 추출
        return [(t if isinstance(t, str) else "", "") for t in texts]
