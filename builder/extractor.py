"""
LLM extractor — natural language chunk → structured entities/relations.

The LLM function is injected (tests pass a deterministic fake; production
resolves the ontology LLM manager lazily). The prompt injects the CLOSED
schema vocabulary and forbids facts not present in the text — both are
aicoach extract.py patterns that measurably suppress hallucination.
"""

import json
import re
from typing import Any, Callable, Dict, Optional

from .models import BuilderSchema, Chunk

LLMFn = Callable[[str], str]

_CODEFENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

_PROMPT_TEMPLATE = """당신은 문서에서 지식을 추출하는 분석기입니다.
아래 텍스트에서 개체(entity)와 관계(relation)를 JSON으로만 추출하세요.

## 규칙 (반드시 지킬 것)
1. entity의 type은 다음 목록에서만 선택: {node_types}
2. relation의 predicate는 다음 목록에서만 선택: {predicates}
3. relation의 subject/object는 반드시 entities에 있는 name과 정확히 일치
4. 텍스트에 없는 사실을 만들지 마세요. 확실하지 않으면 제외하세요.
5. 수치·금액은 추출하지 말고 텍스트 그대로의 명칭만 추출하세요.
6. 단, 위치 정보(위도 lat, 경도 lng — 숫자)와 지역(region), 분류(category)가
   텍스트에 명시되어 있으면 entity의 attrs에 보존하세요.
   예: "attrs": {{"lat": 35.79, "lng": 129.35, "region": "경주", "category": "문화"}}
7. 의미론적 정보: 각 entity의 attrs에 definition(텍스트에 근거한 한 줄 정의)과
   aliases(동의어·별칭·다른 표기, 배열, 최대 4개)를 포함하세요. definition은 반드시
   텍스트에 근거해야 합니다. aliases는 텍스트의 표현에 더해, 정식 명칭의 **널리
   통용되는 통칭·약칭**도 포함하세요(예: "유방의 악성 신생물"→"유방암",
   "위의 악성 신생물"→"위암"). 단 확실히 같은 대상일 때만 — 불확실하면 제외하세요.
   예: "attrs": {{"definition": "조선 도성의 남쪽 정문", "aliases": ["남대문"]}}
8. JSON 외의 다른 텍스트를 출력하지 마세요.

## 출력 형식
{{"entities": [{{"name": "...", "type": "...", "attrs": {{}}}}], "relations": [{{"subject": "...", "predicate": "...", "object": "..."}}]}}

## 텍스트
{text}
"""


_SCHEMA_PROPOSAL_TEMPLATE = """당신은 온톨로지 설계자입니다.
아래 샘플 데이터를 보고, 이 데이터를 지식그래프로 만들기에 적합한
스키마를 제안하세요. JSON으로만 답하세요.

## 규칙
1. node_types: 이 데이터에 등장하는 개체의 종류 (3~8개, 영문 PascalCase)
2. predicates: 관계 이름과 [domain, range] (2~8개, 영문 camelCase)
3. JSON 외의 다른 텍스트를 출력하지 마세요.
{vocab_block}
## 출력 형식
{{"node_types": ["TypeA", "TypeB"], "predicates": {{"relName": ["TypeA", "TypeB"]}}}}

## 샘플 데이터
{text}
"""

# 기존 어휘 힌트 — 스키마 파편화의 원천 수정 (④ 큐레이터의 1차 방어선).
# 라이브 실측: 기존에 Clause/Regulation 이 있는 네임스페이스에서 이 힌트 없이
# 제안을 받자 Gemini 가 LegalProvision/Law 를 새로 지었고, 사후 reconcile
# ("확실히 같은 개념일 때만")도 보수적으로 병합을 거부했다. 제안 시점에
# 어휘를 보여주는 것이 사후 병합보다 근본적이다 — reconcile 은 백스톱이다.
_VOCAB_HINT = """
## 기존 어휘 (이 네임스페이스에 이미 있는 이름)
타입: {types}
술어: {predicates}
4. 같은 개념에는 반드시 위 기존 이름을 재사용하세요. 새 이름은 기존 어휘에
   정말 없는 개념에만 만드세요 — 같은 개념이 다른 이름으로 쪼개지면
   그래프 추론과 검색이 함께 나빠집니다.
"""


def build_schema_proposal_prompt(sample_text: str,
                                 existing_vocab=None) -> str:
    """auto 모드: LLM에게 데이터에 맞는 스키마를 제안받는 프롬프트.

    existing_vocab={"types": [...], "predicates": [...]} 가 있으면 재사용을
    지시한다 (없거나 비어 있으면 힌트 블록 자체가 빠진다 — 첫 빌드).
    """
    vocab_block = ""
    if existing_vocab and (existing_vocab.get("types")
                           or existing_vocab.get("predicates")):
        vocab_block = _VOCAB_HINT.format(
            types=json.dumps(existing_vocab.get("types", []),
                             ensure_ascii=False),
            predicates=json.dumps(existing_vocab.get("predicates", []),
                                  ensure_ascii=False))
    return _SCHEMA_PROPOSAL_TEMPLATE.format(text=sample_text,
                                            vocab_block=vocab_block)


_DEFINITIONS_BLOCK = """
## 술어 정의 (관계는 이 정의에 맞을 때만 만드세요)
{lines}
정의에 맞는 술어가 없으면 그 관계는 만들지 마세요. 비슷한 이름의 술어에 끼워 넣지 마세요.
"""


# 이 지시문이 한국어라 모델이 한국어로 따라 쓴다. "텍스트와 같은 언어로" 한 줄로는
# 바뀌지 않았다(실측 2026-12-17, flash-lite: 정의 52개 중 한국어 52 → 아래 문구로 0).
_LANGUAGE_BLOCK = """
## 출력 언어 (중요)
이 지시문은 한국어지만, attrs의 definition과 aliases는 {target} 쓰세요. 한국어로 번역하지 마세요.
entity의 name은 텍스트에 나온 표기 그대로 두세요(번역하지 마세요).
"""
# "source" 는 문장이 적은 조각(표·목록)에서 무시될 수 있다 — 같은 실측에서 조각 25개 중 3개.
# 문서 언어를 알면 언어 이름을 직접 주는 쪽이 확실하다(같은 조각에서 8/8).
_SOURCE_TARGET = ("**아래 텍스트가 쓰인 언어**로 (텍스트가 영어면 영어로, "
                  "일본어면 일본어로)")

SOURCE_LANGUAGE = "source"
_MAX_LANGUAGE_LEN = 40


def normalize_output_language(value) -> Optional[str]:
    """추출 출력 언어 옵션을 정리한다. None = 지시 없음(종전 동작).

    "source" 는 문서의 언어를 따르라는 뜻이고, 그 밖의 값은 언어 이름이다.
    프롬프트에 그대로 들어가는 값이라 길이와 줄바꿈을 막는다."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("output_language must be a string")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > _MAX_LANGUAGE_LEN or any(
            ch in cleaned for ch in "\n\r"):
        raise ValueError(
            f"output_language must be 'source' or a language name "
            f"(1-{_MAX_LANGUAGE_LEN} chars, one line)")
    return SOURCE_LANGUAGE if cleaned.lower() == SOURCE_LANGUAGE else cleaned


def build_extraction_prompt(schema: BuilderSchema, text: str,
                            output_language: Optional[str] = None) -> str:
    predicate_lines = ", ".join(
        f"{name}({dom}→{rng})" for name, (dom, rng) in schema.predicates.items())
    prompt = _PROMPT_TEMPLATE.format(
        node_types=", ".join(schema.node_types),
        predicates=predicate_lines,
        text=text,
    )
    # 추가 블록은 규칙 목록 뒤, 출력 형식 앞에 둔다 — 텍스트보다 먼저 읽히게.
    # 아무 블록도 없으면 종전 프롬프트 그대로다.
    block = ""
    definitions = getattr(schema, "definitions", None) or {}
    if definitions:
        lines = "\n".join(f"- {name}: {definitions[name]}"
                          for name in schema.predicates if name in definitions)
        block += _DEFINITIONS_BLOCK.format(lines=lines)
    language = normalize_output_language(output_language)
    if language is not None:
        target = (_SOURCE_TARGET if language == SOURCE_LANGUAGE
                  else f"**{language}**(으)로")
        block += _LANGUAGE_BLOCK.format(target=target)
    if not block:
        return prompt
    return prompt.replace("\n## 출력 형식", block + "\n## 출력 형식", 1)


def parse_llm_json(raw: str) -> Optional[Dict[str, Any]]:
    """Lenient JSON parse: strips code fences and surrounding prose.
    Returns None (never raises) when no JSON object can be recovered."""
    if not raw:
        return None
    fenced = _CODEFENCE.search(raw)
    candidate = fenced.group(1) if fenced else raw

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start:end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def extract_chunk(chunk: Chunk, schema: BuilderSchema,
                  llm_fn: LLMFn) -> Optional[Dict[str, Any]]:
    """Run the LLM on one chunk. Returns the parsed raw dict (pre-validation)
    or None when the response is unusable."""
    prompt = build_extraction_prompt(schema, chunk.text)
    return parse_llm_json(llm_fn(prompt))
