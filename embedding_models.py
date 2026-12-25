"""Search models by short name. Standard library only: the MCP process and the kernel both read this.

    ONTOLOGY_EMBEDDING_MODEL=english        # or multilingual, korean, or any sentence-transformers model

Share of questions whose right document came first (2026-12-26, vectors only, no graph):

    name          model             download   English 200 q / 1,000 passages   Korean 40 q / 92 passages
    multilingual  e5-small            470 MB   0.885                            0.35
    english       all-MiniLM-L6-v2     90 MB   0.875                            0.00
    korean        ko-sroberta-nli     450 MB   0.365                            0.50
"""
MODELS = {
    "multilingual": "intfloat/multilingual-e5-small",
    "english": "sentence-transformers/all-MiniLM-L6-v2",
    "korean": "jhgan/ko-sroberta-nli",
}
NEW_FOLDER = MODELS["multilingual"]      # `logosai-ontology serve` 와 mcp 가 새 폴더에서 쓴다
FALLBACK = MODELS["korean"]              # 서버를 직접 띄우는 길 — 학습된 선택 정책이 이 모델에 묶여 있어 바꾸지 않는다


def full_name(name: str) -> str:
    name = (name or "").strip()
    return MODELS.get(name.lower(), name)
