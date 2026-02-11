from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParseResult:
    text: str
    page_count: int
    metadata: dict[str, str]
    file_type: str
    word_count: int = field(init=False)
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "word_count", len(self.text.split()))
        object.__setattr__(self, "char_count", len(self.text))
