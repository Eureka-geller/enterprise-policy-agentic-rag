from dataclasses import dataclass, field


@dataclass
class DocumentNode:
    """
    文档树中的一个节点。

    例如：

    ## 4.2 请假管理

    就对应一个 DocumentNode。
    """

    title: str

    # Markdown 标题等级
    # #   -> 1
    # ##  -> 2
    # ### -> 3
    level: int

    # 章节编号，例如：
    # "4.2"
    # "4.2.1.8"
    section: str | None = None

    # 当前标题下面的正文
    content: list[str] = field(default_factory=list)

    # 子章节
    children: list["DocumentNode"] = field(default_factory=list)