import re

from .document import DocumentNode


# 匹配：
#
# # 1 目的
# ## 3.1 部门总监
# ### 4.2.1.8 带薪年休假
#
# group(1) = #####
# group(2) = 标题内容

HEADER_PATTERN = re.compile(
    r"^(#{1,6})\s+(.+?)\s*$"
)


# 匹配章节编号
#
# 1
# 3.1
# 4.2.1
# 4.2.1.8

SECTION_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)*)\s+(.+)$"
)


def parse_header(line: str):
    """
    判断一行是不是 Markdown 标题。

    返回：
        level, title, section

    例如：

        ### 4.2.1.8 带薪年休假

    返回：

        3,
        "4.2.1.8 带薪年休假",
        "4.2.1.8"
    """

    match = HEADER_PATTERN.match(line)

    if not match:
        return None

    hashes = match.group(1)
    title = match.group(2)

    level = len(hashes)

    section = None

    section_match = SECTION_PATTERN.match(title)

    if section_match:
        section = section_match.group(1)

    return level, title, section

def parse_markdown(text: str) -> list[DocumentNode]:
    """
    将 Markdown 文档解析成文档树。

    返回顶层节点列表。
    """

    root_nodes = []

    # 保存当前路径上的节点
    #
    # stack[0] -> 当前最外层
    # stack[1] -> 当前第二层
    # stack[2] -> 当前第三层
    #
    stack: list[DocumentNode] = []

    lines = text.splitlines()

    for line in lines:

        line = line.strip()

        # 空行直接跳过
        if not line:
            continue

        # ------------------------------------------------
        # 1. 判断是不是标题
        # ------------------------------------------------

        header = parse_header(line)

        if header is not None:

            level, title, section = header

            node = DocumentNode(
                title=title,
                level=level,
                section=section
            )

            # ------------------------------------------------
            # 2. 找到这个节点应该挂在哪里
            # ------------------------------------------------

            # 如果当前节点层级 >= 新节点层级
            #
            # 就不断弹出父节点
            #
            # 例如：
            #
            # ## 4.2
            # ### 4.2.1
            # ### 4.2.2
            #
            # 处理 4.2.2 时：
            #
            # stack:
            #
            # [4.2, 4.2.1]
            #
            # 因为 4.2.1.level == 3
            # 新节点 4.2.2.level == 3
            #
            # 所以 4.2.1 必须出栈。

            while stack and stack[-1].level >= level:
                stack.pop()

            # ------------------------------------------------
            # 3. 没有父节点
            # ------------------------------------------------

            if not stack:

                root_nodes.append(node)

            # ------------------------------------------------
            # 4. 有父节点
            # ------------------------------------------------

            else:

                parent = stack[-1]

                parent.children.append(node)

            # ------------------------------------------------
            # 5. 当前节点入栈
            # ------------------------------------------------

            stack.append(node)

        else:

            # ------------------------------------------------
            # 普通正文
            # ------------------------------------------------

            if stack:
                stack[-1].content.append(line)

            else:
                # 文档开头可能存在：
                #
                # 玫德集团企业标准
                # Q/RZ 2SS021-2025
                #
                # 这些内容还没有标题节点。
                #
                # 第一版先简单忽略。
                pass

    return root_nodes

def print_tree(
    nodes: list[DocumentNode],
    indent: int = 0
):
    for node in nodes:

        prefix = "  " * indent

        print(
            f"{prefix}- "
            f"[L{node.level}] "
            f"[{node.section}] "
            f"{node.title}"
        )

        if node.content:
            print(
                f"{prefix}  "
                f"正文：{len(node.content)} 行"
            )

        print_tree(
            node.children,
            indent + 1
        )