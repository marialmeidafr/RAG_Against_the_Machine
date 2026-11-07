import ast

from src.chunking.base import Chunker
from src.chunking.split import line_starts


class PythonChunker(Chunker):
    """Cut at function and class definitions."""

    def boundaries(self, text: str) -> list[int]:
        """Return the offset of every def/class (decorators included).

        Methods inside classes are boundaries too; nested functions are
        not. A file that does not parse yields no boundaries.
        """
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            return []
        starts = line_starts(text)
        boundaries_list: list[int] = []

        def loop_through_nodes(nodes: list[ast.stmt]) -> None:
            for node in nodes:
                if isinstance(node, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                    first_line = min(
                        [node.lineno]
                        + [d.lineno for d in node.decorator_list]
                    )
                    line_idx = first_line - 1
                    if 0 <= line_idx < len(starts):
                        boundaries_list.append(starts[line_idx])

                    if isinstance(node, ast.ClassDef):
                        loop_through_nodes(node.body)

        loop_through_nodes(tree.body)
        return boundaries_list
