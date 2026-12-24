import ast
from pathlib import Path

folders = ["src", "backend"]

for folder in folders:
    for path in Path(folder).rglob("*.py"):
        print(f"\n### {path}")

        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [arg.arg for arg in node.args.args]
                    print(f"FUNCTION: {node.name}({', '.join(args)})")

                elif isinstance(node, ast.ClassDef):
                    print(f"CLASS: {node.name}")

        except Exception as error:
            print("ERROR:", error)