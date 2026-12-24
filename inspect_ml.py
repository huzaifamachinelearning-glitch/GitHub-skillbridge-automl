import ast
from pathlib import Path

files = [
    "src/modeling/models.py",
    "src/modeling/trainer.py",
    "src/modeling/evaluator.py",
    "src/modeling/selector.py",
    "src/modeling/problem_detector.py",
    "src/modeling/tuner.py",
    "src/preprocessing/preprocessor.py",
]

for filename in files:
    path = Path(filename)
    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            print("\n" + ast.get_source_segment(source, node))