"""Code quality audit for Ocean Energy Model"""
import ast, os, glob, sys
from collections import defaultdict

ROOT = r'C:\Users\13918\.qclaw\workspace-math-science\projects\ocean-energy-model'

def audit_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        source = f.read()
    
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {'path': filepath, 'error': str(e), 'issues': []}
    
    issues = []
    func_count = 0
    class_count = 0
    max_complexity = 0
    line_count = len(source.splitlines())
    
    for node in ast.walk(tree):
        # Class count
        if isinstance(node, ast.ClassDef):
            class_count += 1
            # Check if class has docstring
            if not (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)):
                issues.append(f"Class {node.name}: no docstring")
        
        # Function count & complexity
        if isinstance(node, ast.FunctionDef):
            func_count += 1
            if not (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)):
                if node.name != '__init__':
                    issues.append(f"Function {node.name}: no docstring")
            
            # Complexity: count branches
            complexity = 1
            for sub in ast.walk(node):
                if isinstance(sub, (ast.If, ast.For, ast.While, ast.Try)):
                    complexity += 1
            max_complexity = max(max_complexity, complexity)
            if complexity > 8:
                issues.append(f"Function {node.name}: high complexity ({complexity})")
        
        # Check for eval/exec
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ('eval', 'exec'):
                issues.append(f"Line {node.lineno}: DANGEROUS eval()/exec() call")
    
    # Import style check
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.names[0].name == '*':
                issues.append(f"Line {node.lineno}: wildcard import (from X import *)")
    
    return {
        'path': filepath,
        'lines': line_count,
        'functions': func_count,
        'classes': class_count,
        'max_complexity': max_complexity,
        'issues': issues,
    }

# Scan all python files
results = []
for dirpath, _, filenames in os.walk(ROOT):
    for fn in sorted(filenames):
        if fn.endswith('.py') and fn != 'fix_encoding.py':
            fp = os.path.join(dirpath, fn)
            r = audit_file(fp)
            results.append(r)

# Summary
total_functions = sum(r['functions'] for r in results)
total_classes = sum(r['classes'] for r in results)
total_lines = sum(r['lines'] for r in results)
total_issues = sum(len(r['issues']) for r in results)

print(f"=== Code Audit: Ocean Energy Model ===")
print(f"Files: {len(results)}")
print(f"Total lines: {total_lines}")
print(f"Total functions: {total_functions}")
print(f"Total classes: {total_classes}")
print(f"Total issues: {total_issues}")
print()

for r in results:
    status = 'OK' if not r['issues'] else f"{len(r['issues'])} issues"
    if r.get('error'):
        status = f"ERROR: {r['error']}"
    rel = os.path.relpath(r['path'], ROOT)
    print(f"  {rel:45s} {r['lines']:4d}L {r['functions']}fn/{r['classes']}cl maxC={r['max_complexity']} {status}")
    for iss in r['issues'][:5]:
        print(f"    {'->':3s} {iss}")
    if len(r['issues']) > 5:
        print(f"    {'->':3s} (...and {len(r['issues'])-5} more)")

print(f"\n=== Critical findings ===")
critical_issues = [iss for r in results for iss in r['issues'] if 'DANGEROUS' in iss.upper() or 'high complexity' in iss.lower()]
for ci in critical_issues:
    print(f"  [!] {ci}")

if not critical_issues:
    print("  None")
