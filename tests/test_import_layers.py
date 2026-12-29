"""AST 静态架构分层护栏单测（仿照 mlc-ai/pith-train 的 test_import_layers.py）。

纯 CPU 毫秒级运行，强制守护 nano-vllm-omni 与 vLLM-Omni 对齐的 5 条分层红线：
1. 基础契约层（config/payload/request/connector/processor）不得反向依赖 stages/orchestrator/models；
2. 通用阶段层（stages/）不得 import 具体模型（models/）或编排器（orchestrator）；
3. 编排器（orchestrator.py）只能依赖 BaseStage 等抽象基类，不得 import 具体模型或具体 Stage 实现；
4. 不同模型适配包（models/<A> 与 models/<B>）之间禁止互相 import；
5. 全局唯一命名约束（models/ 下不同模型不得定义同名的 *Request / *Result / *Engine 类）。
"""

from __future__ import annotations

import ast
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1] / "nano_vllm_omni"


def _iter_py_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _extract_internal_imports(py_file: Path) -> list[str]:
    """解析单个 Python 文件中所有指向 nano_vllm_omni 的内部导入路径。"""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("nano_vllm_omni"):
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("nano_vllm_omni"):
                imports.append(node.module)
    return imports


def test_foundation_modules_do_not_import_upper_layers() -> None:
    """规则 1：基础层（config/payload/request/connector/processor）不得依赖 stages / orchestrator / models。"""
    foundation_files = [
        PKG_ROOT / "config.py",
        PKG_ROOT / "payload.py",
        PKG_ROOT / "request.py",
        PKG_ROOT / "connector.py",
        PKG_ROOT / "processor.py",
    ]
    forbidden_prefixes = (
        "nano_vllm_omni.stages",
        "nano_vllm_omni.orchestrator",
        "nano_vllm_omni.models",
    )
    violations: list[str] = []
    for path in foundation_files:
        for mod in _extract_internal_imports(path):
            if mod.startswith(forbidden_prefixes):
                violations.append(f"{path.name} -> {mod}")
    assert not violations, f"基础层违规反向导入上层模块: {violations}"


def test_stages_do_not_import_models_or_orchestrator() -> None:
    """规则 2：stages/ 必须保持模型无关，禁止 import models.* 或 orchestrator。"""
    forbidden_prefixes = ("nano_vllm_omni.models", "nano_vllm_omni.orchestrator")
    violations: list[str] = []
    for path in _iter_py_files(PKG_ROOT / "stages"):
        for mod in _extract_internal_imports(path):
            if mod.startswith(forbidden_prefixes):
                rel = path.relative_to(PKG_ROOT)
                violations.append(f"{rel} -> {mod}")
    assert not violations, f"stages/ 违规耦合具体模型或编排器: {violations}"


def test_orchestrator_only_depends_on_abstract_stage() -> None:
    """规则 3：orchestrator.py 禁止依赖 models.* 或具体 Stage 子类实现。"""
    orch_file = PKG_ROOT / "orchestrator.py"
    forbidden_prefixes = (
        "nano_vllm_omni.models",
        "nano_vllm_omni.stages.ar",
        "nano_vllm_omni.stages.diffusion_stage",
        "nano_vllm_omni.stages.gen_stage",
    )
    violations = [
        mod for mod in _extract_internal_imports(orch_file) if mod.startswith(forbidden_prefixes)
    ]
    assert not violations, f"orchestrator.py 违规依赖具体模型或具体 Stage 实现: {violations}"


def test_model_packages_are_mutually_isolated() -> None:
    """规则 4：models/<A> 与 models/<B> 之间禁止跨模型互相导入。"""
    models_root = PKG_ROOT / "models"
    violations: list[str] = []
    for model_dir in sorted(p for p in models_root.iterdir() if p.is_dir() and p.name != "__pycache__"):
        own_prefix = f"nano_vllm_omni.models.{model_dir.name}"
        for path in _iter_py_files(model_dir):
            for mod in _extract_internal_imports(path):
                if mod.startswith("nano_vllm_omni.models.") and not mod.startswith(own_prefix):
                    rel = path.relative_to(PKG_ROOT)
                    violations.append(f"{rel} -> {mod}")
    assert not violations, f"不同模型包之间存在违规跨导入: {violations}"


def test_model_public_classes_have_unique_greppable_names() -> None:
    """规则 5：models/ 下各模型的 *Request / *Result / *Engine 类名必须全局唯一。"""
    models_root = PKG_ROOT / "models"
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    tracked_suffixes = ("Request", "Result", "Engine")

    for path in _iter_py_files(models_root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith(tracked_suffixes):
                rel = str(path.relative_to(PKG_ROOT))
                if node.name in seen:
                    duplicates.append(f"{node.name} 同时定义于 {seen[node.name]} 与 {rel}")
                else:
                    seen[node.name] = rel

    assert not duplicates, f"检测到重复的模型入口类名（违反一搜即中命名规范）: {duplicates}"


def test_entrypoints_do_not_import_models() -> None:
    """统一入口与流水线协议只能通过显式注入获得模型实现。"""
    for path in [PKG_ROOT / "pipeline.py", *_iter_py_files(PKG_ROOT / "entrypoints")]:
        for module in _extract_internal_imports(path):
            assert not module.startswith("nano_vllm_omni.models"), (path, module)
