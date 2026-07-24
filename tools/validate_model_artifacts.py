from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

import joblib


METADATA_REMAP = {
    "data/processed/model_ready_sample/preprocessing_metadata.json": (
        "metadata/model_ready_sample/preprocessing_metadata.json"
    ),
    "data/processed/model_ready_exception_types_sample/preprocessing_metadata.json": (
        "metadata/model_ready_exception_types_sample/preprocessing_metadata.json"
    ),
}
TEXT_EXTENSIONS = {".csv", ".json", ".md", ".py", ".svg", ".txt"}
IGNORED_DIRECTORIES = {".git", ".venv", "__pycache__"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_files(repository_root: Path, suffix: str | None = None) -> list[Path]:
    files: list[Path] = []
    for path in repository_root.rglob("*"):
        if not path.is_file():
            continue
        relative_parts = path.relative_to(repository_root).parts
        if any(part in IGNORED_DIRECTORIES for part in relative_parts):
            continue
        if suffix is None or path.suffix.lower() == suffix:
            files.append(path)
    return sorted(files)


def portable_relative_path(value: str, legacy_root: Path | None) -> Path:
    normalized_value = value.replace("\\", "/")
    if legacy_root is not None:
        normalized_root = str(legacy_root.resolve()).replace("\\", "/").rstrip("/")
        prefix = f"{normalized_root}/"
        if normalized_value.casefold().startswith(prefix.casefold()):
            normalized_value = normalized_value[len(prefix) :]

    if len(normalized_value) >= 3 and normalized_value[1:3] == ":/":
        raise ValueError(
            f"无法将绝对路径转换为仓库相对路径：{value!r}；请提供 --legacy-root"
        )

    relative_path = Path(*PurePosixPath(normalized_value).parts)
    mapped = METADATA_REMAP.get(relative_path.as_posix(), relative_path.as_posix())
    return Path(*PurePosixPath(mapped).parts)


def ensure_inside_repository(repository_root: Path, relative_path: Path) -> Path:
    resolved_root = repository_root.resolve()
    resolved_target = (resolved_root / relative_path).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(f"路径越过仓库边界：{relative_path}") from error
    return resolved_target


def infer_metadata_path(repository_root: Path, model_path: Path) -> Path | None:
    relative_model_path = model_path.relative_to(repository_root)
    parts = relative_model_path.parts

    if parts[0] == "artifacts":
        candidate = Path("metadata/model_ready_sample/preprocessing_metadata.json")
        if (repository_root / candidate).is_file():
            return candidate

    if parts[:2] == ("result", "exception_types_smoke"):
        candidate = Path(
            "metadata/model_ready_exception_types_sample/preprocessing_metadata.json"
        )
        if (repository_root / candidate).is_file():
            return candidate

    fold_part = next((part for part in parts if part.startswith("fold_")), None)
    if fold_part is None or len(parts) < 2 or parts[0] != "result":
        return None

    candidates = (
        Path("result") / parts[1] / fold_part / "model_ready/preprocessing_metadata.json",
        Path("result/rolling_quarter_models")
        / fold_part
        / "model_ready/preprocessing_metadata.json",
    )
    return next(
        (candidate for candidate in candidates if (repository_root / candidate).is_file()),
        None,
    )


def threshold_fields(payload: dict[str, Any]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for key in ("default_threshold", "diagnostic_threshold", "selected_threshold"):
        value = payload.get(key)
        if isinstance(value, (int, float)):
            thresholds[key] = float(value)
    return thresholds


def rewrite_legacy_strings(value: Any, legacy_root: Path) -> tuple[Any, bool]:
    if isinstance(value, str):
        normalized_value = value.replace("\\", "/")
        normalized_root = str(legacy_root.resolve()).replace("\\", "/").rstrip("/")
        prefix = f"{normalized_root}/"
        if normalized_value.casefold().startswith(prefix.casefold()):
            return normalized_value[len(prefix) :], True
        return value, False

    if isinstance(value, dict):
        changed = False
        rewritten: dict[Any, Any] = {}
        for key, item in value.items():
            if key == "model":
                rewritten[key] = item
                continue
            rewritten_item, item_changed = rewrite_legacy_strings(item, legacy_root)
            rewritten[key] = rewritten_item
            changed = changed or item_changed
        return rewritten, changed

    if isinstance(value, list):
        changed = False
        rewritten_list: list[Any] = []
        for item in value:
            rewritten_item, item_changed = rewrite_legacy_strings(item, legacy_root)
            rewritten_list.append(rewritten_item)
            changed = changed or item_changed
        return rewritten_list, changed

    if isinstance(value, tuple):
        rewritten_items = [rewrite_legacy_strings(item, legacy_root) for item in value]
        return tuple(item for item, _ in rewritten_items), any(
            changed for _, changed in rewritten_items
        )

    return value, False


def sanitize_text_paths(repository_root: Path, legacy_root: Path) -> int:
    legacy_text = str(legacy_root.resolve())
    replacements = {
        f"{legacy_text}\\": "",
        f"{legacy_text}/": "",
        f"{legacy_text.replace('\\', '\\\\')}\\\\": "",
        f"{legacy_text.replace('\\', '/')}/": "",
    }
    changed_files = 0

    for path in repository_files(repository_root):
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8")
        sanitized = text
        for old_prefix in sorted(replacements, key=len, reverse=True):
            sanitized = sanitized.replace(old_prefix, replacements[old_prefix])
        if sanitized != text:
            path.write_text(sanitized, encoding="utf-8", newline="")
            changed_files += 1

    return changed_files


def inspect_models(
    repository_root: Path,
    legacy_root: Path | None,
    rewrite_legacy_paths: bool,
) -> tuple[list[dict[str, Any]], int]:
    prepared: list[tuple[Path, dict[str, Any], Path]] = []
    errors: list[str] = []

    for model_path in repository_files(repository_root, ".joblib"):
        relative_model_path = model_path.relative_to(repository_root)
        try:
            payload = joblib.load(model_path)
        except Exception as error:
            errors.append(f"{relative_model_path}: 无法加载模型：{error}")
            continue

        if not isinstance(payload, dict):
            errors.append(f"{relative_model_path}: 顶层对象不是字典")
            continue
        if "model" not in payload:
            errors.append(f"{relative_model_path}: 缺少 model 字段")
        if not isinstance(payload.get("feature_columns"), list):
            errors.append(f"{relative_model_path}: feature_columns 不是列表")

        metadata_value = payload.get("preprocessing_metadata")
        if isinstance(metadata_value, str) and metadata_value:
            try:
                metadata_relative = portable_relative_path(metadata_value, legacy_root)
                metadata_path = ensure_inside_repository(
                    repository_root, metadata_relative
                )
            except ValueError as error:
                errors.append(f"{relative_model_path}: {error}")
                continue
        else:
            metadata_relative = infer_metadata_path(repository_root, model_path)
            if metadata_relative is None:
                errors.append(
                    f"{relative_model_path}: 缺少 preprocessing_metadata，且无法推断"
                )
                continue
            metadata_path = ensure_inside_repository(repository_root, metadata_relative)
            if not rewrite_legacy_paths:
                errors.append(
                    f"{relative_model_path}: 缺少 preprocessing_metadata；"
                    "请使用 --rewrite-legacy-paths 补齐"
                )
                continue
        if not metadata_path.is_file():
            errors.append(
                f"{relative_model_path}: 找不到预处理元数据 {metadata_relative.as_posix()}"
            )
            continue

        prepared.append((model_path, payload, metadata_relative))

    if errors:
        raise RuntimeError("\n".join(errors))

    rewritten = 0
    if rewrite_legacy_paths:
        assert legacy_root is not None
        for index, (model_path, payload, metadata_relative) in enumerate(prepared):
            rewritten_payload, payload_changed = rewrite_legacy_strings(
                payload, legacy_root
            )
            portable_value = metadata_relative.as_posix()
            metadata_changed = (
                rewritten_payload.get("preprocessing_metadata") != portable_value
            )
            rewritten_payload["preprocessing_metadata"] = portable_value
            if payload_changed or metadata_changed:
                joblib.dump(rewritten_payload, model_path)
                rewritten += 1
            prepared[index] = (model_path, rewritten_payload, metadata_relative)

    manifest: list[dict[str, Any]] = []
    for model_path, payload, metadata_relative in prepared:
        model = payload["model"]
        feature_columns = payload["feature_columns"]
        manifest.append(
            {
                "path": model_path.relative_to(repository_root).as_posix(),
                "bytes": model_path.stat().st_size,
                "sha256": sha256(model_path),
                "model_type": f"{type(model).__module__}.{type(model).__name__}",
                "feature_count": len(feature_columns),
                "preprocessing_metadata": metadata_relative.as_posix(),
                "thresholds": threshold_fields(payload),
            }
        )

    return manifest, rewritten


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="验证模型文件、特征清单、预处理元数据路径和 SHA-256。"
    )
    parser.add_argument("--repository-root", type=Path, default=default_root)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="清单输出位置，默认写入仓库根目录的 MODEL_MANIFEST.json。",
    )
    parser.add_argument(
        "--legacy-root",
        type=Path,
        default=None,
        help="旧模型绝对路径对应的原仓库根目录。",
    )
    parser.add_argument(
        "--rewrite-legacy-paths",
        action="store_true",
        help="将模型和文本结果中的旧绝对路径改为仓库相对路径。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repository_root = args.repository_root.resolve()
    if not repository_root.is_dir():
        raise SystemExit(f"仓库目录不存在：{repository_root}")
    if args.rewrite_legacy_paths and args.legacy_root is None:
        raise SystemExit("使用 --rewrite-legacy-paths 时必须提供 --legacy-root")

    try:
        manifest, rewritten_models = inspect_models(
            repository_root,
            args.legacy_root,
            args.rewrite_legacy_paths,
        )
    except RuntimeError as error:
        raise SystemExit(f"模型验证失败：\n{error}") from error

    sanitized_files = 0
    if args.rewrite_legacy_paths:
        sanitized_files = sanitize_text_paths(repository_root, args.legacy_root.resolve())

    manifest_path = args.manifest or repository_root / "MODEL_MANIFEST.json"
    if not manifest_path.is_absolute():
        manifest_path = repository_root / manifest_path
    manifest_document = {
        "schema_version": 1,
        "model_count": len(manifest),
        "total_bytes": sum(item["bytes"] for item in manifest),
        "models": manifest,
    }
    manifest_path.write_text(
        json.dumps(manifest_document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="",
    )

    print(f"模型数量：{len(manifest)}")
    print(f"模型总大小：{manifest_document['total_bytes'] / 1024 / 1024:.2f} MiB")
    print(f"重写模型路径：{rewritten_models}")
    print(f"清理文本绝对路径：{sanitized_files}")
    print(f"模型清单：{manifest_path}")


if __name__ == "__main__":
    main()
