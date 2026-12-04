"""Locate an existing Promptfoo case and append a regression to its source."""
from copy import deepcopy
from glob import glob
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import tempfile

from .replay import _unique_keys


class Document:
    def __init__(self, path):
        self.path = path.resolve()
        self.original = self.path.read_bytes()
        text = self.original.decode("utf-8-sig")
        self.yaml = None
        if self.path.suffix.lower() in (".yml", ".yaml"):
            try:
                from ruamel.yaml import YAML, YAMLError
            except ImportError as exc:
                raise ValueError('Install YAML support with: python -m pip install "kv-bisect[promptfoo]"') from exc
            self.yaml = YAML()
            self.yaml.preserve_quotes = True
            try:
                self.data = self.yaml.load(text)
            except YAMLError as exc:
                raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
        elif self.path.suffix.lower() == ".json":
            self.data = json.loads(text, object_pairs_hook=_unique_keys)
        else:
            raise ValueError(f"Expected a YAML or JSON Promptfoo file: {path}")

    def check(self):
        if self.path.read_bytes() != self.original:
            raise ValueError(f"{self.path.name} changed during reduction. Rerun on the new version.")

    def save(self):
        if self.yaml:
            out = StringIO()
            self.yaml.dump(self.data, out)
            text = out.getvalue()
        else:
            text = json.dumps(self.data, ensure_ascii=False, indent=2) + "\n"
        if b"\r\n" in self.original:
            text = text.replace("\n", "\r\n")
        encoding = "utf-8-sig" if self.original.startswith(b"\xef\xbb\xbf") else "utf-8"
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
            dest = Path(tmp.name)
        try:
            dest.write_bytes(text.encode(encoding))
            shutil.copymode(self.path, dest)
            self.check()
            os.replace(dest, self.path)
        finally:
            dest.unlink(missing_ok=True)


def _cases(config):
    groups = config.data.get("tests")
    if isinstance(groups, str):
        groups = [groups]
    if not isinstance(groups, list):
        raise ValueError("Expected a tests list or external test file.")
    docs = {config.path: config}
    entries = []
    for item in groups:
        if isinstance(item, dict):
            entries.append((config, groups, item))
            continue
        if not isinstance(item, str):
            raise ValueError("Expected inline test cases or paths to YAML/JSON lists.")
        pattern = config.path.parent / item.removeprefix("file://")
        paths = sorted(glob(str(pattern), recursive=True))
        if not paths:
            raise ValueError(f"No test file matches {item!r}.")
        for path in paths:
            key = Path(path).resolve()
            if key not in docs:
                docs[key] = Document(key)
            doc = docs[key]
            if not isinstance(doc.data, list) or not all(isinstance(t, dict) for t in doc.data):
                raise ValueError(f"Expected a list of test cases in {path}.")
            entries.extend((doc, doc.data, t) for t in doc.data)
    return docs, entries


class Project:
    def __init__(self, path, description, provider_index, prompt_index, *, test_index=None):
        self.config = Document(path)
        if not isinstance(self.config.data, dict):
            raise ValueError("Expected a Promptfoo configuration object.")
        self.docs, self.entries = _cases(self.config)
        selected = [e for e in self.entries if e[2].get("description") == description]
        file_definitions = [case["path"] for _, _, case in self.entries if "path" in case and "vars" not in case]
        if file_definitions and (len(selected) != 1 or description is None or "path" in selected[0][2]):
            raise ValueError(f"Cannot resolve this test across file-based definitions {file_definitions!r}. "
                             "Supply a standalone YAML/JSON case with explicit variables and a live provider. "
                             "A prerecorded providerOutput cannot respond to input changes.")
        if test_index is not None and len(selected) != 1:
            selected = [entry for i, entry in enumerate(self.entries)
                        if i == test_index and entry[2].get("description") == description]
        if len(selected) != 1:
            raise ValueError(f"Expected one test named {description!r}, found {len(selected)}.")
        self.source, self.siblings, self.case = selected[0]
        self.description = self.case.get("description")
        if not self.description:
            fingerprint = hashlib.sha256(json.dumps(self.case, sort_keys=True).encode()).hexdigest()[:10]
            self.description = "Promptfoo case " + fingerprint
        settings = dict(self.config.data)
        for key, index in (("providers", provider_index), ("prompts", prompt_index)):
            values = settings.get(key)
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list) or not values:
                raise ValueError(f"Expected a nonempty {key} list.")
            if index is None and len(values) != 1:
                raise ValueError(f"Select one of {len(values)} {key} with --{key[:-1]}-index (one-based).")
            n = 1 if index is None else index
            if not 1 <= n <= len(values):
                raise ValueError(f"{key} index out of range.")
            settings[key] = [values[n-1]]
        settings.pop("scenarios", None)  # Only the selected top-level test participates in probes.
        if settings.get("redteam"):
            raise ValueError("Choose an ordinary evaluation config.")
        if settings.get("commandLineOptions") or settings.get("extensions"):
            raise ValueError("CLI overrides and lifecycle extensions cannot be replayed faithfully by this adapter.")
        settings.pop("outputPath", None)
        settings.pop("tests")
        settings.update(basePath=str(self.config.path.parent), writeLatestResults=False, sharing=False)
        self.settings = settings

    def candidate(self, key, value, name=None):
        case = deepcopy(self.case)
        case["vars"][key] = value
        if name is not None:
            case["description"] = name
        return case

    def append(self, reduced):
        # Serialize concurrent kv-bisect writers and recheck source snapshots under the lock.
        lock = self.source.path.with_name("." + self.source.path.name + ".kv-bisect.lock")
        try:
            guard = lock.open("x")
        except FileExistsError as exc:
            raise ValueError(f"Another writer holds {lock.name}.") from exc
        try:
            guard.close()
            for doc in self.docs.values():
                doc.check()
            duplicates = [case for _, _, case in self.entries if case.get("description") == reduced["description"]]
            if duplicates == [reduced]:
                return False
            if duplicates:
                raise ValueError(f"A different test already uses {reduced['description']!r}.")
            self.siblings.append(reduced)
            self.source.save()
            return True
        finally:
            lock.unlink(missing_ok=True)
