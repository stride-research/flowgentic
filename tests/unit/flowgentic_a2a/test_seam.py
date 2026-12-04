"""The seam between ``flowgentic.a2a`` and a2a-hpc, checked without a2a-hpc:
what the package imports, how it reads call metadata, and the version of
a2a-hpc it takes."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

import flowgentic
from flowgentic.a2a import _wire

SRC = Path(flowgentic.__file__).resolve().parent
PACKAGE = SRC / "a2a"


def imports(path: Path, *, strict: bool = True) -> list[str]:
	"""The modules a source file imports, by full name: in import statements,
	and by name in calls of ``import_module`` or ``__import__``. ``strict``: a
	name computed at run time fails the test; else it is left out."""
	names = []
	for node in ast.walk(ast.parse(path.read_text(), str(path))):
		if isinstance(node, ast.Import):
			names += [a.name for a in node.names]
		elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
			names += [f"{node.module}.{a.name}" for a in node.names]
		elif isinstance(node, ast.Call):
			func = node.func
			called = getattr(func, "attr", None) or getattr(func, "id", None)
			if called in ("import_module", "__import__"):
				first = node.args[0] if node.args else None
				if isinstance(first, ast.Constant):
					names.append(first.value)
				else:
					assert not strict, f"{path.name}: a computed import"
	return names


def stable(name: str) -> bool:
	"""Whether ``name`` is ``a2a_hpc.api`` or a name in it."""
	return name == "a2a_hpc.api" or name.startswith("a2a_hpc.api.")


def test_the_package_imports_a2a_hpcs_stable_api_alone():
	"""Only ``a2a_hpc.api`` of a2a-hpc, and nothing of the a2a-sdk under it."""
	for path in PACKAGE.glob("*.py"):
		for name in imports(path):
			root = name.split(".", 1)[0]
			assert root != "a2a", f"{path.name} imports the a2a-sdk: {name}"
			if root == "a2a_hpc":
				assert stable(name), f"{path.name} imports {name}"


def test_the_guard_catches_what_it_should(tmp_path):
	bad = tmp_path / "bad.py"
	for code in (
		"from a2a_hpc.api_x import y",
		"import a2a_hpc.client",
		"from a2a.types import Task",
		"importlib.import_module('a2a_hpc.agent')",
		"__import__('a2a.types')",
	):
		bad.write_text(code)
		[name] = imports(bad)
		assert name.split(".", 1)[0] == "a2a" or not stable(name), code
	bad.write_text("from a2a_hpc import api")
	assert stable(imports(bad)[0])


def test_no_other_part_of_flowgentic_imports_a2a_hpc():
	for path in SRC.rglob("*.py"):
		if PACKAGE in path.parents:
			continue
		roots = {name.split(".", 1)[0] for name in imports(path, strict=False)}
		assert not roots & {"a2a", "a2a_hpc"}, f"{path.relative_to(SRC)} imports them"


def test_call_metadata_goes_through_call_meta_alone():
	"""No metadata keys of the package's own: it never reads or writes a
	message's or a task's ``metadata``."""
	for path in PACKAGE.glob("*.py"):
		tree = ast.parse(path.read_text(), str(path))
		touched = [
			n.lineno
			for n in ast.walk(tree)
			if isinstance(n, ast.Attribute)
			and n.attr == "metadata"
			and not (isinstance(n.value, ast.Name) and n.value.id == "importlib")
		]
		assert touched == [], f"{path.name} touches metadata at lines {touched}"


@pytest.fixture
def fake_a2a_hpc(monkeypatch):
	"""An ``a2a_hpc`` whose installed version a test sets."""
	api = types.ModuleType("a2a_hpc.api")
	package = types.ModuleType("a2a_hpc")
	package.api = api
	monkeypatch.setitem(sys.modules, "a2a_hpc", package)
	monkeypatch.setitem(sys.modules, "a2a_hpc.api", api)

	def installed(version):
		def lookup(name):
			assert name == "a2a-hpc"
			if version is None:
				raise _wire.importlib.metadata.PackageNotFoundError(name)
			return version

		monkeypatch.setattr(_wire.importlib.metadata, "version", lookup)
		return api

	return installed


@pytest.mark.parametrize("version", ["0.1.0.dev0", "0.1.0", "0.1.7", None])
def test_a2a_hpc_of_the_minor_is_taken(fake_a2a_hpc, version):
	api = fake_a2a_hpc(version)  # None: a checkout on the path, not installed
	assert _wire.api() is api


@pytest.mark.parametrize("version", ["0.2.0", "0.0.9", "1.1.0", "unknown"])
def test_a2a_hpc_of_another_minor_is_refused(fake_a2a_hpc, version):
	fake_a2a_hpc(version)
	with pytest.raises(ImportError, match="requirements-a2a.txt"):
		_wire.api()
