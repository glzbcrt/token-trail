"""Exercise the release packager with small model/executable fixtures."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "nt", "The release packager requires Windows PowerShell.")
class PackageReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="token-trail-package-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.model = self.directory / "model"
        self.model.mkdir()
        self.manifest = {
            "model": "Qwen/Qwen3-0.6B",
            "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
            "files": {},
        }
        for name in ("config.json", "generation_config.json", "tokenizer_config.json",
                     "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors", "LICENSE", "README.md"):
            content = f"Unmodified upstream fixture: {name}\n".encode()
            (self.model / name).write_bytes(content)
            self.manifest["files"][name] = {
                "size": len(content), "sha256": hashlib.sha256(content).hexdigest(),
            }
        self.write_manifest()
        for name in (
            "native/token-trail.exe", "monitor/TokenTrail.ModelMonitor.exe",
            "vs/VC/Redist/MSVC/1.2.3/x64/Microsoft.VC145.CRT/vcruntime140.dll",
            "cuda/EULA.txt", "cuda/LICENSE", "cuda/include/nvtx3/nvToolsExt.h",
        ):
            target = self.directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"Packaging fixture")

    def write_manifest(self):
        (self.model / "asset-manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def package(self, include_model=True):
        return subprocess.run([
            shutil.which("pwsh") or "powershell", "-NoProfile", "-File", str(ROOT / "tools" / "package_release.ps1"),
            "-Version", "test", "-VisualStudioPath", str(self.directory / "vs"),
            "-CudaPath", str(self.directory / "cuda"), "-NativeDirectory", str(self.directory / "native"),
            "-MonitorDirectory", str(self.directory / "monitor"), "-ModelDirectory", str(self.model),
            "-OutputDirectory", str(self.directory / "output"),
            *(["-IncludeModel"] if include_model else []),
        ], cwd=ROOT, capture_output=True, text=True, timeout=90)

    def test_zip_contains_all_model_assets_original_notices_and_manifest(self):
        (self.model / "unrelated-secret.txt").write_text("Must not be packaged.", encoding="utf-8")
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        archive = self.directory / "output" / "token-trail-test-win-x64-with-model.zip"
        with zipfile.ZipFile(archive) as package:
            prefix = "token-trail-test-win-x64-with-model/models/Qwen3-0.6B/"
            expected = {*self.manifest["files"], "asset-manifest.json"}
            self.assertEqual({name.removeprefix(prefix) for name in package.namelist()
                              if name.startswith(prefix) and not name.endswith("/")}, expected)
            for name in expected:
                self.assertEqual(package.read(prefix + name), (self.model / name).read_bytes())

    def test_without_model_package_needs_no_assets_and_has_no_models_directory(self):
        self.model = self.directory / "nonexistent-model"
        result = self.package(include_model=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        archive = self.directory / "output" / "token-trail-test-win-x64-without-model.zip"
        with zipfile.ZipFile(archive) as package:
            prefix = "token-trail-test-win-x64-without-model/"
            self.assertFalse(any(name.startswith(prefix + "models/") for name in package.namelist()))
            for name in ("token-trail.exe", "TokenTrail.ModelMonitor.exe", "vcruntime140.dll", "LICENSE"):
                self.assertIn(prefix + name, package.namelist())

    def test_both_variants_coexist_without_accidentally_bundling_existing_assets(self):
        for include_model in (True, False):
            result = self.package(include_model=include_model)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        archives = sorted((self.directory / "output").glob("*.zip"))
        self.assertEqual(len(archives), 2)
        with zipfile.ZipFile(archives[1]) as package:
            self.assertTrue(archives[1].name.endswith("-without-model.zip"))
            self.assertFalse(any("/models/" in name for name in package.namelist()))

    def test_missing_model_license_prevents_packaging(self):
        (self.model / "LICENSE").unlink()
        result = self.package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing required model asset", result.stderr)
        self.assertFalse((self.directory / "output").exists())

    def test_modified_model_is_rejected_even_when_size_matches(self):
        weights = self.model / "model.safetensors"
        weights.write_bytes(b"x" * weights.stat().st_size)
        result = self.package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("size/SHA-256 verification", result.stderr)
        self.assertFalse((self.directory / "output").exists())

    def test_wrong_revision_manifest_is_rejected(self):
        self.manifest["revision"] = "0" * 40
        self.write_manifest()
        result = self.package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model/revision pinned", result.stderr)
        self.assertFalse((self.directory / "output").exists())


if __name__ == "__main__":
    unittest.main()
