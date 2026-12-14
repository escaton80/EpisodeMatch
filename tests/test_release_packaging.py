"""Tests for the release packaging license guard (scripts/build_exe.py)."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_exe.py"
_spec = importlib.util.spec_from_file_location("build_exe", MODULE_PATH)
build_exe = importlib.util.module_from_spec(_spec)
sys.modules["build_exe"] = build_exe
_spec.loader.exec_module(build_exe)


class TestForbiddenToolGuard:
    def test_detects_gpl_tools_in_bundle(self, tmp_path: Path) -> None:
        (tmp_path / "_internal").mkdir()
        (tmp_path / "EpisodeMatch.exe").write_bytes(b"MZ")
        (tmp_path / "_internal" / "ffmpeg.exe").write_bytes(b"GPL")
        (tmp_path / "_internal" / "seconv.exe").write_bytes(b"GPL")
        found = build_exe.find_forbidden_tools(tmp_path)
        assert [p.name for p in found] == ["ffmpeg.exe", "seconv.exe"]

    def test_clean_bundle_passes(self, tmp_path: Path) -> None:
        (tmp_path / "_internal").mkdir()
        (tmp_path / "EpisodeMatch.exe").write_bytes(b"MZ")
        (tmp_path / "_internal" / "python312.dll").write_bytes(b"dll")
        assert build_exe.find_forbidden_tools(tmp_path) == []

    def test_name_is_case_insensitive(self, tmp_path: Path) -> None:
        (tmp_path / "FFMPEG.EXE").write_bytes(b"GPL")
        assert len(build_exe.find_forbidden_tools(tmp_path)) == 1

    def test_similar_names_are_allowed(self, tmp_path: Path) -> None:
        # e.g. "my_ffmpeg_tool.exe" is NOT one of the exact forbidden names
        (tmp_path / "my_ffmpeg_tool.exe").write_bytes(b"x")
        (tmp_path / "ffmpeg_wrapper.dll").write_bytes(b"x")
        assert build_exe.find_forbidden_tools(tmp_path) == []


class TestUnknownTopLevelExecutableGuard:
    """Audit F3: the guard must also flag executables that are not one of the
    six known GPL tool names — any stray EXE in a bundle is suspicious."""

    def test_unknown_top_level_exe_is_flagged(self, tmp_path: Path) -> None:
        (tmp_path / "EpisodeMatch.exe").write_bytes(b"MZ")
        (tmp_path / "stray_tool.exe").write_bytes(b"MZ")
        found = build_exe.find_forbidden_tools(tmp_path, allowed_top_level={"EpisodeMatch.exe"})
        assert [p.name for p in found] == ["stray_tool.exe"]

    def test_bundle_entry_exe_is_not_flagged(self, tmp_path: Path) -> None:
        (tmp_path / "episodematch.exe").write_bytes(b"MZ")
        (tmp_path / "_internal").mkdir()
        assert build_exe.find_forbidden_tools(tmp_path, allowed_top_level={"episodematch.exe"}) == []

    def test_nested_unknown_exe_is_flagged(self, tmp_path: Path) -> None:
        """Audit v0.12.1 batch 5 (5.5d): unknown executables are flagged at ANY
        depth — a stray third-party EXE nested in _internal/ would otherwise
        ship silently inside the release archive."""
        internal = tmp_path / "_internal"
        internal.mkdir()
        (tmp_path / "EpisodeMatch.exe").write_bytes(b"MZ")
        (internal / "thirdparty.exe").write_bytes(b"MZ")
        found = build_exe.find_forbidden_tools(tmp_path, allowed_top_level={"EpisodeMatch.exe"})
        assert [p.name for p in found] == ["thirdparty.exe"]

    def test_without_allowed_set_behaves_like_before(self, tmp_path: Path) -> None:
        # legacy callers (no allowed_top_level) keep the exact-name-only behavior
        (tmp_path / "stray_tool.exe").write_bytes(b"MZ")
        assert build_exe.find_forbidden_tools(tmp_path) == []


class TestBuildReleaseZip:
    def _fake_bundles(self, tmp_path: Path) -> tuple[Path, Path]:
        cli = tmp_path / "dist" / "cli" / "episodematch"
        gui = tmp_path / "dist" / "gui" / "EpisodeMatch"
        (cli / "_internal").mkdir(parents=True)
        (gui / "_internal").mkdir(parents=True)
        (cli / "episodematch.exe").write_bytes(b"MZ cli")
        (cli / "_internal" / "python312.dll").write_bytes(b"dll")
        (gui / "EpisodeMatch.exe").write_bytes(b"MZ gui")
        (gui / "_internal" / "Qt6Core.dll").write_bytes(b"dll")
        return cli, gui

    def test_zip_contents_and_license_files(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cli, gui = self._fake_bundles(tmp_path)
        monkeypatch.setattr(build_exe, "PROJECT_ROOT", tmp_path)
        # minimal packaging files in the fake project root
        (tmp_path / "packaging").mkdir()
        (tmp_path / "packaging" / "README-FIRST.txt").write_text("beta note (CLI)", encoding="utf-8")
        (tmp_path / "packaging" / "README-FIRST-GUI.txt").write_text("beta note (GUI)", encoding="utf-8")
        (tmp_path / "packaging" / "THIRD_PARTY_LICENSES.txt").write_text("LGPL-3.0-only: PySide6", encoding="utf-8")
        licenses = tmp_path / "packaging" / "LICENSES"
        licenses.mkdir()
        (licenses / "LGPL-3.0-only.txt").write_text("GNU LESSER GENERAL PUBLIC LICENSE", encoding="utf-8")

        (tmp_path / "LICENSE").write_text("MIT License\nCopyright ...", encoding="utf-8")

        version = build_exe._app_version()
        cli_zip_name = f"EpisodeMatch-CLI-v{version}-win64.zip"
        gui_zip_name = f"EpisodeMatch-GUI-v{version}-win64.zip"
        zip_paths = build_exe.build_release_zip()
        assert [p.name for p in zip_paths] == [cli_zip_name, gui_zip_name]
        by_name = {p.name: p for p in zip_paths}
        cli_root = f"EpisodeMatch-CLI-v{version}-win64"
        gui_root = f"EpisodeMatch-GUI-v{version}-win64"
        with zipfile.ZipFile(by_name[cli_zip_name]) as zf:
            names = zf.namelist()
            # The executable sits DIRECTLY in the archive root, with bin/ and
            # data/ as siblings (user request: no nested cli/episodematch/).
            assert f"{cli_root}/episodematch.exe" in names
            assert f"{cli_root}/_internal/python312.dll" in names
            assert not [n for n in names if "/cli/" in n or "/gui/" in n]
            assert f"{cli_root}/LICENSE" in names  # audit F3
            assert f"{cli_root}/README-FIRST.txt" in names
            cli_readme = zf.read(f"{cli_root}/README-FIRST.txt").decode("utf-8")
            assert cli_readme == "beta note (CLI)"  # CLI archive ships the CLI variant
            assert f"{cli_root}/THIRD_PARTY_LICENSES.txt" in names
            assert f"{cli_root}/LICENSES/LGPL-3.0-only.txt" in names
            assert f"{cli_root}/bin/.gitkeep" in names
            assert not [n for n in names if n.lower().endswith("ffmpeg.exe")]
            assert not [n for n in names if "config.json" in n]
        with zipfile.ZipFile(by_name[gui_zip_name]) as zf:
            names = zf.namelist()
            assert f"{gui_root}/EpisodeMatch.exe" in names
            assert f"{gui_root}/_internal/Qt6Core.dll" in names
            assert not [n for n in names if "/cli/" in n or "/gui/" in n]
            assert f"{gui_root}/LICENSE" in names
            assert f"{gui_root}/data/.gitkeep" in names
            gui_readme = zf.read(f"{gui_root}/README-FIRST.txt").decode("utf-8")
            assert gui_readme == "beta note (GUI)"  # GUI archive ships the GUI variant

    def test_readme_variants_content(self) -> None:
        """The REAL packaging READMEs: CLI gets the console flow, GUI gets the
        Settings-page flow (fetch-tools button, API keys in Settings)."""
        packaging = Path(build_exe.PROJECT_ROOT) / "packaging"
        cli_readme = (packaging / "README-FIRST.txt").read_text(encoding="utf-8")
        gui_readme = (packaging / "README-FIRST-GUI.txt").read_text(encoding="utf-8")
        assert "episodematch.exe fetch-tools" in cli_readme
        assert "Fetch missing tools" not in cli_readme  # GUI-only button
        assert "Settings" in gui_readme and "Fetch missing tools" in gui_readme
        assert "episodematch.exe fetch-tools" not in gui_readme  # GUI variant: no console steps

    def test_zip_build_fails_on_gpl_tool_in_bundle(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cli, gui = self._fake_bundles(tmp_path)
        (gui / "_internal" / "ffmpeg.exe").write_bytes(b"GPL")
        monkeypatch.setattr(build_exe, "PROJECT_ROOT", tmp_path)
        (tmp_path / "packaging").mkdir()
        (tmp_path / "packaging" / "README-FIRST.txt").write_text("x", encoding="utf-8")
        (tmp_path / "packaging" / "THIRD_PARTY_LICENSES.txt").write_text("x", encoding="utf-8")
        licenses = tmp_path / "packaging" / "LICENSES"
        licenses.mkdir()
        (licenses / "LGPL-3.0-only.txt").write_text("x", encoding="utf-8")
        (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")
        with pytest.raises(SystemExit, match="Licensing guard"):
            build_exe.build_release_zip()


class TestZipGuardWiring:
    def test_zip_build_fails_on_unknown_top_level_exe(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cli = tmp_path / "dist" / "cli" / "episodematch"
        gui = tmp_path / "dist" / "gui" / "EpisodeMatch"
        (cli / "_internal").mkdir(parents=True)
        (gui / "_internal").mkdir(parents=True)
        (cli / "episodematch.exe").write_bytes(b"MZ cli")
        (gui / "EpisodeMatch.exe").write_bytes(b"MZ gui")
        (gui / "SomeUnrelatedTool.exe").write_bytes(b"MZ")
        monkeypatch.setattr(build_exe, "PROJECT_ROOT", tmp_path)
        (tmp_path / "packaging").mkdir()
        (tmp_path / "packaging" / "README-FIRST.txt").write_text("x", encoding="utf-8")
        (tmp_path / "packaging" / "THIRD_PARTY_LICENSES.txt").write_text("x", encoding="utf-8")
        (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")
        with pytest.raises(SystemExit, match="Licensing guard"):
            build_exe.build_release_zip()


class TestThirdPartyLicensesFile:
    def test_repo_licenses_file_mentions_pyside6_lgpl(self) -> None:
        root = Path(__file__).resolve().parents[1]
        text = (root / "packaging" / "THIRD_PARTY_LICENSES.txt").read_text(encoding="utf-8")
        assert "PySide6" in text and "LGPL-3.0-only" in text
        assert "NOT PART OF THIS ARCHIVE" in text  # GPL tools disclaimer
        assert (root / "packaging" / "LICENSES" / "LGPL-3.0-only.txt").is_file()

class TestPyInstallerIconWiring:
    def test_run_pyinstaller_passes_icon_and_add_data(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: list[list[str]] = []

        def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
            captured.append(list(command))

            class R:
                returncode = 0

            return R()

        monkeypatch.setattr(build_exe.subprocess, "run", fake_run)
        icon = tmp_path / "logo" / "episode_match.ico"
        icon.parent.mkdir()
        icon.write_bytes(b"ico")
        build_exe.run_pyinstaller(
            "episodematch",
            console=True,
            entry="packaging/cli_entry.py",
            distpath=str(tmp_path / "d"),
            workpath=str(tmp_path / "w"),
            icon=icon,
            add_data=[("logo", "assets")],
        )
        command = captured[0]
        assert "--icon" in command and str(icon) in command
        add_flag = command[command.index("--add-data") + 1]
        assert "assets" in add_flag and "logo" in add_flag.lower()

    def test_logo_assets_discovery(self, tmp_path: Path) -> None:
        logo = tmp_path / "logo"
        logo.mkdir()
        assert build_exe._logo_assets(logo) == (None, None)  # nothing there yet
        (logo / "episode_match.ico").write_bytes(b"ico")
        (logo / "episode_match.jpg").write_bytes(b"jpg")
        icon, window_image = build_exe._logo_assets(logo)
        assert icon is not None and icon.suffix == ".ico"
        assert window_image is not None and window_image.suffix == ".jpg"


    def test_run_pyinstaller_collects_rapidocr(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """User feedback round: the release bundles shipped WITHOUT RapidOCR
        (a lazily-imported package that PyInstaller's static analysis dropped),
        so "auto"/"rapidocr" silently degraded to the Windows OCR. The build
        must collect the whole package (modules + model data files)."""
        captured: list[list[str]] = []

        def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
            captured.append(list(command))

            class R:
                returncode = 0

            return R()

        monkeypatch.setattr(build_exe.subprocess, "run", fake_run)
        build_exe.run_pyinstaller(
            "episodematch",
            console=True,
            entry="packaging/cli_entry.py",
            distpath=str(tmp_path / "d"),
            workpath=str(tmp_path / "w"),
        )
        assert captured, "pyinstaller must run"
        command = captured[0]
        assert "--collect-all" in command
        collected = command[command.index("--collect-all") + 1]
        assert collected == "rapidocr_onnxruntime"
