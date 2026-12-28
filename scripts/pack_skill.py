"""One package: the skill with the engine and the 3D preview inside, for a computer that has no copy of this repo.

Usage:  python scripts/pack_skill.py        -> dist/n3dr-translator.zip
Only code, rules and instructions go in: no fixtures, results or marks (they hold other people's objects).
"""
import re
import subprocess
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "n3dr-translator"
DOCS = ("RULES.md", "ENGINE.md", "PIPELINE.md", "GAPS.md", "RESEARCH.md")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    skill = ROOT / "skill" / NAME
    about = re.search(r'^description: "(.*)"$', (skill / "SKILL.md").read_text(encoding="utf-8"), re.M)[1]
    if len(about) > 1024 or re.search("[<>]", about):
        raise SystemExit(f"SKILL.md description: {len(about)} characters (at most 1024, no < or >)")
    code = [p for d in ("n3dr", "scripts") for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".html") and p != Path(__file__).resolve()]
    code += [ROOT / "docs" / d for d in DOCS] + [ROOT / f for f in ("requirements.txt", "requirements-extras.txt", "fixtures/README.md")]
    files = {f"{NAME}/{p.relative_to(skill).as_posix()}": p.read_bytes() for p in skill.rglob("*") if p.is_file()}
    files |= {f"{NAME}/engine/{p.relative_to(ROOT).as_posix()}": p.read_bytes() for p in code}
    changed = " + uncommitted changes" if git("status", "--porcelain", "--", "n3dr", "scripts", "docs", "skill") else ""
    version = f"{date.today()} {git('rev-parse', '--short', 'HEAD')}{changed}"
    files[f"{NAME}/engine/VERSION"] = (version + "\n").encode()

    z = ROOT / "dist" / f"{NAME}.zip"
    z.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for name in sorted(files):                       # forward slashes: opens on every system
            f.writestr(name, files[name])
    print(f"-> {z.relative_to(ROOT)}  {len(files)} files, {z.stat().st_size / 1024:.0f} KB  ({version})")


if __name__ == "__main__":
    main()
