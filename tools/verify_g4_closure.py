#!/usr/bin/env python3
"""Automated Gate G4 closure & Obsidian knowledge-graph verifier for NobleNARA HMI.

Verifies all Gate G4 acceptance criteria without relying on external Obsidian
binaries (pure Python stdlib, read-only):
1. Required deliverables exist and are non-empty:
   - ``<vault_dir>/Artigo-PIBIC-NobleNARA.md``
   - ``<vault_dir>/Apresentacao-IC-Banca.md``
   - ``<vault_dir>/Dificuldades-e-Solucoes-Engenharia.md``
   - ``<repo_root>/docs/relatorio-ic-g4-2026-12.md``
   - ``<vault_dir>/README.md``
2. Every G4 deliverable distinguishes **measured results** (with concrete
   numeric metrics) from **explicit limitations / threats to validity**, and
   avoids unqualified historical overclaims.
3. Obsidian project folder (configured via ``NARA_OBSIDIAN_VAULT`` or defaulting to
   ``~/ObsidianVault/Projetos-IA/NobleNARA-HMI/``)
   has **ZERO orphan notes** and **ZERO broken wikilinks** (including heading
   anchors when specified), and links all 3 Obsidian G4 deliverables from the
   project MOC ``README.md``.

Prints ``G4_CLOSURE_OK`` and exits 0 only when every criterion passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAULT_PROJECT_DIR = Path(
    os.environ.get(
        'NARA_OBSIDIAN_VAULT',
        str(Path.home() / 'ObsidianVault' / 'Projetos-IA' / 'NobleNARA-HMI'),
    )
)

REQUIRED_VAULT_DOCS = (
    'Artigo-PIBIC-NobleNARA.md',
    'Apresentacao-IC-Banca.md',
    'Dificuldades-e-Solucoes-Engenharia.md',
)
REQUIRED_REPO_DOC = 'docs/relatorio-ic-g4-2026-12.md'

MEASURED_SECTION_RE = re.compile(
    r'(?:^|\n)#{1,4}\s+[^\n]*(?:resultados?\s+medidos?|m[eé]tricas?\s+medidas?|evid[eê]ncias?\s+medidas?|'
    r'avalia[cç][aã]o\s+experimental|resultados?\s+experimentais?|measured\s+results?|resultados?\s+e\s+discuss[aã]o|benchmarks?)',
    re.IGNORECASE,
)
LIMITATIONS_SECTION_RE = re.compile(
    r'(?:^|\n)#{1,4}\s+[^\n]*(?:limita[cç][oõ]es?|amea[cç]as?\s+[àa]\s+validade|escopo\s+n[aã]o\s+comprovado|'
    r'lacunas?|limitations?|threats?\s+to\s+validity|trabalhos?\s+futuros?)',
    re.IGNORECASE,
)
PRESENTATION_SECTION_RE = re.compile(
    r'(?:apresenta[cç][aã]o|banca|defesa|professor|roteiro\s+de\s+demonstra[cç][aã]o|Apresentacao-IC-Banca)',
    re.IGNORECASE,
)
NUMERIC_METRIC_RE = re.compile(
    r'\b\d+(?:[.,]\d+)?\s*(?:ms|s|cm|mm|m|%|N|rad|deg|°|fps|Hz|testes|tests|/\d+)\b',
    re.IGNORECASE,
)
OVERCLAIM_PATTERNS = (
    re.compile(r'garante\s+matematicamente\s+que\s+a\s+cadeira\s+nunca\s+colida', re.IGNORECASE),
    re.compile(r'\boutlines\s+instalado\b', re.IGNORECASE),
)
ERRATA_CONTEXT_RE = re.compile(
    r'(?:errata|hip[oó]tese\s+inicial|n[aã]o\s+implementado|contradi[cç][aã]o|realidade\s+medida|superad[ao]|evitar|nunca\s+afirmar|alega[cç][aã]o\s+antiga)',
    re.IGNORECASE,
)
WIKILINK_RE = re.compile(r'(!?)\[\[([^\[\]\n]+)\]\]')
HEADING_RE = re.compile(r'^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _norm(text: str) -> str:
    nfd = unicodedata.normalize('NFD', text.strip().casefold())
    return ''.join(ch for ch in nfd if unicodedata.category(ch) != 'Mn')


def _norm_heading(text: str) -> str:
    # Strip markdown formatting/emojis/punctuation conservatively for Obsidian anchor comparison.
    cleaned = re.sub(r'[*_`~]', '', text)
    cleaned = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', cleaned)
    cleaned = _norm(cleaned)
    cleaned = re.sub(r'[^a-z0-9\s-]', ' ', cleaned)
    return ' '.join(cleaned.split())


def _strip_code_blocks_and_inline_code(markdown: str) -> str:
    out_lines: list[str] = []
    in_fence = False
    fence_char = ''
    for line in markdown.splitlines():
        stripped = line.lstrip()
        if stripped.startswith('```') or stripped.startswith('~~~'):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
            elif marker[0] == fence_char:
                in_fence = False
            continue
        if in_fence:
            continue
        # Remove inline `...` code spans so example syntax like `[[target]]` is ignored.
        out_lines.append(re.sub(r'`[^`\n]*`', '', line))
    return '\n'.join(out_lines)


def _extract_headings(markdown: str) -> set[str]:
    headings: set[str] = set()
    in_fence = False
    for line in markdown.splitlines():
        stripped = line.lstrip()
        if stripped.startswith('```') or stripped.startswith('~~~'):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = HEADING_RE.match(line)
        if m:
            raw = m.group(1)
            headings.add(_norm_heading(raw))
            headings.add(_norm(raw))
    return headings


def _extract_wikilinks(markdown: str) -> list[tuple[bool, str, str | None]]:
    """Return list of (is_embed, raw_target, heading_anchor_or_none)."""
    cleaned = _strip_code_blocks_and_inline_code(markdown)
    found: list[tuple[bool, str, str | None]] = []
    for match in WIKILINK_RE.finditer(cleaned):
        is_embed = bool(match.group(1))
        inner = match.group(2).strip()
        if not inner:
            continue
        target_part = inner.split('|', 1)[0].strip()
        if '#' in target_part:
            path_part, anchor = target_part.split('#', 1)
            path_part = path_part.strip()
            anchor = anchor.strip() or None
        else:
            path_part, anchor = target_part, None
        found.append((is_embed, path_part, anchor))
    return found


def _has_frontmatter(markdown: str) -> tuple[bool, dict[str, str]]:
    if not markdown.startswith('---\n'):
        return False, {}
    end = markdown.find('\n---', 4)
    if end == -1:
        return False, {}
    block = markdown[4:end]
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if ':' in line and not line.startswith((' ', '\t', '-')):
            k, v = line.split(':', 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return True, meta


def _detect_vault_root(project_dir: Path, explicit_root: Path | None) -> Path:
    if explicit_root is not None:
        return explicit_root.resolve()
    cur = project_dir.resolve()
    for parent in (cur, *cur.parents):
        if (parent / '.obsidian').is_dir():
            return parent
    # Fallback: if folder structure is <vault>/Projetos-IA/<Project>, go up 2 levels.
    if cur.parent.name == 'Projetos-IA' and cur.parent.parent.is_dir():
        return cur.parent.parent
    return cur


def _audit_document_content(path: Path, *, require_presentation_ref: bool = False) -> dict[str, Any]:
    text = path.read_text(encoding='utf-8', errors='replace')
    stripped = text.strip()
    has_measured_heading = bool(MEASURED_SECTION_RE.search(text))
    metric_hits = NUMERIC_METRIC_RE.findall(text)
    has_limitations_heading = bool(LIMITATIONS_SECTION_RE.search(text))
    has_presentation_ref = bool(PRESENTATION_SECTION_RE.search(text)) if require_presentation_ref else True

    unqualified_overclaims: list[str] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for pat in OVERCLAIM_PATTERNS:
            if pat.search(line) and not ERRATA_CONTEXT_RE.search(line):
                unqualified_overclaims.append(f'L{line_no}: {line.strip()[:120]}')

    ok = (
        len(stripped) >= 300
        and has_measured_heading
        and len(metric_hits) >= 3
        and has_limitations_heading
        and has_presentation_ref
        and not unqualified_overclaims
    )
    return {
        'path': str(path),
        'exists': True,
        'bytes': path.stat().st_size,
        'sha256': _sha256_file(path),
        'has_measured_section': has_measured_heading,
        'numeric_metric_mentions': len(metric_hits),
        'has_limitations_section': has_limitations_heading,
        'has_presentation_ref': has_presentation_ref,
        'unqualified_overclaims': unqualified_overclaims,
        'passed': ok,
    }


def verify_g4_closure(
    *,
    repo_root: Path = REPO_ROOT,
    vault_dir: Path = DEFAULT_VAULT_PROJECT_DIR,
    vault_root: Path | None = None,
) -> dict[str, Any]:
    """Run all Gate G4 deliverable, scientific-separation, and graph-health checks."""
    repo_root = Path(repo_root).resolve()
    vault_dir = Path(vault_dir).resolve()
    v_root = _detect_vault_root(vault_dir, vault_root)

    criteria: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        criteria.append({'name': name, 'passed': bool(passed), 'detail': detail})

    # 1. Required deliverables existence + content separation
    deliverable_reports: dict[str, Any] = {}

    repo_report_path = repo_root / REQUIRED_REPO_DOC
    if repo_report_path.is_file():
        rep = _audit_document_content(repo_report_path, require_presentation_ref=True)
        deliverable_reports[REQUIRED_REPO_DOC] = rep
        _add(
            'repo_g4_report',
            rep['passed'],
            f"{REQUIRED_REPO_DOC}: measured={rep['has_measured_section']}, metrics={rep['numeric_metric_mentions']}, "
            f"limitations={rep['has_limitations_section']}, presentation={rep['has_presentation_ref']}, "
            f"overclaims={len(rep['unqualified_overclaims'])}",
        )
    else:
        deliverable_reports[REQUIRED_REPO_DOC] = {'path': str(repo_report_path), 'exists': False, 'passed': False}
        _add('repo_g4_report', False, f'Missing required repository report: {REQUIRED_REPO_DOC}')

    vault_exists = vault_dir.is_dir()
    _add('vault_project_dir_exists', vault_exists, f'Vault project dir: {vault_dir}')

    if not vault_exists:
        return {
            'passed': False,
            'criteria': criteria,
            'deliverables': deliverable_reports,
            'graph_health': None,
        }

    for doc_name in REQUIRED_VAULT_DOCS:
        doc_path = vault_dir / doc_name
        if doc_path.is_file():
            rep = _audit_document_content(doc_path, require_presentation_ref=(doc_name == 'Apresentacao-IC-Banca.md'))
            has_fm, fm = _has_frontmatter(doc_path.read_text(encoding='utf-8', errors='replace'))
            rep['has_frontmatter'] = has_fm
            rep['projeto'] = fm.get('projeto')
            deliverable_reports[doc_name] = rep
            ok_doc = rep['passed'] and has_fm
            _add(
                f'vault_doc:{doc_name}',
                ok_doc,
                f"{doc_name}: frontmatter={has_fm}, measured={rep['has_measured_section']}, "
                f"metrics={rep['numeric_metric_mentions']}, limitations={rep['has_limitations_section']}, "
                f"overclaims={len(rep['unqualified_overclaims'])}",
            )
        else:
            deliverable_reports[doc_name] = {'path': str(doc_path), 'exists': False, 'passed': False}
            _add(f'vault_doc:{doc_name}', False, f'Missing required Obsidian note: {doc_path}')

    # 2. Index all files inside vault_root for exact Obsidian wikilink resolution
    rel_to_path: dict[str, Path] = {}
    rel_no_ext_to_path: dict[str, Path] = {}
    basename_to_paths: dict[str, list[Path]] = {}
    stem_to_paths: dict[str, list[Path]] = {}

    for p in sorted(v_root.rglob('*')):
        if not p.is_file():
            continue
        if any(part.startswith('.') for part in p.relative_to(v_root).parts):
            continue
        rel_posix = p.relative_to(v_root).as_posix()
        rel_to_path[rel_posix.casefold()] = p
        if p.suffix.lower() == '.md':
            rel_no_ext_to_path[rel_posix[:-3].casefold()] = p
            stem_to_paths.setdefault(p.stem.casefold(), []).append(p)
        basename_to_paths.setdefault(p.name.casefold(), []).append(p)

    def _resolve_target(source_file: Path, raw_target: str) -> Path | None:
        if not raw_target:
            return source_file  # Self-heading link [[#Heading]]
        cleaned = raw_target.lstrip('/')
        low = cleaned.casefold()
        # 1) Exact path relative to vault root (with or without .md)
        if low in rel_to_path:
            return rel_to_path[low]
        if low in rel_no_ext_to_path:
            return rel_no_ext_to_path[low]
        # 2) Relative to project folder or source file directory
        for base in (source_file.parent, vault_dir):
            for cand in (base / cleaned, base / f'{cleaned}.md'):
                if cand.is_file():
                    return cand.resolve()
        # 3) Obsidian shortest-path match by filename or .md stem
        if low in basename_to_paths:
            return basename_to_paths[low][0]
        if low.endswith('.md') and low[:-3] in stem_to_paths:
            return stem_to_paths[low[:-3]][0]
        if low in stem_to_paths:
            return stem_to_paths[low][0]
        return None

    # 3. Walk all Markdown notes inside vault_dir
    project_md_files = sorted(vault_dir.rglob('*.md'))
    heading_cache: dict[Path, set[str]] = {}

    def _get_headings(p: Path) -> set[str]:
        if p not in heading_cache:
            heading_cache[p] = _extract_headings(p.read_text(encoding='utf-8', errors='replace'))
        return heading_cache[p]

    inbound: dict[Path, set[Path]] = {p.resolve(): set() for p in project_md_files}
    outbound: dict[Path, set[Path]] = {p.resolve(): set() for p in project_md_files}
    broken_links: list[dict[str, str]] = []
    total_links = 0

    for md in project_md_files:
        md_res = md.resolve()
        text = md.read_text(encoding='utf-8', errors='replace')
        for is_embed, raw_target, anchor in _extract_wikilinks(text):
            total_links += 1
            resolved = _resolve_target(md_res, raw_target)
            if resolved is None:
                broken_links.append({
                    'source': md.relative_to(vault_dir).as_posix(),
                    'target': raw_target + (f'#{anchor}' if anchor else ''),
                    'reason': 'target_not_found',
                })
                continue
            resolved = resolved.resolve()
            if anchor and resolved.suffix.lower() == '.md' and not anchor.startswith('^'):
                headings = _get_headings(resolved)
                if _norm_heading(anchor) not in headings and _norm(anchor) not in headings:
                    broken_links.append({
                        'source': md.relative_to(vault_dir).as_posix(),
                        'target': f'{raw_target}#{anchor}',
                        'reason': 'heading_anchor_not_found',
                    })
            if resolved != md_res:
                outbound[md_res].add(resolved)
                if resolved in inbound:
                    inbound[resolved].add(md_res)

    # Also credit inbound links from parent hub Projetos-IA/README.md and local .canvas files
    parent_hub = vault_dir.parent / 'README.md'
    if parent_hub.is_file():
        hub_res = parent_hub.resolve()
        for _, raw_target, _ in _extract_wikilinks(parent_hub.read_text(encoding='utf-8', errors='replace')):
            resolved = _resolve_target(hub_res, raw_target)
            if resolved is not None and resolved.resolve() in inbound:
                inbound[resolved.resolve()].add(hub_res)

    for canvas_file in sorted(vault_dir.glob('*.canvas')):
        try:
            canvas = json.loads(canvas_file.read_text(encoding='utf-8'))
            for node in canvas.get('nodes', ()):
                fref = node.get('file')
                if isinstance(fref, str):
                    resolved = _resolve_target(canvas_file.resolve(), fref)
                    if resolved is not None and resolved.resolve() in inbound:
                        inbound[resolved.resolve()].add(canvas_file.resolve())
        except Exception:
            pass

    # Orphan check: any note with 0 inbound links AND (not root README) or completely isolated (0 in & 0 out)
    readme_res = (vault_dir / 'README.md').resolve()
    orphan_notes = [
        p.relative_to(vault_dir).as_posix()
        for p in project_md_files
        if len(inbound[p.resolve()]) == 0 and (p.resolve() != readme_res or len(outbound[p.resolve()]) == 0)
    ]

    # Verify project MOC README.md links all 3 required Obsidian G4 deliverables
    readme_outbound = outbound.get(readme_res, set())
    missing_from_moc = [
        name
        for name in REQUIRED_VAULT_DOCS
        if (vault_dir / name).is_file() and (vault_dir / name).resolve() not in readme_outbound
    ]

    _add(
        'obsidian_zero_broken_wikilinks',
        len(broken_links) == 0,
        f'{len(broken_links)} broken wikilinks across {len(project_md_files)} notes ({total_links} links scanned)',
    )
    _add(
        'obsidian_zero_orphan_notes',
        len(orphan_notes) == 0,
        f'{len(orphan_notes)} orphan notes in {vault_dir.name}'
        + (f': {orphan_notes[:10]}' if orphan_notes else ''),
    )
    _add(
        'obsidian_moc_links_g4_deliverables',
        readme_res.is_file() and len(missing_from_moc) == 0 and all((vault_dir / n).is_file() for n in REQUIRED_VAULT_DOCS),
        'All G4 Obsidian notes linked from README.md'
        if not missing_from_moc and all((vault_dir / n).is_file() for n in REQUIRED_VAULT_DOCS)
        else f'Missing from README.md or disk: {missing_from_moc or [n for n in REQUIRED_VAULT_DOCS if not (vault_dir / n).is_file()]}',
    )

    all_passed = all(c['passed'] for c in criteria)
    return {
        'passed': all_passed,
        'criteria': criteria,
        'deliverables': deliverable_reports,
        'graph_health': {
            'vault_root': str(v_root),
            'project_dir': str(vault_dir),
            'markdown_notes': len(project_md_files),
            'total_wikilinks': total_links,
            'broken_wikilinks_count': len(broken_links),
            'broken_wikilinks': broken_links[:25],
            'orphan_notes_count': len(orphan_notes),
            'orphan_notes': orphan_notes[:25],
            'missing_from_moc': missing_from_moc,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Verify Gate G4 closure and Obsidian graph health.')
    parser.add_argument('--repo-root', type=Path, default=REPO_ROOT, help='Repository root path.')
    parser.add_argument('--vault-dir', type=Path, default=DEFAULT_VAULT_PROJECT_DIR, help='Obsidian project folder.')
    parser.add_argument('--vault-root', type=Path, default=None, help='Optional Obsidian vault root (auto-detected).')
    parser.add_argument('--json', action='store_true', help='Print structured JSON report.')
    args = parser.parse_args(argv)

    result = verify_g4_closure(repo_root=args.repo_root, vault_dir=args.vault_dir, vault_root=args.vault_root)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for item in result['criteria']:
            tag = 'PASS' if item['passed'] else 'FAIL'
            print(f"[{tag}] {item['name']}: {item['detail']}")

    if result['passed']:
        print('G4_CLOSURE_OK')
        return 0
    print('G4_CLOSURE_INCOMPLETE')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
