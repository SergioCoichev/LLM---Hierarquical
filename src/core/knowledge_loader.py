"""Knowledge base loader — reads .txt files from domain folders."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class KnowledgeLoader:
    """Load and cache knowledge documents from a directory tree.

    Expected layout::

        knowledge/
          finance/
            duration.txt
            valor_presente.txt
          credit_risk/
            pd.txt
            ...
    """

    def __init__(self, knowledge_dir: str | Path) -> None:
        self._root = Path(knowledge_dir)
        if not self._root.is_dir():
            raise FileNotFoundError(f"Knowledge directory not found: {self._root}")
        self._cache: dict[str, dict[str, str]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_domain(self, domain: str) -> dict[str, str]:
        """Return ``{filename: content}`` for every .txt in *domain* subfolder."""
        if domain in self._cache:
            return self._cache[domain]

        domain_dir = self._root / domain
        if not domain_dir.is_dir():
            logger.warning("Domain directory not found: %s", domain_dir)
            return {}

        docs: dict[str, str] = {}
        for txt_file in sorted(domain_dir.glob("*.txt")):
            try:
                docs[txt_file.name] = txt_file.read_text(encoding="utf-8")
                logger.debug("Loaded %s/%s (%d chars)", domain, txt_file.name, len(docs[txt_file.name]))
            except OSError as exc:
                logger.error("Failed to read %s: %s", txt_file, exc)

        self._cache[domain] = docs
        logger.info("Loaded %d documents for domain '%s'", len(docs), domain)
        return docs

    def get_all_text(self, domain: str) -> str:
        """Return the concatenated text of all documents in *domain*."""
        docs = self.load_domain(domain)
        return "\n\n---\n\n".join(docs.values())

    def list_domains(self) -> list[str]:
        """Return the names of all domain subfolders."""
        return sorted(d.name for d in self._root.iterdir() if d.is_dir())
