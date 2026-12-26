"""Source adapters that produce :class:`~regllm.schema.Provision` objects."""

from regllm.sources.australia import FrlAdapter
from regllm.sources.base import SourceAdapter
from regllm.sources.brazil import BcbAdapter, CvmFilesAdapter, PlanaltoAdapter
from regllm.sources.documents import DocumentFilesAdapter, DocumentSource, FetchedPagesAdapter
from regllm.sources.ecfr import EcfrAdapter, EcfrSelection
from regllm.sources.eurlex import EurLexAdapter
from regllm.sources.fca import FcaHandbookAdapter
from regllm.sources.india import IndiaCodeAdapter
from regllm.sources.japan import EgovAdapter
from regllm.sources.legislation_uk import UkLegislationAdapter
from regllm.sources.lexcore import LexcoreCorpusAdapter
from regllm.sources.local import LocalTextAdapter
from regllm.sources.mas import MasAdapter
from regllm.sources.registry import SOURCES, SourceOptions, SourceSpec, create_adapter
from regllm.sources.sg_statutes import SgStatutesAdapter

__all__ = [
    "SOURCES",
    "BcbAdapter",
    "CvmFilesAdapter",
    "DocumentFilesAdapter",
    "DocumentSource",
    "EcfrAdapter",
    "EgovAdapter",
    "EcfrSelection",
    "EurLexAdapter",
    "FcaHandbookAdapter",
    "FetchedPagesAdapter",
    "FrlAdapter",
    "IndiaCodeAdapter",
    "LexcoreCorpusAdapter",
    "LocalTextAdapter",
    "MasAdapter",
    "PlanaltoAdapter",
    "SgStatutesAdapter",
    "SourceAdapter",
    "SourceOptions",
    "SourceSpec",
    "UkLegislationAdapter",
    "create_adapter",
]
