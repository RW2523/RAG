"""CSV and XLSX: pandas + openpyxl; structured table blocks + text rendering."""
from rag.models import DocumentUnit, DocType, TableBlock
from adapters.parsers.base import doc_unit

try:
    import pandas as pd
    from io import BytesIO
    PANDAS_AVAILABLE = True
except ImportError:
    pd = None
    PANDAS_AVAILABLE = False


def parse_csv(data: bytes) -> list[DocumentUnit]:
    if not PANDAS_AVAILABLE:
        return [doc_unit(data.decode("utf-8", errors="replace"), doc_type=DocType.TABLE)]
    try:
        df = pd.read_csv(BytesIO(data))
        headers = list(df.columns.astype(str))
        rows = df.fillna("").astype(str).values.tolist()
        table = TableBlock(headers=headers, rows=rows)
        text = df.to_string()
        return [doc_unit(text, tables=[table], doc_type=DocType.TABLE)]
    except Exception:
        return [doc_unit(data.decode("utf-8", errors="replace"), doc_type=DocType.TABLE)]


def parse_xlsx(data: bytes) -> list[DocumentUnit]:
    if not PANDAS_AVAILABLE:
        return [doc_unit("", doc_type=DocType.TABLE)]
    try:
        xl = pd.ExcelFile(BytesIO(data), engine="openpyxl")
        units = []
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            headers = list(df.columns.astype(str))
            rows = df.fillna("").astype(str).values.tolist()
            table = TableBlock(headers=headers, rows=rows)
            text = f"Sheet: {sheet}\n" + df.to_string()
            units.append(doc_unit(text, tables=[table], metadata={"sheet": sheet}, doc_type=DocType.TABLE))
        return units if units else [doc_unit("", doc_type=DocType.TABLE)]
    except Exception:
        return [doc_unit("", doc_type=DocType.TABLE)]
