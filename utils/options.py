"""Shared option-symbol parsing utilities."""


def parse_occ_ticker(occ_symbol: str) -> str:
    """Return the underlying ticker from an OCC option symbol.

    OCC format: <TICKER><YYMMDD><C|P><8-digit-strike>
    The ticker is the leading alphabetic characters.
    """
    i = 0
    while i < len(occ_symbol) and occ_symbol[i].isalpha():
        i += 1
    return occ_symbol[:i]
