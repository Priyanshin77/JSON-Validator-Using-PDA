#!/usr/bin/env python3
"""
json_pda.py - JSON validator built around a deterministic pushdown automaton.

Architecture (two layers)
-------------------------
1. Lexer  (DFA)  : characters -> tokens. Strings, numbers and the literals
                   true/false/null are *regular*, so a finite automaton is
                   the right tool. Tracks offset, line and column.
2. Parser (DPDA) : tokens -> accept/reject. Nesting of { } and [ ] is
                   *context-free*, so this is where the stack is needed.

Formal definition of the parser PDA  M = (Q, Sigma, Gamma, delta, q0, Z0, F)
---------------------------------------------------------------------------
Q      = {V, A0, K0, K, C, N, ACCEPT}
           V   expect a value
           A0  just after '['  : a value or ']'
           K0  just after '{'  : a string key or '}'
           K   after ',' in an object : a string key only
           C   after a key     : ':'
           N   after a value   : ',' or the matching closer (or end of input)
Sigma  = token types {LBRACE, RBRACE, LBRACKET, RBRACKET, COMMA, COLON,
                      STRING, NUMBER, TRUE, FALSE, NULL, EOF}
Gamma  = {Z (bottom marker), O (open object), A (open array)}
q0     = V            Z0 = Z            F = {ACCEPT}
delta  = TABLE below (deterministic: at most one move per state/token/top).

Acceptance is by final state: the only move into ACCEPT is
(N, EOF, top=Z), i.e. input finished, one complete value read, stack empty.

Extension (noted honestly): each stack entry also remembers the token that
opened it, so errors can say "unclosed `{` opened at line 1, col 5".
This does not change which strings are accepted.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Iterator, Optional

# --------------------------------------------------------------------------
# Errors and tokens
# --------------------------------------------------------------------------


class JSONError(Exception):
    def __init__(self, message: str, offset: int, line: int, col: int):
        super().__init__(message)
        self.message, self.offset, self.line, self.col = message, offset, line, col

    def __str__(self) -> str:
        return f"{self.message} at line {self.line}, col {self.col} (offset {self.offset})"


@dataclass(frozen=True)
class Token:
    type: str
    text: str
    offset: int
    line: int
    col: int


# --------------------------------------------------------------------------
# Layer 1: lexer (DFA)
# --------------------------------------------------------------------------

WS = " \t\n\r"
DIGITS = "0123456789"
HEX = "0123456789abcdefABCDEF"
PUNCT = {"{": "LBRACE", "}": "RBRACE", "[": "LBRACKET", "]": "RBRACKET",
         ",": "COMMA", ":": "COLON"}
LITERALS = {"true": "TRUE", "false": "FALSE", "null": "NULL"}


def _build_number_dfa() -> dict:
    """number = -? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?

    States: S start, M after '-', Z after a lone 0, I integer digits,
            D after '.', F fraction digits, E after e/E, G after exp sign,
            X exponent digits.   Accepting: Z I F X
    """
    d = {("S", "-"): "M", ("S", "0"): "Z", ("M", "0"): "Z"}
    for c in "123456789":
        d[("S", c)] = "I"
        d[("M", c)] = "I"
    for c in DIGITS:
        d[("I", c)] = "I"
        d[("D", c)] = "F"
        d[("F", c)] = "F"
        d[("E", c)] = "X"
        d[("G", c)] = "X"
        d[("X", c)] = "X"
    for s in "ZIF":
        d[(s, "e")] = d[(s, "E")] = "E"
    for s in "ZI":
        d[(s, ".")] = "D"
    d[("E", "+")] = d[("E", "-")] = "G"
    return d


NUM_DFA = _build_number_dfa()
NUM_ACCEPT = set("ZIFX")
NUM_HINT = {"M": "expected a digit after '-'", "D": "expected a digit after '.'",
            "E": "expected a digit or sign in exponent", "G": "expected a digit in exponent"}


class Lexer:
    def __init__(self, text: str):
        self.text = text
        self.i = 0
        self.line = 1
        self.line_start = 0

    def _err(self, msg: str, offset: int) -> JSONError:
        return JSONError(msg, offset, self.line, offset - self.line_start + 1)

    def _tok(self, typ: str, text: str, start: int) -> Token:
        return Token(typ, text, start, self.line, start - self.line_start + 1)

    def tokens(self) -> Iterator[Token]:
        text, n = self.text, len(self.text)
        while True:
            while self.i < n and text[self.i] in WS:
                if text[self.i] == "\n":
                    self.line += 1
                    self.line_start = self.i + 1
                self.i += 1
            if self.i >= n:
                yield self._tok("EOF", "", n)
                return
            ch = text[self.i]
            if ch in PUNCT:
                yield self._tok(PUNCT[ch], ch, self.i)
                self.i += 1
            elif ch == '"':
                yield self._string()
            elif ch == "-" or ch in DIGITS:
                yield self._number()
            elif ch.isascii() and ch.isalpha():
                yield self._literal()
            else:
                raise self._err(f"unexpected character {ch!r}", self.i)

    def _string(self) -> Token:
        text, n, start = self.text, len(self.text), self.i
        i = start + 1
        while True:
            if i >= n:
                raise self._err("unterminated string", start)
            c = text[i]
            if c == '"':
                i += 1
                break
            if c == "\\":
                if i + 1 >= n:
                    raise self._err("unterminated string", start)
                e = text[i + 1]
                if e == "u":
                    digits = text[i + 2:i + 6]
                    if len(digits) < 4 or any(h not in HEX for h in digits):
                        raise self._err("invalid \\u escape (needs 4 hex digits)", i)
                    i += 6
                elif e in '"\\/bfnrt':
                    i += 2
                else:
                    raise self._err(f"invalid escape '\\{e}'", i)
            elif ord(c) < 0x20:
                raise self._err(f"unescaped control character {c!r} in string", i)
            else:
                i += 1
        tok = self._tok("STRING", text[start:i], start)
        self.i = i
        return tok

    def _number(self) -> Token:
        text, n, start = self.text, len(self.text), self.i
        state, i = "S", start
        while i < n and (state, text[i]) in NUM_DFA:
            state = NUM_DFA[(state, text[i])]
            i += 1
        if state not in NUM_ACCEPT:
            raise self._err(f"invalid number: {NUM_HINT[state]}", i)
        if state == "Z" and i < n and text[i] in DIGITS:
            raise self._err("invalid number: leading zeros are not allowed", start)
        tok = self._tok("NUMBER", text[start:i], start)
        self.i = i
        return tok

    def _literal(self) -> Token:
        text, n, start = self.text, len(self.text), self.i
        i = start
        while i < n and text[i].isascii() and text[i].isalpha():
            i += 1
        word = text[start:i]
        if word not in LITERALS:
            raise self._err(f"invalid literal '{word}' (expected true, false or null)", start)
        tok = self._tok(LITERALS[word], word, start)
        self.i = i
        return tok


# --------------------------------------------------------------------------
# Layer 2: the pushdown automaton
# --------------------------------------------------------------------------

SCALARS = ("STRING", "NUMBER", "TRUE", "FALSE", "NULL")
VALUE_STARTS = ("LBRACE", "LBRACKET") + SCALARS
CLOSERS = ("RBRACE", "RBRACKET")

# (state, token type, stack top or "*") -> (next state, stack op)
# stack op: None | ("push", symbol) | ("pop", None)
TABLE: dict = {}


def _add(state, tok, top, nxt, op=None):
    TABLE[(state, tok, top)] = (nxt, op)


for _s in ("V", "A0"):
    _add(_s, "LBRACE", "*", "K0", ("push", "O"))
    _add(_s, "LBRACKET", "*", "A0", ("push", "A"))
    for _t in SCALARS:
        _add(_s, _t, "*", "N")
_add("A0", "RBRACKET", "A", "N", ("pop", None))
_add("K0", "STRING", "*", "C")
_add("K0", "RBRACE", "O", "N", ("pop", None))
_add("K", "STRING", "*", "C")
_add("C", "COLON", "*", "V")
_add("N", "COMMA", "O", "K")
_add("N", "COMMA", "A", "V")
_add("N", "RBRACE", "O", "N", ("pop", None))
_add("N", "RBRACKET", "A", "N", ("pop", None))
_add("N", "EOF", "Z", "ACCEPT")

STACK_CHAR = {"Z": "Z", "O": "{", "A": "["}
DISPLAY = {"LBRACE": "`{`", "RBRACE": "`}`", "LBRACKET": "`[`", "RBRACKET": "`]`",
           "COMMA": "`,`", "COLON": "`:`", "EOF": "end of input"}
ORDER = ["COMMA", "COLON", "RBRACE", "RBRACKET", "EOF"]


def _join(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def _describe_found(tok: Token) -> str:
    if tok.type in DISPLAY:
        return DISPLAY[tok.type]
    if tok.type == "STRING":
        t = tok.text if len(tok.text) <= 22 else tok.text[:20] + '..."'
        return f"string {t}"
    if tok.type == "NUMBER":
        return f"number {tok.text}"
    return f"`{tok.text}`"


def _describe_expected(state: str, toks: list) -> str:
    s, names = set(toks), []
    if set(VALUE_STARTS) <= s:
        names.append("a value")
        s -= set(VALUE_STARTS)
    elif state in ("K0", "K") and "STRING" in s:
        names.append("a string key")
        s.discard("STRING")
    names += [DISPLAY[t] for t in ORDER if t in s]
    return _join(names)


def _fmt(stack: list) -> str:
    return "".join(STACK_CHAR[sym] for sym, _ in stack)


def _parse_error(state: str, tok: Token, stack: list) -> JSONError:
    top, opener = stack[-1]
    expected = [t for (s, t, tp) in TABLE if s == state and tp in (top, "*")]
    found = _describe_found(tok)
    if tok.type in CLOSERS and top == "Z":
        msg = f"unexpected {found}: nothing is open to close"
    else:
        msg = f"unexpected {found}, expected {_describe_expected(state, expected)}"
        if tok.type == "EOF" and len(stack) > 1:
            sym, o = stack[-1]
            msg += f"; unclosed `{STACK_CHAR[sym]}` opened at line {o.line}, col {o.col}"
            if len(stack) > 2:
                msg += f" (+{len(stack) - 2} more unclosed)"
        elif tok.type in CLOSERS and opener is not None:
            msg += (f" (innermost open `{STACK_CHAR[top]}` was opened at "
                    f"line {opener.line}, col {opener.col})")
    return JSONError(msg, tok.offset, tok.line, tok.col)


@dataclass
class Step:
    index: int
    state: str
    token: Token
    stack_before: str
    action: str
    next_state: str
    stack_after: str


@dataclass
class Result:
    ok: bool
    error: Optional[JSONError] = None
    trace: list = field(default_factory=list)


def _op_text(op) -> str:
    if op is None:
        return "-"
    return f"push {STACK_CHAR[op[1]]}" if op[0] == "push" else "pop"


def validate(text: str, trace: bool = False) -> Result:
    """Run the PDA over `text`. Never raises on bad JSON; returns a Result."""
    stack = [("Z", None)]
    state = "V"
    steps: list = []
    try:
        for tok in Lexer(text).tokens():
            top = stack[-1][0]
            rule = TABLE.get((state, tok.type, top)) or TABLE.get((state, tok.type, "*"))
            if rule is None:
                raise _parse_error(state, tok, stack)
            nxt, op = rule
            before = _fmt(stack) if trace else ""
            if op is not None:
                if op[0] == "push":
                    stack.append((op[1], tok))
                else:
                    stack.pop()
            if trace:
                steps.append(Step(len(steps) + 1, state, tok, before,
                                  _op_text(op), nxt, _fmt(stack)))
            state = nxt
            if state == "ACCEPT":
                return Result(True, None, steps)
    except JSONError as e:
        return Result(False, e, steps)
    raise RuntimeError("unreachable: token stream ended without EOF")


# --------------------------------------------------------------------------
# Presentation helpers and CLI
# --------------------------------------------------------------------------


def format_table() -> str:
    lines = [f"{'state':<6} {'token':<9} {'top':<4} {'-> next':<8} stack op"]
    for (s, t, top), (nxt, op) in TABLE.items():
        lines.append(f"{s:<6} {t:<9} {top:<4} {nxt:<8} {_op_text(op)}")
    return "\n".join(lines)


def format_trace(steps: list) -> str:
    lines = [f"{'#':>3}  {'state':<6} {'token':<16} {'stack (bottom->top)':<20} move"]
    for s in steps:
        t = s.token
        label = t.type if t.type in DISPLAY else f"{t.type}:{t.text[:8]}"
        lines.append(f"{s.index:>3}  {s.state:<6} {label:<16} {s.stack_before:<20} "
                     f"{s.action} -> {s.next_state}  [{s.stack_after}]")
    return "\n".join(lines)


def show_context(text: str, err: JSONError) -> str:
    lines = text.split("\n")
    src = lines[err.line - 1] if err.line - 1 < len(lines) else ""
    return f"  {src}\n  {' ' * (err.col - 1)}^"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Validate JSON with a pushdown automaton.")
    ap.add_argument("file", nargs="?", help="JSON file ('-' or omitted: stdin)")
    ap.add_argument("-s", "--string", help="validate this string instead of a file")
    ap.add_argument("--trace", action="store_true", help="print state/token/stack per step")
    ap.add_argument("--table", action="store_true", help="print the PDA transition table")
    args = ap.parse_args(argv)
    if args.table:
        print(format_table())
        return 0
    if args.string is not None:
        text = args.string
    elif args.file and args.file != "-":
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    res = validate(text, trace=args.trace)
    if args.trace:
        print(format_trace(res.trace))
    if res.ok:
        print("valid JSON")
        return 0
    print(f"INVALID: {res.error}")
    print(show_context(text, res.error))
    return 1


if __name__ == "__main__":
    sys.exit(main())
