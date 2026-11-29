import re

from pyRDDLGym.core.parser.parser import RDDLlex

OPENERS = {'LPAREN', 'LBRACK', 'LCURLY'}
CLOSERS = {'RPAREN', 'RBRACK', 'RCURLY'}
STARTERS = OPENERS | {'RCURLY', 'SEMI', 'COMMA'}
OPERANDS = CLOSERS | {'IDENT', 'VAR', 'ENUM_VAL', 'INTEGER', 'DOUBLE',
                      'TRUE', 'FALSE', 'POS_INF', 'NEG_INF'}
NO_SPACE_AFTER = {'LPAREN', 'LBRACK', 'UNDERSCORE', 'NOT', 'DOT', 'DOLLAR_SIGN'}
NO_SPACE_BEFORE = {'RPAREN', 'RBRACK', 'UNDERSCORE', 'COMMA', 'SEMI', 'DOT'}
KEYWORDS = {'IF', 'SWITCH', 'THEN', 'ELSE', 'CASE', 'OTHERWISE', 'DEFAULT'}
DECLARATION = re.compile(r'^(\t*)([^\s:/][^:]*?) : (\{.*)$')
WIDTH = 100
TAB = 4
BREAKS = {'THEN': 0, 'ELSE': 0, 'AND': 1, 'OR': 1, 'AMPERSAND': 1, 'IMPLY': 1,
          'EQUIV': 1, 'PLUS': 1, 'MINUS': 1, 'TIMES': 1, 'DIV': 1, 'COMP_EQUAL': 1,
          'NEQ': 1, 'LESS': 1, 'LESSEQ': 1, 'GREATER': 1, 'GREATEREQ': 1}


def _tokens(text):
    '''The tokens of the RDDL text, with the text of each.'''
    lexer = RDDLlex()
    lexer.build()
    lexer.input(text)
    return [(tok, text[tok.lexpos:lexer._lexer.lexpos]) for tok in lexer()]


def _align(lines):
    '''Aligns the colons of runs of declarations, e.g. in the pvariables block.'''
    runs, run = [], []
    for (i, line) in enumerate(lines + ['']):
        match = DECLARATION.match(line)
        if match and (not run or match.group(1) == run[0][1].group(1)):
            run.append((i, match))
        else:
            runs.append(run)
            run = [(i, match)] if match else []
    for run in runs:
        width = max((len(match.group(2)) for (_, match) in run), default=0)
        for (i, match) in run:
            lines[i] = f'{match.group(1)}{match.group(2).ljust(width)} : {match.group(3)}'
    return lines


def _wrap(text, width):
    '''Breaks each line longer than the width once.'''
    (lines, prev, depth) = ({}, None, 0)
    for (tok, word) in _tokens(text):
        start = text.rfind('\n', 0, tok.lexpos) + 1
        if start not in lines:
            (lines[start], depth) = ([None, []], 0)
        elif prev.type == 'COMMA':
            lines[start][1].append((depth, 2, tok.lexpos))
        elif tok.type in BREAKS and (
                tok.type not in ('MINUS', 'PLUS') or prev.type in OPERANDS):
            lines[start][1].append((depth, BREAKS[tok.type], tok.lexpos))
        lines[start][0] = tok.lexpos + len(word)
        depth += (tok.type in OPENERS) - (tok.type in CLOSERS)
        prev = tok

    breaks = []
    for (start, (end, candidates)) in lines.items():
        length = lambda pos: len(text[start:pos].rstrip().expandtabs(TAB))
        if length(end) <= width or not candidates or DECLARATION.match(text[start:end]):        
            best = min((depth, kind) for (depth, kind, _) in candidates)
            options = [pos for (depth, kind, pos) in candidates if (depth, kind) == best]
            fitting = [pos for pos in options if length(pos) <= width]
            breaks.append(fitting[-1] if fitting else options[0])
    for pos in sorted(breaks, reverse=True):
        text = text[:pos] + '\n' + text[pos:]
    return text


def format_rddl(text: str, width: int=WIDTH) -> str:
    '''Formats the RDDL text of a domain, non-fluents or instance.'''
    formatted = _layout(text)
    while (wrapped := _wrap(formatted, width)) != formatted:
        formatted = _layout(wrapped)
    return formatted


def _layout(text):
    '''Indents the text, spaces its tokens and aligns its declarations.'''
    tokens = _tokens(text)
    (lines, line, indent) = ([], '', None)
    (stack, prev, unary, pos) = ([], None, False, 0)
    for (tok, word) in tokens + [(None, '')]:

        # a line inside a bracket is indented once more than the bracket's line
        frame = stack[-1] if stack else None
        depth = frame['indent'] + 1 if frame else 0
        cont = prev is not None and prev.type not in STARTERS and (
            frame is None or frame['new line'])

        # comments and line breaks between tokens
        gap = text[pos:len(text) if tok is None else tok.lexpos]
        for (i, segment) in enumerate(gap.split('\n')):
            if i:
                if line or (lines and lines[-1]):
                    lines.append('\t' * indent + line if line else '')
                (line, indent) = ('', None)
            segment = segment.strip()
            if segment:
                indent = depth + cont if indent is None else indent
                line += (' ' if line else '') + segment
        if tok is None:
            break

        # the token and the space before it
        t = tok.type
        if prev is not None and prev.type in OPENERS and frame:
            frame['new line'] = indent is None
        if indent is None:
            indent = (frame['indent'] if frame else 0) if t in CLOSERS else depth + cont
        elif line:
            p = prev.type
            tight = bool(frame) and frame['tight']
            if p in NO_SPACE_AFTER or t in NO_SPACE_BEFORE or unary:
                space = False
            elif p == 'LCURLY' or t in ('RCURLY', 'COLON'):
                space = not tight
            elif t in ('LPAREN', 'LBRACK'):
                space = not (isinstance(prev.value, str) and prev.value[:1].isalpha()
                             and p not in KEYWORDS)
            else:
                space = True
            line += ' ' if space else ''
        line += word

        # the nesting of brackets after the token, e.g. tight sum_{?x: t} or { a, b }
        if t in OPENERS:
            stack.append({'indent': indent, 'new line': False, 'tight':
                          t == 'LCURLY' and prev is not None and prev.type == 'UNDERSCORE'})
        elif t in CLOSERS and stack:
            stack.pop()
        unary = t in ('MINUS', 'PLUS') and (prev is None or prev.type not in OPERANDS)
        (prev, pos) = (tok, tok.lexpos + len(word))
    if line:
        lines.append('\t' * indent + line)
    while lines and not lines[-1]:
        lines.pop()
    formatted = '\n'.join(_align(lines)) + '\n'

    # formatting changes only white space
    if [(tok.type, tok.value) for (tok, _) in _tokens(formatted)] != \
       [(tok.type, tok.value) for (tok, _) in tokens]:
        raise ValueError('Formatting would change the RDDL tokens, so it was not done.')
    return formatted
