"""Conservative presentation normalization, never an injection security boundary."""
from html.parser import HTMLParser
import re
import unicodedata

from markdown_it import MarkdownIt


class EmptyEditorialText(ValueError):
    """The input has no textual editorial representation."""


def literal(text):
    # Canonical escapes preserve literal Markdown syntax on subsequent passes.
    text = re.sub(r'([\\*`<])', r'\\\1', text)
    # Intraword underscores can belong to names/handles and are not emphasis.
    text = re.sub(r'(?<!\w)_|_(?!\w)', r'\\_', text)
    return re.sub(r'&(?=#?\w+;)', '&amp;', text)


class VisibleHTML(HTMLParser):
    """Remove known presentation tags, retaining text and unknown markup as data."""
    INLINE = {'b','strong','i','em','u','s','span','a','small','big','font','mark','sub','sup'}
    BLOCK = {'p','div','br','hr','h1','h2','h3','h4','h5','h6','ul','ol','li',
             'table','thead','tbody','tfoot','tr','td','th','blockquote','section','article','pre'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append('\n')
        elif tag not in self.INLINE:
            self.parts.append(literal(self.get_starttag_text()))

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self.parts.append('\n')
        elif tag not in self.INLINE:
            self.parts.append(literal('</'+tag+'>'))

    def handle_data(self, data):
        self.parts.append(literal(data))

    def handle_comment(self, data):
        # Do not silently hide source claims/instructions in comments.
        self.parts.append(' '+literal(data)+' ')

    def handle_decl(self, decl):
        self.parts.append(literal('<!'+decl+'>'))


def citation(state, silent):
    """Only attached short numeric references or consecutive reference clusters."""
    start = state.pos
    found = re.match(r'(?:\[\d{1,3}\])+', state.src[start:])
    if not found:
        return False
    value = found.group()
    attached = start > 0 and (state.src[start-1].isalnum() or state.src[start-1] in '.!?;:)')
    if not attached and value.count('[') < 2:
        return False
    if not silent:
        state.push('citation', '', 0)
    state.pos += len(value)
    return True


class TextNormalizer:
    version = 'presentation-v2:nfc:commonmark:visible-html:attached-numeric-citations:line-boundaries'

    def __init__(self):
        self.parser = MarkdownIt('commonmark', {'html': True})
        self.parser.inline.ruler.before('link', 'citation', citation)

    def _html(self, content):
        parser = VisibleHTML()
        parser.feed(content)
        parser.close()
        visible = ''.join(parser.parts)
        # HTML block text may itself contain attached citation markers. Treat
        # them consistently on the first pass, without reparsing literal markup.
        return self._inline(self.parser.parseInline(visible)[0].children or [])

    def _inline(self, tokens):
        parts, links = [], []
        for token in tokens:
            if token.type == 'text':
                parts.append(literal(token.content))
            elif token.type in {'softbreak','hardbreak'}:
                parts.append('\n')
            elif token.type == 'code_inline':
                # Code can quote significant literal syntax; retain its enclosure.
                runs = re.findall(r'`+', token.content)
                fence = '`' * (1+max(map(len,runs),default=0))
                content = token.content
                padding = ' ' if content.startswith('`') or content.endswith('`') else ''
                parts.append(fence+padding+content+padding+fence)
            elif token.type == 'html_inline':
                parts.append(self._html(token.content))
            elif token.type == 'link_open':
                links.append((token.attrGet('href'), token.attrGet('title'), len(parts)))
            elif token.type == 'link_close':
                href,title,start = links.pop()
                if href and ''.join(parts[start:]) != href:
                    parts.append(' ('+literal(href)+')')
                if title:
                    parts.append(' "'+literal(title)+'"')
            elif token.type == 'image':
                parts.append(self._inline(token.children or [])+' ('+literal(token.attrGet('src') or '')+')')
            # Emphasis wrappers and citation tokens carry no factual text.
        return ''.join(parts)

    def normalize(self, text):
        if not isinstance(text, str):
            raise TypeError('Article text must be a string')
        tokens = self.parser.parse(unicodedata.normalize('NFC', text))
        parts, lists = [], []
        for token in tokens:
            if token.type == 'inline':
                parts.append(self._inline(token.children or []))
            elif token.type == 'html_block':
                parts.append(self._html(token.content))
            elif token.type in {'fence','code_block'}:
                # Preserve literal examples rather than treating code as authority.
                fence = '`' * max(3,1+max(map(len,re.findall(r'`+',token.content)),default=0))
                content = token.content
                parts.append('\n'+fence+'\n'+content+('' if content.endswith('\n') else '\n')+fence+'\n')
            elif token.type == 'ordered_list_open':
                lists.append(int(token.attrGet('start') or 1))
            elif token.type == 'bullet_list_open':
                lists.append(None)
            elif token.type in {'ordered_list_close','bullet_list_close'}:
                lists.pop()
            elif token.type == 'list_item_open' and lists and lists[-1] is not None:
                parts.append(str(lists[-1])+'. ')
                lists[-1] += 1
            elif token.type == 'blockquote_open':
                parts.append('"')
            elif token.type == 'blockquote_close':
                if parts and parts[-1] == '\n':
                    parts.pop()
                parts.append('"\n')
            elif token.type in {'paragraph_close','heading_close'}:
                parts.append('\n')
            elif token.type.endswith('_close') or token.type == 'hr':
                parts.append(' ')
        # Keep code-block line structure intact. Else collapse presentation whitespace.
        rendered = ''.join(parts)
        if any(t.type in {'fence','code_block'} for t in tokens):
            rendered = '\n'.join(line.rstrip() for line in rendered.strip().splitlines())
        else:
            # Keep one line boundary for language segmentation, quotations and
            # distinct facts; collapse only redundant blank lines and spacing.
            rendered = '\n'.join(' '.join(line.split()) for line in rendered.splitlines() if line.strip())
        rendered = unicodedata.normalize('NFC', rendered)
        if not rendered.strip():
            raise EmptyEditorialText('No textual content remains after presentation normalization')
        return rendered
