from html.parser import HTMLParser
import re

class _Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip = 0            # depth inside <script> / <style>
        self._buf  = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ('script','style'):
            self._skip += 1
        elif t in ('br',):
            self._buf.append('\n')
        elif t in ('p','div','li','tr','h1','h2','h3','h4'):
            self._buf.append('\n')

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ('script','style'):
            self._skip = max(0, self._skip-1)
        elif t in ('p','div','li','tr','h1','h2','h3','h4'):
            self._buf.append('\n')

    def handle_data(self, data):
        if self._skip == 0:
            self._buf.append(data)

    def text(self) -> str:
        s = ''.join(self._buf)
        s = s.replace('\xa0',' ')
        s = re.sub(r'[ \t]+', ' ', s)          # collapse spaces
        s = re.sub(r'\n[ \t]+', '\n', s)
        s = re.sub(r'\n{3,}', '\n\n', s)       # collapse >2 newlines
        return s.strip()

def html_to_text(html: str) -> str:
    p = _Extractor()
    p.feed(html or '')
    return p.text()