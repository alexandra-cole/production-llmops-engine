"""Recompile Tailwind utilities used by src/templates/cockpit.html and inline
them between the TAILWIND:BEGIN / TAILWIND:END markers.

    npx tailwindcss@3 -c scripts/ui/tailwind.config.js -i scripts/ui/input.css -o /tmp/tw.css --minify
    python scripts/ui/build_css.py /tmp/tw.css
"""
import re
import sys
from pathlib import Path

page = Path("src/templates/cockpit.html")
css = Path(sys.argv[1]).read_text()
html = page.read_text()
html = re.sub(r"/\*TAILWIND:BEGIN\*/.*?/\*TAILWIND:END\*/",
              lambda _: f"/*TAILWIND:BEGIN*/{css}/*TAILWIND:END*/", html, flags=re.S)
page.write_text(html)
print(f"inlined {len(css):,} bytes of CSS")
