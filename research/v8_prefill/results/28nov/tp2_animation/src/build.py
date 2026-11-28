# Assemble the two animation pages from src/: shared CSS + shared player engine + page template.
import pathlib
src = pathlib.Path(__file__).parent
css, eng = (src / 'shared.css').read_text(), (src / 'engine.js').read_text()
for name, out in (('decode.html', 'decode_cycle.html'), ('prefill.html', 'prefill_32k.html')):
    page = (src / name).read_text().replace('/*%%CSS%%*/', css).replace('//%%ENGINE%%', eng)
    assert '%%' not in page, name
    (src.parent / out).write_text(page)
    print('wrote', out, len(page))
