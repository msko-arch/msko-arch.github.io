import json as _json, time as _time, traceback as _tb
_NB = _json.load(open('notebook.ipynb'))


def cell_src(i):
    return ''.join(_NB['cells'][i]['source'])


def RUN(idxs, stop=True, quiet=False, patches=None):
    """Re-run notebook cells in this kernel's globals, in order. patches: {i: [(old, new), ...]}"""
    import builtins, io, contextlib
    g = globals() if '__main__' not in globals().get('__name__', '') else globals()
    for i in idxs:
        c = _NB['cells'][i]
        src = ''.join(c['source'])
        for old, new in (patches or {}).get(i, []):
            if old not in src:
                raise ValueError('patch text not found in cell %d: %r' % (i, old[:60]))
            src = src.replace(old, new)
        d = c.get('metadata', {}).get('run', {}).get('description', '')
        t = _time.time()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, 'cell%d' % i, 'exec'), _REPLAY_G)
            out = buf.getvalue()
            print('### cell %d (%.0f s) %s' % (i, _time.time() - t, d))
            if not quiet and out.strip():
                print('\n'.join(out.strip().split('\n')[-12:]))
        except Exception as e:
            print('### cell %d FAILED: %s' % (i, d))
            print(buf.getvalue()[-1500:])
            _tb.print_exc(limit=3)
            if stop:
                raise
