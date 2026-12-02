import bottle
import pytest
import wsgiref.util
import wsgiref.validate
from .tools import tob, wsgistr


class SomeError(Exception):
    pass


@pytest.fixture
def wsgiapp():
    app = bottle.app.push()
    yield wsgiref.validate.validator(app)
    bottle.app.pop()


def urlopen(wsgiapp, path, method='GET', post='', env=None):
    result = {'code':0, 'status':'error', 'header':{}, 'body':tob('')}
    def start_response(status, header, exc_info=None):
        result['code'] = int(status.split()[0])
        result['status'] = status.split(None, 1)[-1]
        for name, value in header:
            name = name.title()
            if name in result['header']:
                result['header'][name] += ', ' + value
            else:
                result['header'][name] = value
    env = env if env else {}
    wsgiref.util.setup_testing_defaults(env)
    env['REQUEST_METHOD'] = wsgistr(method.upper().strip())
    env['PATH_INFO'] = wsgistr(path)
    env['QUERY_STRING'] = wsgistr('')
    if post:
        env['REQUEST_METHOD'] = 'POST'
        env['CONTENT_LENGTH'] = str(len(tob(post)))
        env['wsgi.input'].write(tob(post))
        env['wsgi.input'].seek(0)
    response = wsgiapp(env, start_response)
    for part in response:
        try:
            result['body'] += part
        except TypeError:
            raise TypeError('WSGI app yielded non-byte object %s', type(part))
    if hasattr(response, 'close'):
        response.close()
        del response
    return result


class TestAppException:

    def test_no_exc(self, wsgiapp):
        @bottle.route('/')
        def test(): return 'test'
        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob('test')

    def test_memory_error(self, wsgiapp):
        @bottle.route('/')
        def test(): raise MemoryError
        with pytest.raises(MemoryError):
            urlopen(wsgiapp, "/")

    def test_system_Exit(self, wsgiapp):
        @bottle.route('/')
        def test(): raise SystemExit
        with pytest.raises(SystemExit):
            urlopen(wsgiapp, "/")

    def test_other_error(self, wsgiapp):
        @bottle.route('/')
        def test(): raise SomeError
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert tob('SomeError') in r['body']

    def test_noncatched_error(self, wsgiapp):
        @bottle.route('/')
        def test(): raise SomeError
        bottle.request.environ['exc_info'] = None
        bottle.app[-1].catchall = False
        with pytest.raises(SomeError):
            urlopen(wsgiapp, "/")
        bottle.app[-1].catchall = True
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert tob('SomeError') in r['body']
