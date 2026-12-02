# -*- coding: utf-8 -*-
'''Everything returned by Bottle()._cast() MUST be WSGI compatiple.'''

import pytest
import bottle
import wsgiref
import wsgiref.util
import wsgiref.validate
from bottle import tob, touni
from .tools import tobs, wsgistr, multipart_environ

USING_UJSON = True

try:
    import ujson
except ImportError:
    USING_UJSON = False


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


def postmultipart(wsgiapp, path, fields, files):
    env = multipart_environ(fields, files)
    return urlopen(wsgiapp, path, method='POST', env=env)


class TestOutputFilter:
    ''' Tests for WSGI functionality, routing and output casting (decorators) '''

    def test_bytes(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: tob('test'))
        assert urlopen(wsgiapp, '/')['body'] == tob('test')

    def test_bytearray(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: map(tob, ['t', 'e', 'st']))
        assert urlopen(wsgiapp, '/')['body'] == tob('test')

    def test_tuple(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: ('t', 'e', 'st'))
        assert urlopen(wsgiapp, '/')['body'] == tob('test')

    def test_emptylist(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: [])
        assert urlopen(wsgiapp, '/')['body'] == tob('')

    def test_none(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: None)
        assert urlopen(wsgiapp, '/')['body'] == tob('')

    def test_illegal(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: 1234)
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert tob('Unhandled exception') in r['body']

    def test_error(self, wsgiapp):
        bottle.debug(True)
        bottle.app[-1].route('/')(lambda: 1/0)
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert tob('ZeroDivisionError') in r['body']

    def test_fatal_error(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test(): raise KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            assert urlopen(wsgiapp, '/')['code'] == 500

    def test_file(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: tobs('test'))
        assert urlopen(wsgiapp, '/')['body'] == tob('test')

    def test_unicode(self, wsgiapp):
        app = bottle.app[-1]
        app.route('/')(lambda: touni('äöüß'))
        assert urlopen(wsgiapp, '/')['body'] == tob(touni('äöüß').encode('utf8'))

        app.route('/')(lambda: [touni('äö'), touni('üß')])
        assert urlopen(wsgiapp, '/')['body'] == tob(touni('äöüß').encode('utf8'))

        @app.route('/')
        def test5():
            bottle.response.content_type='text/html; charset=iso-8859-15'
            return touni('äöüß')
        assert urlopen(wsgiapp, '/')['body'] == tob(touni('äöüß').encode('iso-8859-15'))

        @app.route('/')
        def test5():
            bottle.response.content_type='text/html'
            return touni('äöüß')
        assert urlopen(wsgiapp, '/')['body'] == tob(touni('äöüß').encode('utf8'))

    def test_json(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: {'a': 1})

        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob(bottle.json_dumps({'a': 1}))
        assert r['header'].get('Content-Type') == 'application/json'

    @pytest.mark.skipif(USING_UJSON, reason='ujson do not throw exception in serialize')
    def test_json_serialization_error(self, wsgiapp):
        """
        Verify that 500 errors serializing dictionaries don't return
        content-type application/json
        """
        bottle.app[-1].route('/')(lambda: {'a': set()})

        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert r['header'].get('Content-Type') == 'text/html; charset=UTF-8'


    def test_json_HTTPResponse(self, wsgiapp):
        bottle.app[-1].route('/')(lambda: bottle.HTTPResponse({'a': 1}, 500))

        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob(bottle.json_dumps({'a': 1}))
        assert r['header'].get('Content-Type') == 'application/json'

    def test_json_HTTPError(self, wsgiapp):
        app = bottle.app[-1]
        app.error(400)(lambda e: e.body)
        app.route('/')(lambda: bottle.HTTPError(400, {'a': 1}))

        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob(bottle.json_dumps({'a': 1}))
        assert r['header'].get('Content-Type') == 'application/json'

    def test_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            bottle.response.headers['Test-Header'] = 'test'
            yield 'foo'
        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob('foo')
        assert r['header'].get('Test-Header') == 'test'

    def test_empty_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield
            bottle.response.headers['Test-Header'] = 'test'
        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob('')
        assert r['header'].get('Test-Header') == 'test'

    def test_error_in_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield 1/0
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert tob('ZeroDivisionError') in r['body']

    def test_fatal_error_in_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield
            raise KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            assert urlopen(wsgiapp, '/')['code'] == 500

    def test_httperror_in_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield
            bottle.abort(404, 'teststring')
        r = urlopen(wsgiapp, '/')
        assert tob('teststring') in r['body']
        assert tob('404 Not Found') in r['body']
        assert r['code'] == 404

    def test_httpresponse_in_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield bottle.HTTPResponse('test')
        assert urlopen(wsgiapp, '/')['body'] == tob('test')

    def test_unicode_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield touni('äöüß')
        assert urlopen(wsgiapp, '/')['body'] == tob(touni('äöüß').encode('utf8'))

    def test_invalid_generator_callback(self, wsgiapp):
        @bottle.app[-1].route('/')
        def test():
            yield 1234
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 500
        assert tob('Unsupported response type') in r['body']

    def test_iterator_with_close(self, wsgiapp):
        class MyIter(object):
            def __init__(self, data):
                self.data = data
                self.closed = False
            def close(self):    self.closed = True
            def __iter__(self): return iter(self.data)

        byte_iter = MyIter([tob('abc'), tob('def')])
        unicode_iter = MyIter([touni('abc'), touni('def')])

        for test_iter in (byte_iter, unicode_iter):
            @bottle.app[-1].route('/')
            def test(): return test_iter
            assert tob('abcdef') in urlopen(wsgiapp, '/')['body']
            assert byte_iter.closed

    def test_cookie(self, wsgiapp):
        """ WSGI: Cookies """
        @bottle.route('/cookie')
        def test():
            bottle.response.set_cookie('b', 'b')
            bottle.response.set_cookie('c', 'c', path='/')
            return 'hello'
        try:
            c = urlopen(wsgiapp, '/cookie')['header'].get_all('Set-Cookie', '')
        except:
            c = urlopen(wsgiapp, '/cookie')['header'].get('Set-Cookie', '').split(',')
            c = [x.strip() for x in c]
        assert 'b=b' in c
        assert 'c=c; Path=/' in c
