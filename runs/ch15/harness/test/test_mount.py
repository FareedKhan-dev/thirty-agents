# -*- coding: utf-8 -*-
import bottle
import pytest
import wsgiref
import wsgiref.util
import wsgiref.validate
from .tools import api, tob, wsgistr
from bottle import response


@pytest.fixture
def wsgiapp():
    app = bottle.app.push()
    yield wsgiref.validate.validator(app)
    bottle.app.pop()


@pytest.fixture
def subapp():
    subapp = bottle.Bottle()

    @subapp.route('/')
    @subapp.route('/test/<test>')
    def test(test='foo'):
        return test

    return subapp


def urlopen(wsgiapp, path, method='GET', post='', env=None):
    result = {'code': 0, 'status': 'error', 'header': {}, 'body': tob('')}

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


def app_under_test():
    # The raw Bottle app pushed by the wsgiapp fixture (top of the stack).
    return bottle.app[-1]


# The api() decorator wraps its function in a (*a, **ka) wrapper that hides
# the signature from pytest, so the decorated body lives in a plain helper
# and the test function below forwards the fixtures to it.
@api('0.9', '0.13')
def _no_slash_prefix(wsgiapp, subapp):
    app_under_test().mount('/test', subapp)
    assert urlopen(wsgiapp, '/')['code'] == 404
    assert urlopen(wsgiapp, '/test')['code'] == 200
    assert urlopen(wsgiapp, '/test')['body'] == tob('foo')
    assert urlopen(wsgiapp, '/test/')['code'] == 200
    assert urlopen(wsgiapp, '/test/')['body'] == tob('foo')
    assert urlopen(wsgiapp, '/test/test/bar')['code'] == 200
    assert urlopen(wsgiapp, '/test/test/bar')['body'] == tob('bar')


class TestAppMounting:
    def test_mount_unicode_path_bug602(self, wsgiapp, subapp):
        app = app_under_test()
        app.mount('/mount/', subapp)
        assert urlopen(wsgiapp, '/mount/test/äöü')['body'] == tob('äöü')
        app.route('/route/<param>', callback=lambda param: param)
        assert urlopen(wsgiapp, '/route/äöü')['body'] == tob('äöü')

    def test_mount_order_bug581(self, wsgiapp, subapp):
        app = app_under_test()
        app.mount('/test/', subapp)

        # This should not match
        app.route('/<test:path>', callback=lambda test: test)

        r = urlopen(wsgiapp, '/test/')
        assert r['code'] == 200
        assert r['body'] == tob('foo')

    def test_mount(self, wsgiapp, subapp):
        app_under_test().mount('/test/', subapp)
        assert urlopen(wsgiapp, '/')['code'] == 404
        assert urlopen(wsgiapp, '/test')['code'] == 404
        assert urlopen(wsgiapp, '/test/')['code'] == 200
        assert urlopen(wsgiapp, '/test/')['body'] == tob('foo')
        assert urlopen(wsgiapp, '/test/test/bar')['code'] == 200
        assert urlopen(wsgiapp, '/test/test/bar')['body'] == tob('bar')

    def test_mount_meta(self, wsgiapp, subapp):
        app = app_under_test()
        app.mount('/test/', subapp)
        assert subapp.config['_mount.prefix'] == '/test/'
        assert subapp.config['_mount.app'] == app

    def test_no_slash_prefix(self, wsgiapp, subapp):
        _no_slash_prefix(wsgiapp, subapp)

    def test_mount_no_plugins(self, wsgiapp, subapp):
        app = app_under_test()

        def plugin(func):
            def wrapper(*a, **ka):
                return 'Plugin'
            return wrapper
        app.install(plugin)
        app.route('/foo', callback=lambda: 'baz')
        app.mount('/test/', subapp)
        assert urlopen(wsgiapp, '/foo')['body'] == tob('Plugin')
        assert urlopen(wsgiapp, '/test/')['body'] == tob('foo')

    def test_mount_wsgi(self, wsgiapp):
        status = {}

        def app(environ, start_response):
            start_response('200 OK', [('X-Test', 'WSGI')])
            return 'WSGI ' + environ['PATH_INFO']
        app_under_test().mount('/test', app)
        assert urlopen(wsgiapp, '/test/')['code'] == 200
        assert urlopen(wsgiapp, '/test')['body'] == tob('WSGI /')
        assert urlopen(wsgiapp, '/test/')['body'] == tob('WSGI /')
        assert urlopen(wsgiapp, '/test/')['header'].get('X-Test') == 'WSGI'
        assert urlopen(wsgiapp, '/test/test/bar')['body'] == tob('WSGI /test/bar')

    def test_mount_cookie(self, wsgiapp, subapp):
        @subapp.route('/cookie')
        def test_cookie():
            response.set_cookie('a', 'a')
            response.set_cookie('b', 'b')
        app_under_test().mount('/test/', subapp)
        c = urlopen(wsgiapp, '/test/cookie')['header']['Set-Cookie']
        assert ['a=a', 'b=b'] == list(sorted(c.split(', ')))

    def test_mount_wsgi_ctype_bug(self, wsgiapp):
        status = {}

        def app(environ, start_response):
            start_response('200 OK', [('Content-Type', 'test/test')])
            return 'WSGI ' + environ['PATH_INFO']
        app_under_test().mount('/test', app)
        assert urlopen(wsgiapp, '/test/')['header'].get('Content-Type') == 'test/test'

    def test_mount_json_bug(self, wsgiapp, subapp):
        @subapp.route('/json')
        def route():
            return {'a': 5}
        app_under_test().mount('/test/', subapp)
        assert urlopen(wsgiapp, '/test/json')['header'].get('Content-Type') == 'application/json'

    def test_mount_get_url(self, wsgiapp, subapp):
        @subapp.route('/test', name="test")
        def route():
            return bottle.url("test")

        app_under_test().mount('/test/', subapp)
        assert urlopen(wsgiapp, '/test/test')['body'] == tob('/test/test')


class TestAppMerging:
    def test_merge(self, wsgiapp, subapp):
        app_under_test().merge(subapp)
        assert urlopen(wsgiapp, '/')['code'] == 200
        assert urlopen(wsgiapp, '/')['body'] == tob('foo')
        assert urlopen(wsgiapp, '/test/bar')['code'] == 200
        assert urlopen(wsgiapp, '/test/bar')['body'] == tob('bar')
