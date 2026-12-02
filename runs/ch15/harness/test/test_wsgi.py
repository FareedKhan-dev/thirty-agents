# -*- coding: utf-8 -*-
import bottle
import pytest
import wsgiref
import wsgiref.util
import wsgiref.validate
from .tools import chdir, wsgistr, multipart_environ
from bottle import tob, touni, HTTPResponse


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


class TestWsgi:
    ''' Tests for WSGI functionality, routing and output casting (decorators) '''

    def test_get(self, wsgiapp):
        """ WSGI: GET routes"""
        @bottle.route('/')
        def test(): return 'test'
        assert urlopen(wsgiapp, '/not/found')['code'] == 404
        assert urlopen(wsgiapp, '/', post="var=value")['code'] == 405
        assert urlopen(wsgiapp, '/')['body'] == tob('test')

    def test_post(self, wsgiapp):
        """ WSGI: POST routes"""
        @bottle.route('/', method='POST')
        def test(): return 'test'
        assert urlopen(wsgiapp, '/not/found')['code'] == 404
        assert urlopen(wsgiapp, '/')['code'] == 405
        assert urlopen(wsgiapp, '/', post="var=value")['body'] == tob('test')

    def test_headget(self, wsgiapp):
        """ WSGI: HEAD routes and GET fallback"""
        @bottle.route('/get')
        def test(): return 'test'
        @bottle.route('/head', method='HEAD')
        def test2(): return 'test'
        # GET -> HEAD
        assert urlopen(wsgiapp, '/head')['code'] == 405
        # HEAD -> HEAD
        assert urlopen(wsgiapp, '/head', method='HEAD')['code'] == 200
        assert urlopen(wsgiapp, '/head', method='HEAD')['body'] == tob('')
        # HEAD -> GET
        assert urlopen(wsgiapp, '/get', method='HEAD')['code'] == 200
        assert urlopen(wsgiapp, '/get', method='HEAD')['body'] == tob('')

    def test_request_attrs(self, wsgiapp):
        """ WSGI: POST routes"""
        @bottle.route('/')
        def test():
            assert bottle.request.app == bottle.default_app()
            assert bottle.request.route == bottle.default_app().routes[0]
            return 'foo'
        assert urlopen(wsgiapp, '/')['body'] == tob('foo')

    def get204(self):
        """ 204 responses must not return some entity headers """
        bad = ('content-length', 'content-type')
        for h in bad:
            bottle.response.set_header(h, 'foo')
        bottle.status = 204
        for h, v in bottle.response.headerlist:
            assert not h.lower() in bad, "Header %s not deleted" % h

    def get304(self):
        """ 304 responses must not return entity headers """
        bad = ('allow', 'content-encoding', 'content-language',
               'content-length', 'content-md5', 'content-range',
               'content-type', 'last-modified') # + c-location, expires?
        for h in bad:
            bottle.response.set_header(h, 'foo')
        bottle.status = 304
        for h, v in bottle.response.headerlist:
            assert not h.lower() in bad, "Header %s not deleted" % h

    def test_anymethod(self, wsgiapp):
        assert urlopen(wsgiapp, '/any')['code'] == 404
        @bottle.route('/any', method='ANY')
        def test2(): return 'test'
        assert urlopen(wsgiapp, '/any', method='HEAD')['code'] == 200
        assert urlopen(wsgiapp, '/any', method='GET')['body'] == tob('test')
        assert urlopen(wsgiapp, '/any', method='POST')['body'] == tob('test')
        assert urlopen(wsgiapp, '/any', method='DELETE')['body'] == tob('test')
        @bottle.route('/any', method='GET')
        def test2(): return 'test2'
        assert urlopen(wsgiapp, '/any', method='GET')['body'] == tob('test2')
        @bottle.route('/any', method='POST')
        def test2(): return 'test3'
        assert urlopen(wsgiapp, '/any', method='POST')['body'] == tob('test3')
        assert urlopen(wsgiapp, '/any', method='DELETE')['body'] == tob('test')

    def test_500(self, wsgiapp):
        """ WSGI: Exceptions within handler code (HTTP 500) """
        @bottle.route('/')
        def test(): return 1/0
        assert urlopen(wsgiapp, '/')['code'] == 500

    def test_500_unicode(self, wsgiapp):
        @bottle.route('/')
        def test(): raise Exception(touni('Unicode äöüß message.'))
        assert urlopen(wsgiapp, '/')['code'] == 500

    def test_utf8_url(self, wsgiapp):
        """ WSGI: UTF-8 Characters in the URL """
        @bottle.route('/my-öäü/<string>')
        def test(string): return string
        assert urlopen(wsgiapp, '/my-öäü/urf8-öäü')['body'] == tob('urf8-öäü')

    def test_utf8_header(self, wsgiapp):
        header = 'öäü'
        if bottle.py3k:
            header = header.encode('utf8').decode('latin1')
        @bottle.route('/test')
        def test():
            h = bottle.request.get_header('X-Test')
            assert h == 'öäü'
            bottle.response.set_header('X-Test', h)
        r = urlopen(wsgiapp, '/test', env={'HTTP_X_TEST': header})
        assert r['header'].get('X-Test') == header

    def test_utf8_404(self, wsgiapp):
        assert urlopen(wsgiapp, '/not-found/urf8-öäü')['code'] == 404

    def test_401(self, wsgiapp):
        """ WSGI: abort(401, '') (HTTP 401) """
        @bottle.route('/')
        def test(): bottle.abort(401)
        assert urlopen(wsgiapp, '/')['code'] == 401
        @bottle.error(401)
        def err(e):
            bottle.response.status = 200
            return str(type(e))
        assert urlopen(wsgiapp, '/')['code'] == 200
        assert urlopen(wsgiapp, '/')['body'] == tob("<class 'bottle.HTTPError'>")

    def test_303(self, wsgiapp):
        """ WSGI: redirect (HTTP 303) """
        @bottle.route('/')
        def test(): bottle.redirect('/yes')
        @bottle.route('/one')
        def test2(): bottle.redirect('/yes',305)
        env = {'SERVER_PROTOCOL':'HTTP/1.1'}
        assert urlopen(wsgiapp, '/', env=env)['code'] == 303
        assert urlopen(wsgiapp, '/', env=env)['header'].get('Location') == 'http://127.0.0.1/yes'
        env = {'SERVER_PROTOCOL':'HTTP/1.0'}
        assert urlopen(wsgiapp, '/', env=env)['code'] == 302
        assert urlopen(wsgiapp, '/', env=env)['header'].get('Location') == 'http://127.0.0.1/yes'
        assert urlopen(wsgiapp, '/one', env=env)['code'] == 305
        assert urlopen(wsgiapp, '/one', env=env)['header'].get('Location') == 'http://127.0.0.1/yes'

    def test_generator_callback(self, wsgiapp):
        @bottle.route('/yield')
        def test():
            bottle.response.headers['Test-Header'] = 'test'
            yield 'foo'
        @bottle.route('/yield_nothing')
        def test2():
            yield
            bottle.response.headers['Test-Header'] = 'test'
        assert urlopen(wsgiapp, '/yield')['body'] == tob('foo')
        assert urlopen(wsgiapp, '/yield')['header'].get('Test-Header') == 'test'
        assert urlopen(wsgiapp, '/yield_nothing')['body'] == tob('')
        assert urlopen(wsgiapp, '/yield_nothing')['header'].get('Test-Header') == 'test'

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


class TestErrorHandling:
    def test_error_routing(self, wsgiapp):

        @bottle.route("/<code:int>")
        def throw_error(code):
            bottle.abort(code)

        # Decorator syntax
        @bottle.error(500)
        def catch_500(err):
            return err.status_line

        # Decorator syntax (unusual/custom error codes)
        @bottle.error(999)
        def catch_999(err):
            return err.status_line

        # Callback argument syntax
        def catch_404(err):
            return err.status_line
        bottle.error(404, callback=catch_404)

        assert urlopen(wsgiapp, '/not_found')['body'] == tob("404 Not Found")
        assert urlopen(wsgiapp, '/500')['body'] == tob("500 Internal Server Error")
        assert urlopen(wsgiapp, '/999')['body'] == tob("999 Unknown")


class TestRouteDecorator:
    def test_decorators(self, wsgiapp):
        def foo(): return bottle.request.method
        bottle.get('/')(foo)
        bottle.post('/')(foo)
        bottle.put('/')(foo)
        bottle.delete('/')(foo)
        for verb in 'GET POST PUT DELETE'.split():
            assert urlopen(wsgiapp, '/', method=verb)['body'] == tob(verb)

    def test_single_path(self, wsgiapp):
        @bottle.route('/a')
        def test(): return 'ok'
        assert urlopen(wsgiapp, '/a')['body'] == tob('ok')
        assert urlopen(wsgiapp, '/b')['code'] == 404

    def test_path_list(self, wsgiapp):
        @bottle.route(['/a','/b'])
        def test(): return 'ok'
        assert urlopen(wsgiapp, '/a')['body'] == tob('ok')
        assert urlopen(wsgiapp, '/b')['body'] == tob('ok')
        assert urlopen(wsgiapp, '/c')['code'] == 404

    def test_no_path(self, wsgiapp):
        @bottle.route()
        def test(x=5): return str(x)
        assert urlopen(wsgiapp, '/test')['body'] == tob('5')
        assert urlopen(wsgiapp, '/test/6')['body'] == tob('6')

    def test_no_params_at_all(self, wsgiapp):
        @bottle.route
        def test(x=5): return str(x)
        assert urlopen(wsgiapp, '/test')['body'] == tob('5')
        assert urlopen(wsgiapp, '/test/6')['body'] == tob('6')

    def test_method(self, wsgiapp):
        @bottle.route(method='gEt')
        def test(): return 'ok'
        assert urlopen(wsgiapp, '/test', method='GET')['body'] == tob('ok')
        assert urlopen(wsgiapp, '/test', method='HEAD')['code'] == 200
        assert urlopen(wsgiapp, '/test', method='PUT')['code'] == 405

    def test_method_list(self, wsgiapp):
        @bottle.route(method=['GET','post'])
        def test(): return 'ok'
        assert urlopen(wsgiapp, '/test', method='GET')['body'] == tob('ok')
        assert urlopen(wsgiapp, '/test', method='POST')['body'] == tob('ok')
        assert urlopen(wsgiapp, '/test', method='PUT')['code'] == 405

    def test_apply(self, wsgiapp):
        def revdec(func):
            def wrapper(*a, **ka):
                return reversed(func(*a, **ka))
            return wrapper

        @bottle.route('/nodec')
        @bottle.route('/dec', apply=revdec)
        def test(): return '1', '2'
        assert urlopen(wsgiapp, '/dec')['body'] == tob('21')
        assert urlopen(wsgiapp, '/nodec')['body'] == tob('12')

    def test_apply_list(self, wsgiapp):
        def revdec(func):
            def wrapper(*a, **ka):
                return reversed(func(*a, **ka))
            return wrapper
        def titledec(func):
            def wrapper(*a, **ka):
                return ''.join(func(*a, **ka)).title()
            return wrapper

        @bottle.route('/revtitle', apply=[revdec, titledec])
        @bottle.route('/titlerev', apply=[titledec, revdec])
        def test(): return 'a', 'b', 'c'
        assert urlopen(wsgiapp, '/revtitle')['body'] == tob('cbA')
        assert urlopen(wsgiapp, '/titlerev')['body'] == tob('Cba')

    def test_hooks(self, wsgiapp):
        @bottle.route()
        def test():
            return bottle.request.environ.get('hooktest','nohooks')
        @bottle.hook('before_request')
        def hook():
            bottle.request.environ['hooktest'] = 'before'
        @bottle.hook('after_request')
        def hook(*args, **kwargs):
            bottle.response.headers['X-Hook'] = 'after'
        assert urlopen(wsgiapp, '/test')['body'] == tob('before')
        assert urlopen(wsgiapp, '/test')['header'].get('X-Hook') == 'after'

    def test_after_request_sees_HTTPError_response(self, wsgiapp):
        """ Issue #671  """
        called = []

        @bottle.hook('after_request')
        def after_request():
            called.append('after')
            assert 400 == bottle.response.status_code

        @bottle.get('/')
        def _get():
            called.append("route")
            bottle.abort(400, 'test')

        urlopen(wsgiapp, "/")
        assert ["route", "after"] == called

    def test_after_request_hooks_run_after_exception(self, wsgiapp):
        """ Issue #671  """
        called = []

        @bottle.hook('before_request')
        def before_request():
            called.append('before')

        @bottle.hook('after_request')
        def after_request():
            called.append('after')

        @bottle.get('/')
        def _get():
            called.append("route")
            1/0

        urlopen(wsgiapp, "/")
        assert ["before", "route", "after"] == called

    def test_after_request_hooks_run_after_exception_in_before_hook(self, wsgiapp):
        """ Issue #671  """
        called = []

        @bottle.hook('before_request')
        def before_request():
            called.append('before')
            1 / 0

        @bottle.hook('after_request')
        def after_request():
            called.append('after')

        @bottle.get('/')
        def _get():
            called.append("route")

        urlopen(wsgiapp, "/")
        assert ["before", "after"] == called

    def test_after_request_hooks_may_rise_response_exception(self, wsgiapp):
        """ Issue #671  """
        called = []

        @bottle.hook('after_request')
        def after_request():
            called.append('after')
            bottle.abort(400, "hook_content")

        @bottle.get('/')
        def _get():
            called.append("route")
            return "XXX"

        assert tob("hook_content") in urlopen(wsgiapp, "/")['body']
        assert ["route", "after"] == called

    def test_after_response_hook_can_set_headers(self, wsgiapp):
        """ Issue #1125  """

        @bottle.route()
        def test1():
            return "test"
        @bottle.route()
        def test2():
            return HTTPResponse("test", 200)
        @bottle.route()
        def test3():
            raise HTTPResponse("test", 200)

        @bottle.hook('after_request')
        def hook():
            bottle.response.headers["X-Hook"] = 'works'

        for route in ("/test1", "/test2", "/test3"):
            assert urlopen(wsgiapp, route)['body'] == tob('test')
            assert urlopen(wsgiapp, route)['header'].get('X-Hook') == 'works'

    def test_template(self, wsgiapp):
        @bottle.route(template='test {{a}} {{b}}')
        def test(): return dict(a=5, b=6)
        assert urlopen(wsgiapp, '/test')['body'] == tob('test 5 6')

    def test_template_opts(self, wsgiapp):
        @bottle.route(template=('test {{a}} {{b}}', {'b': 6}))
        def test(): return dict(a=5)
        assert urlopen(wsgiapp, '/test')['body'] == tob('test 5 6')

    def test_name(self, wsgiapp):
        @bottle.route(name='foo')
        def test(x=5): return 'ok'
        assert '/test/6' == bottle.url('foo', x=6)

    def test_callback(self, wsgiapp):
        def test(x=5): return str(x)
        rv = bottle.route(callback=test)
        assert urlopen(wsgiapp, '/test')['body'] == tob('5')
        assert urlopen(wsgiapp, '/test/6')['body'] == tob('6')
        assert rv == test


class TestDecorators:
    ''' Tests Decorators '''

    def test_view(self, wsgiapp):
        """ WSGI: Test view-decorator (should override autojson) """
        with chdir(__file__):
            @bottle.route('/tpl')
            @bottle.view('stpl_t2main')
            def test():
                return dict(content='1234')
            result = '+base+\n+main+\n!1234!\n+include+\n-main-\n+include+\n-base-\n'
            r = urlopen(wsgiapp, '/tpl')
            assert r['header'].get('Content-Type') == 'text/html; charset=UTF-8'
            assert r['body'] == tob(result)

    def test_view_error(self, wsgiapp):
        """ WSGI: Test if view-decorator reacts on non-dict return values correctly."""
        @bottle.route('/tpl')
        @bottle.view('stpl_t2main')
        def test():
            return bottle.HTTPError(401, 'The cake is a lie!')
        assert tob('The cake is a lie!') in urlopen(wsgiapp, '/tpl')['body']
        assert tob('401 Unauthorized') in urlopen(wsgiapp, '/tpl')['body']
        assert urlopen(wsgiapp, '/tpl')['code'] == 401

    def test_truncate_body(self, wsgiapp):
        """ WSGI: Some HTTP status codes must not be used with a response-body """
        @bottle.route('/test/<code>')
        def test(code):
            bottle.response.status = int(code)
            return 'Some body content'
        assert urlopen(wsgiapp, '/test/200')['body'] == tob('Some body content')
        assert urlopen(wsgiapp, '/test/100')['body'] == tob('')
        assert urlopen(wsgiapp, '/test/101')['body'] == tob('')
        assert urlopen(wsgiapp, '/test/204')['body'] == tob('')
        assert urlopen(wsgiapp, '/test/304')['body'] == tob('')

    def test_routebuild(self, wsgiapp):
        """ WSGI: Test route builder """
        def foo(): pass
        bottle.route('/a/<b>/c', name='named')(foo)
        bottle.request.environ['SCRIPT_NAME'] = ''
        assert '/a/xxx/c' == bottle.url('named', b='xxx')
        assert '/a/xxx/c' == bottle.app().get_url('named', b='xxx')
        bottle.request.environ['SCRIPT_NAME'] = '/app'
        assert '/app/a/xxx/c' == bottle.url('named', b='xxx')
        bottle.request.environ['SCRIPT_NAME'] = '/app/'
        assert '/app/a/xxx/c' == bottle.url('named', b='xxx')
        bottle.request.environ['SCRIPT_NAME'] = 'app/'
        assert '/app/a/xxx/c' == bottle.url('named', b='xxx')

    def test_autoroute(self, wsgiapp):
        app = bottle.Bottle()
        def a(): pass
        def b(x): pass
        def c(x, y): pass
        def d(x, y=5): pass
        def e(x=5, y=6): pass
        assert ['/a'] == list(bottle.yieldroutes(a))
        assert ['/b/<x>'] == list(bottle.yieldroutes(b))
        assert ['/c/<x>/<y>'] == list(bottle.yieldroutes(c))
        assert ['/d/<x>','/d/<x>/<y>'] == list(bottle.yieldroutes(d))
        assert ['/e','/e/<x>','/e/<x>/<y>'] == list(bottle.yieldroutes(e))


class TestAppShortcuts:
    def testWithStatement(self, wsgiapp):
        default = bottle.default_app()
        inner_app = bottle.Bottle()
        assert default == bottle.default_app()
        with inner_app:
            assert inner_app == bottle.default_app()
        assert default == bottle.default_app()

    def assertWraps(self, test, other):
        assert test.__doc__ == other.__doc__

    def test_module_shortcuts(self, wsgiapp):
        for name in '''route get post put delete error mount
                       hook install uninstall'''.split():
            short = getattr(bottle, name)
            original = getattr(bottle.app(), name)
            self.assertWraps(short, original)

    def test_module_shortcuts_with_different_name(self, wsgiapp):
        self.assertWraps(bottle.url, bottle.app().get_url)
