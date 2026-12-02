# -*- coding: utf-8 -*-
import pytest
import bottle
import wsgiref
import wsgiref.util
import wsgiref.validate

from bottle import HTTPResponse, HTTPError, json_dumps
from .tools import tob, wsgistr, multipart_environ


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


@pytest.fixture
def wsgiapp():
    app = bottle.app.push()
    yield wsgiref.validate.validator(app)
    bottle.app.pop()


class MyPlugin(object):
    def __init__(self):
        self.app = None
        self.add_args = {}
        self.add_content = ''

    def setup(self, app):
        self.app = app

    def apply(self, func, config):
        def wrapper(*a, **ka):
            ka.update(self.add_args)
            self.lastcall = func, a, ka
            return ''.join(func(*a, **ka)) + self.add_content
        return wrapper


def my_decorator(func):
    def wrapper(*a, **ka):
        return list(func(*a, **ka))[-1]



def verify_installed(app, plugin, otype, **config):
    assert type(plugin) == otype
    assert plugin.config == config
    assert plugin.app == app
    assert plugin in app.plugins


class TestPluginManagement:

    def test_install_plugin(self, wsgiapp):
        app = bottle.app[-1]
        plugin = MyPlugin()
        installed = app.install(plugin)
        assert plugin == installed
        assert plugin in app.plugins

    def test_install_decorator(self, wsgiapp):
        app = bottle.app[-1]
        installed = app.install(my_decorator)
        assert my_decorator == installed
        assert my_decorator in app.plugins

    def test_install_non_plugin(self, wsgiapp):
        app = bottle.app[-1]
        with pytest.raises(TypeError):
            app.install('I am not a plugin')

    def test_uninstall_by_instance(self, wsgiapp):
        app = bottle.app[-1]
        plugin  = app.install(MyPlugin())
        plugin2 = app.install(MyPlugin())
        app.uninstall(plugin)
        assert plugin not in app.plugins
        assert plugin2 in app.plugins

    def test_uninstall_by_type(self, wsgiapp):
        app = bottle.app[-1]
        plugin = app.install(MyPlugin())
        plugin2 = app.install(MyPlugin())
        app.uninstall(MyPlugin)
        assert plugin not in app.plugins
        assert plugin2 not in app.plugins

    def test_uninstall_by_name(self, wsgiapp):
        app = bottle.app[-1]
        plugin = app.install(MyPlugin())
        plugin2 = app.install(MyPlugin())
        plugin.name = 'myplugin'
        app.uninstall('myplugin')
        assert plugin not in app.plugins
        assert plugin2 in app.plugins

    def test_uninstall_all(self, wsgiapp):
        app = bottle.app[-1]
        plugin = app.install(MyPlugin())
        plugin2 = app.install(MyPlugin())
        app.uninstall(True)
        assert not app.plugins

    def test_route_plugin(self, wsgiapp):
        app = bottle.app[-1]
        plugin = MyPlugin()
        plugin.add_content = ';foo'
        @app.route('/a')
        @app.route('/b', apply=[plugin])
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin;foo')

    def test_plugin_oder(self, wsgiapp):
        app = bottle.app[-1]
        app.install(MyPlugin()).add_content = ';global-1'
        app.install(MyPlugin()).add_content = ';global-2'
        l1 = MyPlugin()
        l1.add_content = ';local-1'
        l2 = MyPlugin()
        l2.add_content = ';local-2'
        @app.route('/a')
        @app.route('/b', apply=[l1, l2])
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin;global-2;global-1')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin;local-2;local-1;global-2;global-1')

    def test_skip_by_instance(self, wsgiapp):
        app = bottle.app[-1]
        g1 = app.install(MyPlugin())
        g1.add_content = ';global-1'
        g2 = app.install(MyPlugin())
        g2.add_content = ';global-2'
        l1 = MyPlugin()
        l1.add_content = ';local-1'
        l2 = MyPlugin()
        l2.add_content = ';local-2'
        @app.route('/a', skip=[g2, l2])
        @app.route('/b', apply=[l1, l2], skip=[g2, l2])
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin;global-1')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin;local-1;global-1')

    def test_skip_by_class(self, wsgiapp):
        app = bottle.app[-1]
        g1 = app.install(MyPlugin())
        g1.add_content = ';global-1'
        @app.route('/a')
        @app.route('/b', skip=[MyPlugin])
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin;global-1')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin')

    def test_skip_by_name(self, wsgiapp):
        app = bottle.app[-1]
        g1 = app.install(MyPlugin())
        g1.add_content = ';global-1'
        g1.name = 'test'
        @app.route('/a')
        @app.route('/b', skip=['test'])
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin;global-1')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin')

    def test_skip_all(self, wsgiapp):
        app = bottle.app[-1]
        g1 = app.install(MyPlugin())
        g1.add_content = ';global-1'
        @app.route('/a')
        @app.route('/b', skip=[True])
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin;global-1')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin')

    def test_skip_nonlist(self, wsgiapp):
        app = bottle.app[-1]
        g1 = app.install(MyPlugin())
        g1.add_content = ';global-1'
        @app.route('/a')
        @app.route('/b', skip=g1)
        def a(): return 'plugin'
        r = urlopen(wsgiapp, '/a')
        assert r['body'] == tob('plugin;global-1')
        r = urlopen(wsgiapp, '/b')
        assert r['body'] == tob('plugin')

    def test_json_plugin_catches_httpresponse(self, wsgiapp):
        app = bottle.app[-1]
        @app.get('/return')
        def _():
            return HTTPResponse({'test': 'ko'}, 402)
        @app.get('/raise')
        def _():
            raise HTTPResponse({'test': 'ko2'}, 402)

        r = urlopen(wsgiapp, '/return')
        assert r['body'] == tob(json_dumps({'test': 'ko'}))
        r = urlopen(wsgiapp, '/raise')
        assert r['body'] == tob(json_dumps({'test': 'ko2'}))


class TestPluginAPI:

    @pytest.fixture(autouse=True)
    def root_route(self, wsgiapp):
        @bottle.app[-1].route('/', test='plugin.cfg')
        def test(**args):
            return ', '.join('%s:%s' % (k,v) for k,v in args.items())

    def test_callable(self, wsgiapp):
        app = bottle.app[-1]
        def plugin(func):
            def wrapper(*a, **ka):
                return func(test='me', *a, **ka) + '; tail'
            return wrapper
        app.install(plugin)
        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob('test:me; tail')


    def test_apply(self, wsgiapp):
        app = bottle.app[-1]
        class Plugin(object):
            def apply(self, func, route):
                def wrapper(*a, **ka):
                    return func(test=route.config['test'], *a, **ka) + '; tail'
                return wrapper
            def __call__(self, func):
                raise AssertionError("Plugins must not be called "\
                                     "if they implement 'apply'")
        app.install(Plugin())
        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob('test:plugin.cfg; tail')

    def test_instance_method_wrapper(self, wsgiapp):
        app = bottle.app[-1]
        class Plugin(object):
            api=2
            def apply(self, callback, route):
                return self.b
            def b(self): return "Hello"
        app.install(Plugin())
        r = urlopen(wsgiapp, '/')
        assert r['body'] == tob('Hello')

    def test_setup(self, wsgiapp):
        app = bottle.app[-1]
        class Plugin(object):
            def __call__(self, func): return func
            def setup(self, app): self.app = app
        plugin = app.install(Plugin())
        assert getattr(plugin, 'app', None) == app

    def test_close(self, wsgiapp):
        app = bottle.app[-1]
        class Plugin(object):
            def __call__(self, func): return func
            def close(self): self.closed = True
        plugin = app.install(Plugin())
        plugin2 = app.install(Plugin())
        app.uninstall(plugin)
        assert getattr(plugin, 'closed', False)
        app.close()
        assert getattr(plugin2, 'closed', False)
