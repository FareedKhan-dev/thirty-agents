# -*- coding: utf-8 -*-
import bottle
import pytest
import wsgiref.util
import wsgiref.validate

from .tools import tob, wsgistr, multipart_environ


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


class TestBasicAuth:

    def test__header(self, wsgiapp):
        @bottle.route('/')
        @bottle.auth_basic(lambda x, y: False)
        def test(): return {}
        r = urlopen(wsgiapp, '/')
        assert r['code'] == 401
        assert r['header'].get('Www-Authenticate') == 'Basic realm="private"'
