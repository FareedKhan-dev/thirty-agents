import pytest
from bottle import static_file, request, response, parse_date, parse_range_header, Bottle, tob
import bottle
import wsgiref.util
import os
import tempfile
import time

basename = os.path.basename(__file__)
root = os.path.dirname(__file__)

basename2 = os.path.basename(bottle.__file__)
root2 = os.path.dirname(bottle.__file__)


weekday_full = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
weekday_abbr = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
month_abbr = [None, 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


class TestDateParser:
    def test_rfc1123(self):
        """DateParser: RFC 1123 format"""
        ts = time.time()
        rs = bottle.http_date(ts)
        assert int(ts) == int(parse_date(rs))

    def test_rfc850(self):
        """DateParser: RFC 850 format"""
        ts = time.time()
        t = time.gmtime(ts)
        rs = time.strftime("%%s, %d-%%s-%y %H:%M:%S GMT", t) % (weekday_full[t.tm_wday], month_abbr[t.tm_mon])
        assert int(ts) == int(parse_date(rs))

    def test_asctime(self):
        """DateParser: asctime format"""
        ts = time.time()
        t = time.gmtime(ts)
        rs = time.strftime("%%s %%s %d %H:%M:%S %Y", t) % (weekday_abbr[t.tm_wday], month_abbr[t.tm_mon])
        assert int(ts) == int(parse_date(rs))

    def test_bad(self):
        """DateParser: Bad format"""
        assert None == parse_date('Bad 123')


class TestSendFile:
    @pytest.fixture(autouse=True)
    def request_response(self):
        e = dict()
        wsgiref.util.setup_testing_defaults(e)
        b = Bottle()
        request.bind(e)
        response.bind()

    def test_valid(self):
        """ SendFile: Valid requests"""
        out = static_file(basename, root=root)
        assert open(__file__, 'rb').read() == out.body.read()

    def test_invalid(self):
        """ SendFile: Invalid requests"""
        assert 404 == static_file('not/a/file', root=root).status_code
        f = static_file(os.path.join('./../', basename), root='./views/')
        assert 403 == f.status_code

    def test_file_not_readable(self):
        if os.geteuid() == 0:
            return # Root can read anything

        try:
            fp, fn = tempfile.mkstemp()
            os.chmod(fn, 0)
            assert 403 == static_file(fn, root='/').status_code
        finally:
            os.close(fp)
            os.unlink(fn)

    def test_mime(self):
        """ SendFile: Mime Guessing"""
        f = static_file(basename, root=root)
        assert f.headers['Content-Type'].split(';')[0] in ('application/x-python-code', 'text/x-python')
        f = static_file(basename, root=root, mimetype='some/type')
        assert 'some/type' == f.headers['Content-Type']
        f = static_file(basename, root=root, mimetype='text/foo')
        assert 'text/foo; charset=UTF-8' == f.headers['Content-Type']
        f = static_file(basename, root=root, mimetype='text/foo', charset='latin1')
        assert 'text/foo; charset=latin1' == f.headers['Content-Type']

    def test_mime_gzip(self):
        """ SendFile: Mime Guessing"""
        try:
            fp, fn = tempfile.mkstemp(suffix=".txt.gz")
            f = static_file(fn, root='/')
            assert f.headers['Content-Type'][0] in ('application/gzip')
            assert not ('Content-Encoding' in f.headers)
        finally:
            os.close(fp)
            os.unlink(fn)

    def test_ims(self):
        """ SendFile: If-Modified-Since"""
        request.environ['HTTP_IF_MODIFIED_SINCE'] = bottle.http_date(time.time())
        res = static_file(basename, root=root)
        assert 304 == res.status_code
        assert int(os.stat(__file__).st_mtime) == parse_date(res.headers['Last-Modified'])
        assert int(time.time()) == parse_date(res.headers['Date'])
        request.environ['HTTP_IF_MODIFIED_SINCE'] = bottle.http_date(100)
        assert open(__file__, 'rb').read() == static_file(basename, root=root).body.read()

    def test_ims_empty(self):
        """ SendFile: Empty If-Modified-Since"""
        request.environ['HTTP_IF_MODIFIED_SINCE'] = ''
        assert open(__file__, 'rb').read() == static_file(basename, root=root).body.read()

    def test_etag(self):
        """ SendFile: If-Modified-Since"""
        res = static_file(basename, root=root)
        assert 'ETag' in res.headers
        assert 200 == res.status_code
        etag = res.headers['ETag']

        request.environ['HTTP_IF_NONE_MATCH'] = etag
        res = static_file(basename, root=root)
        assert 'ETag' in res.headers
        assert etag == res.headers['ETag']
        assert 304 == res.status_code

        request.environ['HTTP_IF_NONE_MATCH'] = etag
        res = static_file(basename2, root=root2)
        assert 'ETag' in res.headers
        assert etag != res.headers['ETag']
        assert 200 == res.status_code

    def test_download(self):
        """ SendFile: Download as attachment """
        f = static_file(basename, root=root, download="foo.mp3")
        assert 'audio/mpeg' == f.headers['Content-Type']

        f = static_file(basename, root=root, download=True)
        assert 'attachment; filename="%s"' % basename == f.headers['Content-Disposition']
        request.environ['HTTP_IF_MODIFIED_SINCE'] = bottle.http_date(100)

        f = static_file(basename, root=root)
        assert open(__file__, 'rb').read() == f.body.read()

    def test_range(self):
        request.environ['HTTP_RANGE'] = 'bytes=10-25,-80'
        f = static_file(basename, root=root)
        c = open(__file__, 'rb'); c.seek(10)
        assert c.read(16) == tob('').join(f.body)
        assert 'bytes 10-25/%d' % len(open(__file__, 'rb').read()) == f.headers['Content-Range']
        assert 'bytes' == f.headers['Accept-Ranges']

    def test_range_parser(self):
        r = lambda rs: list(parse_range_header(rs, 100))
        assert [(90, 100)] == r('bytes=-10')
        assert [(10, 100)] == r('bytes=10-')
        assert [(5, 11)] == r('bytes=5-10')
        assert [(10, 100), (90, 100), (5, 11)] == r('bytes=10-,-10,5-10')

    def test_custom_headers(self):
        """ SendFile: Custom headers """
        headers = {'X-Custom-Header': 'test-value'}
        headers_orig = headers.copy()
        res = static_file(basename, root=root, headers=headers)
        assert 'X-Custom-Header' in res.headers
        assert 'test-value' == res.headers['X-Custom-Header']
        # Check the passed in headers dict isn't modified.
        assert headers_orig == headers
