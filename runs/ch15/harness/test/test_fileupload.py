# -*- coding: utf-8 -*-
''' Tests for the FileUpload wrapper. '''

import sys, os.path
import bottle
import pytest
from bottle import FileUpload, BytesIO, tob
import tempfile


class TestFileUpload:
    def test_name(self):
        assert FileUpload(None, 'abc', None).name == 'abc'

    def test_raw_filename(self):
        assert FileUpload(None, None, 'x/x').raw_filename == 'x/x'

    def test_content_type(self):
        fu = FileUpload(None, None, None, {"Content-type": "text/plain"})
        assert fu.content_type == 'text/plain'

    def test_filename(self):
        assertFilename('with space', 'with-space')
        assertFilename('with more  \t\n\r space', 'with-more-space')
        assertFilename('with/path', 'path')
        assertFilename('../path', 'path')
        assertFilename('..\\path', 'path')
        assertFilename('..', 'empty')
        assertFilename('.name.', 'name')
        assertFilename('.name.cfg', 'name.cfg')
        assertFilename(' . na me . ', 'na-me')
        assertFilename('path/', 'empty')
        assertFilename(bottle.tob('ümläüts$'), 'umlauts')
        assertFilename(bottle.touni('ümläüts$'), 'umlauts')
        assertFilename('', 'empty')
        assertFilename('a'+'b'*1337+'c', 'a'+'b'*254)

    def test_preserve_case_issue_582(self):
        assertFilename('UpperCase', 'UpperCase')

    def test_save_buffer(self):
        fu = FileUpload(open(__file__, 'rb'), 'testfile', __file__)
        buff = BytesIO()
        fu.save(buff)
        buff.seek(0)
        assert fu.file.read() == buff.read()

    def test_save_file(self):
        fu = FileUpload(open(__file__, 'rb'), 'testfile', __file__)
        buff = tempfile.TemporaryFile()
        fu.save(buff)
        buff.seek(0)
        assert fu.file.read() == buff.read()

    def test_save_overwrite_lock(self):
        fu = FileUpload(open(__file__, 'rb'), 'testfile', __file__)
        with pytest.raises(IOError):
            fu.save(__file__)

    def test_save_dir(self):
        fu = FileUpload(open(__file__, 'rb'), 'testfile', __file__)
        dirpath = tempfile.mkdtemp()
        filepath = os.path.join(dirpath, fu.filename)
        fu.save(dirpath)
        assert fu.file.read() == open(filepath, 'rb').read()
        os.unlink(filepath)
        os.rmdir(dirpath)


def assertFilename(bad, good):
    fu = FileUpload(None, None, bad)
    assert fu.filename == good
