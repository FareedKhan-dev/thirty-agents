# -*- coding: utf-8 -*-
""" Tests for the functionality of the application object.

    TODO: Move other tests here.
"""

import pytest
from bottle import Bottle


class TestApplicationObject:

    def test_setattr(self):
        """ Attributed can be assigned, but only once. """
        app = Bottle()
        app.test = 5
        assert 5 == app.test
        with pytest.raises(AttributeError):
            setattr(app, 'test', 6)
        del app.test
        app.test = 6
        assert 6 == app.test
