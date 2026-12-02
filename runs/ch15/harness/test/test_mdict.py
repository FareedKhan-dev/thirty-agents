import pytest
from bottle import MultiDict, HeaderDict

class TestMultiDict:
    def test_isadict(self):
        """ MultiDict should behaves like a normal dict """
        d, m = dict(a=5), MultiDict(a=5)
        d['key'], m['key'] = 'value', 'value'
        d['k2'], m['k2'] = 'v1', 'v1'
        d['k2'], m['k2'] = 'v2', 'v2'
        assert list(d.keys()) == list(m.keys())
        assert list(d.values()) == list(m.values())
        assert list(d.keys()) == list(m.iterkeys())
        assert list(d.values()) == list(m.itervalues())
        assert d.get('key') == m.get('key')
        assert d.get('cay') == m.get('cay')
        assert list(iter(d)) == list(iter(m))
        assert [k for k in d] == [k for k in m]
        assert len(d) == len(m)
        assert ('key' in d) == ('key' in m)
        assert ('cay' in d) == ('cay' in m)
        with pytest.raises(KeyError):
            m['cay']

    def test_ismulti(self):
        """ MultiDict has some special features """
        m = MultiDict(a=5)
        m['a'] = 6
        assert [5, 6] == m.getall('a')
        assert [] == m.getall('b')
        assert [('a', 5), ('a', 6)] == list(m.iterallitems())

    def test_isheader(self):
        """ HeaderDict replaces by default and title()s its keys """
        m = HeaderDict(abc_def=5)
        m['abc_def'] = 6
        assert ['6'] == m.getall('abc_def')
        m.append('abc_def', 7)
        assert ['6', '7'] == m.getall('abc_def')
        assert [('Abc-Def', '6'), ('Abc-Def', '7')] == list(m.iterallitems())

    def test_headergetbug(self):
        ''' Assure HeaderDict.get() to be case insensitive '''
        d = HeaderDict()
        d['UPPER'] = 'UPPER'
        d['lower'] = 'lower'
        assert d.get('upper') == 'UPPER'
        assert d.get('LOWER') == 'lower'
