import tempfile
import pytest
from bottle import ConfigDict


class TestConfDict:
    def test_isadict(self):
        """ ConfigDict should behaves like a normal dict. """
        # It is a dict-subclass, so this kind of pointless, but it doen't hurt.
        d, m = dict(), ConfigDict()
        d['key'], m['key'] = 'value', 'value'
        d['k2'], m['k2'] = 'v1', 'v1'
        d['k2'], m['k2'] = 'v2', 'v2'
        assert d.keys() == m.keys()
        assert list(d.values()) == list(m.values())
        assert d.get('key') == m.get('key')
        assert d.get('cay') == m.get('cay')
        assert list(iter(d)) == list(iter(m))
        assert [k for k in d] == [k for k in m]
        assert len(d) == len(m)
        assert ('key' in d) == ('key' in m)
        assert ('cay' in d) == ('cay' in m)
        with pytest.raises(KeyError):
            m['cay']
        assert d.setdefault('key', "Val2") == m.setdefault('key', "Val2")
        assert d.setdefault('key', "Val3") == m.setdefault('key', "Val3")
        assert d.get('key') == m.get('key')
        with pytest.raises(KeyError):
            del m['No key']

    def test_write(self):
        c = ConfigDict()
        c['key'] = 'value'
        assert c['key'] == 'value'
        assert 'key' in c
        c['key'] = 'value2'
        assert c['key'] == 'value2'

    def test_update(self):
        c = ConfigDict()
        c['key'] = 'value'
        c.update(key='value2', key2='value3')
        assert c['key'] == 'value2'
        assert c['key2'] == 'value3'

    def test_string_save_keys(self):
        c = ConfigDict()
        with pytest.raises(TypeError):
            c[5] = 'value'
        with pytest.raises(TypeError):
            c.load_dict({5: 'value'})

    def test_namespaces(self):
        c = ConfigDict()
        c.update('a.b', key='value')
        assert c['a.b.key'] == 'value'

    def test_meta(self):
        c = ConfigDict()
        c.meta_set('bool', 'filter', bool)
        c.meta_set('int', 'filter', int)
        c['bool'] = 'I am so true!'
        c['int'] = '6'
        assert c['bool'] is True
        assert c['int'] == 6
        with pytest.raises(ValueError):
            c.update(int='not an int')

    def test_load_dict(self):
        c = ConfigDict()
        d = dict(a=dict(b=dict(foo=5, bar=6), baz=7))
        c.load_dict(d)
        assert c['a.b.foo'] == 5
        assert c['a.b.bar'] == 6
        assert c['a.baz'] == 7
        # unicode keys (see issue #720)
        try:
            key = unichr(12354)
        except NameError:
            key = chr(12354)
        c = ConfigDict()
        c.load_dict({key: 'value'})
        assert 'value' == c[key]
        c = ConfigDict()
        c.load_dict({key: {'subkey': 'value'}})
        assert 'value' == c[key + '.subkey']

    def test_load_module(self):
        c = ConfigDict()
        c.load_module('test.example_settings', True)
        assert c['A.B.C'] == 3

        c = ConfigDict()
        c.load_module('test.example_settings', False)
        assert c['A']['B']['C'] == 3

    def test_overlay(self):
        source = ConfigDict()
        source['key'] = 'source'
        intermediate = source._make_overlay()
        overlay = intermediate._make_overlay()

        # Overlay contains values from source
        assert overlay['key'] == 'source'
        assert overlay.get('key') == 'source'
        assert 'key' in overlay

        # Overlay is updated with source
        source['key'] = 'source2'
        assert source['key'] == 'source2'
        assert overlay['key'] == 'source2'

        # Overlay 'overlays' source (hence the name)
        overlay['key'] = 'overlay'
        assert source['key'] == 'source2'
        assert intermediate['key'] == 'source2'
        assert overlay['key'] == 'overlay'

        # Deleting an overlayed key restores the value from source
        del overlay['key']
        assert source['key'] == 'source2'
        assert overlay['key'] == 'source2'

        # Deleting a virtual key is actually not possible.
        with pytest.raises(KeyError):
            del overlay['key']

        # Deleting a key in the source also removes it from overlays.
        del source['key']
        assert 'key' not in overlay
        assert 'key' not in intermediate
        assert 'key' not in source

        # New keys in source are copied to overlay
        source['key2'] = 'source'
        assert source['key2'] == 'source'
        assert intermediate['key2'] == 'source'
        assert overlay['key2'] == 'source'

        # New keys in overlay do not change the source
        overlay['key3'] = 'overlay'
        assert overlay['key3'] == 'overlay'
        assert 'key3' not in intermediate
        assert 'key3' not in source

        # Setting the same key in the source does not affect the overlay
        # because it already has this key.
        source['key3'] = 'source'
        assert source['key3'] == 'source'
        assert intermediate['key3'] == 'source'
        assert overlay['key3'] == 'overlay'

        # But as soon as the overlayed key is deleted, it gets the
        # copy from the source
        del overlay['key3']
        assert source['key3'] == 'source'
        assert overlay['key3'] == 'source'

    def test_gc_overlays(self):
        root = ConfigDict()
        overlay = root._make_overlay()
        del overlay
        import gc; gc.collect()
        root._make_overlay()  # This triggers the weakref-collect
        assert len(root._overlays) == 1


@pytest.fixture(scope="class")
def config_file():
    f = tempfile.NamedTemporaryFile(suffix='.example.ini', delete=True)
    f.write(b'[DEFAULT]\n'
            b'default: 45\n'
            b'[bottle]\n'
            b'port = 8080\n'
            b'[ROOT]\n'
            b'namespace.key = test\n'
            b'[NameSpace.Section]\n'
            b'sub.namespace.key = test2\n'
            b'default = otherDefault\n'
            b'[compression]\n'
            b'status=single\n')
    f.flush()
    yield f
    f.close()


class TestINIConfigLoader:
    def test_load_config(self, config_file):
        c = ConfigDict()
        c.load_config(config_file.name)
        assert {
            'compression.default': '45',
            'compression.status': 'single',
            'default': '45',
            'namespace.key': 'test',
            'namespace.section.default': 'otherDefault',
            'namespace.section.sub.namespace.key': 'test2',
            'port': '8080'} == c
