# Migration progress

## Guide

MIGRATION GUIDE: unittest to pytest (bottle tests)

Scope: edit only the file you migrate; change no other file. Do not import unittest or subclass unittest.TestCase or tools.ServerTestBase. You may import bottle, wsgiref, and plain helpers from tools (chdir, assertWarn, api, wsgistr, tob, tobs, multipart_environ), e.g. "from .tools import chdir".

Collection: unittest runs methods named test*; pytest runs module functions named test* and classes named Test*. Keep every test name, even camelCase ones. Test classes become plain classes with no base. Non-test helpers (get204, assertWraps) stay non-test.

setUp/tearDown: ServerTestBase.setUp pushes a Bottle app; tearDown pops it. Replace both with a yield fixture:

  @pytest.fixture
  def wsgiapp():
      app = bottle.app.push()
      yield wsgiref.validate.validator(app)
      bottle.app.pop()

Tests take wsgiapp as an argument. Drop a setUp that only calls the base. setUpClass/tearDownClass become a scope="class" fixture that cleans up after the yield.

urlopen and postmultipart: copy tools.ServerTestBase.urlopen into a module-level urlopen(wsgiapp, path, method='GET', post='', env=None), replacing self.wsgiapp with wsgiapp. Copy postmultipart likewise, using multipart_environ. Keep the copied code as is.

Assertion mapping, with r = urlopen(wsgiapp, route, **kw):
- assertStatus(c, route): assert r['code'] == c
- assertBody(b, route): assert r['body'] == tob(b)
- assertInBody(b, route): assert tob(b) in r['body']
- assertHeader(n, v, route): assert r['header'].get(n) == v
- assertHeaderAny(n, route): assert r['header'].get(n, None)
- assertInError(s): seek(0) on bottle.request.environ['wsgi.errors'].errors, read, assert s in err
- assertEqual(a, b): assert a == b
- assertTrue / assertFalse: assert x / assert not x
- assertRaises(E): pytest.raises(E)

Skips: unittest.skip -> pytest.mark.skip(reason=...); skipIf/skipUnless -> pytest.mark.skipif(cond, reason=...); self.skipTest(msg) -> pytest.skip(msg). Keep the same condition and reason. Never turn a skip into xfail or delete it.

Behavior: keep assertions inside route handlers and hooks as plain asserts. Keep string literals such as 'test.example_settings'. Keep check order. Do not merge or split tests.

Verify: run pytest on the file with -v -rs. The collected count must match the original, every passing test must still pass, and skips must match the original set and reasons.

## Notes
- test/test_app.py: Migrated test/test_app.py: plain class TestApplicationObject with no base, plain asserts, and pytest.raises(AttributeError) in place of assertRaises. It needed no fixture or copied helpers because it never touches the app stack or HTTP. Collects 1, passes 1, skips 0, matching the original. Files tha
- test/test_auth.py: Migrated test/test_auth.py: plain class TestBasicAuth with no base, a yield wsgiapp fixture, module-level urlopen and postmultipart helpers copied from ServerTestBase, and the two assertStatus/assertHeader calls rewritten as plain asserts. Collects 1, passes 1, skips 0, matching the original. Nothin
- test/test_config.py: Migrated test/test_config.py: plain classes TestConfDict and TestINIConfigLoader, plain asserts, pytest.raises for the assertRaises calls, and a class-scoped yield fixture (config_file) replacing setUpClass/tearDownClass. No wsgiapp fixture or urlopen/postmultipart helpers were needed because the fi
