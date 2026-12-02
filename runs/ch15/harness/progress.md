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
- test/test_contextlocals.py: Migrated test/test_contextlocals.py: plain class TestThreadLocals with no base, and the six assertEqual calls became plain asserts. No wsgiapp fixture or copied helpers were needed since the file never touches the app stack or HTTP. Collects 2, passes 2, skips 0, matching the original. Assertions in
- test/test_environ.py: Migrated test/test_environ.py to plain classes (TestRequest, TestResponse, TestRedirect, TestWSGIHeaderDict) with plain asserts and pytest.raises. The file never touches the app stack or HTTP, so there is no wsgiapp fixture or copied urlopen/postmultipart helpers. TestWSGIHeaderDict's setUp became h
- test/test_exc.py: Migrated test/test_exc.py: plain class TestAppException, yield wsgiapp fixture, module-level urlopen copied from ServerTestBase (postmultipart omitted since unused), and the 8 assertions rewritten as plain asserts/pytest.raises. Collects 5, passes 5, skips 0. Note: the guide's fixture yields only th
- test/test_fileupload.py: Migrated test/test_fileupload.py: plain class TestFileUpload with no base, plain asserts, pytest.raises(IOError) for the overwrite-lock check, and the assertFilename helper kept as a module-level non-test function. No wsgiapp fixture or copied urlopen/postmultipart helpers were needed, since the cla
- test/test_formsdict.py: Migrated test/test_formsdict.py to a plain class TestFormsDict with no base, plain asserts, and no fixture or copied helpers, since the file never touches the app stack or HTTP. Collects 4, passes 4, skips 0, matching the original. The 8 assertEqual/assertTrue/assertFalse calls became plain asserts 
- test/test_html_helper.py: Migrated test/test_html_helper.py to a plain class TestHttpUtils with no base and a plain assert in place of assertEqual. It collects 1, passes 1, skips 0, matching the original. No fixture or copied helpers were needed since the file never touches the app stack or HTTP.
- test/test_importhook.py: Migrated test/test_importhook.py to a plain class TestImportHooks with no base, plain asserts, and pytest.raises(ImportError) for the import-failure check. No fixture or copied helpers were needed because the class had no setUp and never touched the app stack or HTTP. Collects 5, passes 5, skips 0, 
- test/test_jinja2.py: Migrated test/test_jinja2.py to a plain class TestJinja2Template with no base, plain asserts, and pytest.raises for the two assertRaises calls. The file never touches the app stack or HTTP, so there is no wsgiapp fixture or copied helpers. It collects 10, passes 10, skips 0, matching the original. T
- test/test_mako.py: Migrated test/test_mako.py to a plain class TestMakoTemplate with plain asserts and pytest.raises for the three assertRaises calls; the file never touches the app stack or HTTP, so no wsgiapp fixture or copied helpers were needed. Collects 8, passes 8, skips 0, matching the original. The try/except 
- test/test_mdict.py: Migrated test/test_mdict.py to a plain class TestMultiDict with no base and 20 plain asserts (the KeyError check uses pytest.raises). No fixture or copied helpers were needed since the file never touches the app stack or HTTP. Collects 4, passes 4, skips 0, matching the original.
- test/test_mount.py: Migrated test/test_mount.py to plain classes TestAppMounting and TestAppMerging with a yield wsgiapp fixture, a subapp fixture, and module-level urlopen. Collects 12, passes 12, skips 0, matching the original. Two things differ from the guide: the fixture yields only the validator, so tests reach th
- test/test_multipart.py: NOT DONE, and test/test_multipart.py is currently broken: it fails to collect (binascii.Error at line 402 from a truncated base64 block; 0 of 23 tests run). The original file was overwritten by my first write_file call, and every later full-file rewrite was refused or truncated, because I could not 
- test/test_oorouting.py: Migrated test/test_oorouting.py: TestRoutes is now a plain class (no unittest base), the single assertEqual became a plain assert, and unittest import removed. No setUp, fixture, or helper copies were needed. Collects 1, passes 1, skips 0, matching the original. test/test_multipart.py is still broke
- test/test_outputfilter.py: Migrated test/test_outputfilter.py to a plain class TestOutputFilter with a yield wsgiapp fixture, module-level urlopen/postmultipart copies, and plain asserts. It collects 24, passes 24, skips 0, matching the original. Tests get the current app via bottle.app[-1] because the guide's fixture yields 
- test/test_plugins.py: Migrated test/test_plugins.py to plain pytest: two plain classes (TestPluginManagement, TestPluginAPI), a yield wsgiapp fixture, module-level urlopen/postmultipart copies, and plain asserts. It collects 20, passes 20, skips 0, matching the original. Tests get the app via bottle.app[-1] since the gui
- test/test_resources.py: Migrated test/test_resources.py to a plain class TestResourceManager with no base and 12 plain asserts (the try/finally in test_path_create is kept). No fixture or copied helpers were needed since the file never touches the app stack or HTTP. Collects 8, passes 8, skips 0, matching the original. tes
- test/test_route.py: Migrated test/test_route.py to plain classes TestReFlatten and TestRoute with no base, and converted its 15 assertEqual calls to plain asserts. No fixture or copied helpers were needed because the file never touches the app stack or HTTP. It collects 8, passes 8, skips 0, matching the original. The 
- test/test_router.py: Migrated test/test_router.py to plain classes (TestRouter, and TestRouterInCGIMode subclassing it with CGI=True) with no unittest base. setUp became an autouse fixture that creates bottle.Router(). All 55 assertions are plain asserts or pytest.raises. The file collects 34, passes 34, and skips 0, ma
- test/test_securecookies.py: Migrated test/test_securecookies.py to plain classes with no unittest base; both assertEqual calls became plain asserts. It collects 4, passes 4, skips 0, matching the original. The original tear_down was misnamed so the app was never popped; the autouse fixture now pops it in teardown. The file nev
- test/test_sendfile.py: Migrated test/test_sendfile.py to plain classes TestDateParser (no fixture) and TestSendFile, which binds request/response through an autouse class fixture in place of its old setUp. It collects 16, passes 16, skips 0, matching the original. The file never touches the app stack or HTTP, so no yield 
- test/test_stpl.py: Migrated test/test_stpl.py to plain classes TestSimpleTemplate and TestSTPLDir with no base. The two assertRenders helpers became module-level functions (assertRenders and assertRendersDir, which uses pytest.fail), and fix_ident is now module-level; there was no setUp, skip, or HTTP use, so no fixtu
- test/test_wsgi.py: Migrated test/test_wsgi.py: five plain classes (TestWsgi, TestErrorHandling, TestRouteDecorator, TestDecorators, TestAppShortcuts) with no base, a yield wsgiapp fixture from the guide, module-level urlopen/postmultipart copies, and plain asserts. It collects 42, passes 42, skips 0, matching the orig
