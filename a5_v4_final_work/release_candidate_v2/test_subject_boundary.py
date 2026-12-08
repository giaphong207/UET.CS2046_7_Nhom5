"""Synthetic subject-mode regression: real loader must never be invoked."""
import contextlib,io,json,pathlib,sys,tempfile
from unittest.mock import patch
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import release_runner
with tempfile.TemporaryDirectory() as d:
 config=pathlib.Path(d)/'config.json';config.write_text('{}')
 with patch.object(sys,'argv',['release_runner.py','subject','--config',str(config)]),patch.object(release_runner,'build_subject',return_value={'schema':'SYNTHETIC_TEST'}),patch.object(release_runner.consumer,'real_loader',side_effect=AssertionError('loader accessed')),contextlib.redirect_stdout(io.StringIO()) as out:
  release_runner.main();assert json.loads(out.getvalue())=={'schema':'SYNTHETIC_TEST'}
print('Synthetic subject-mode loader boundary PASS')
