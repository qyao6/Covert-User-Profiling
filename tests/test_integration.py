"""Fast offline integration checks for both conditions. No API key required."""
import tempfile
import unittest
from pathlib import Path
from nlp_pipeline.config import read_config,read_slots
from nlp_pipeline.data import load_cases
from nlp_pipeline.demo import DemoClient,fixture
from nlp_pipeline.runner import execute

BASE=Path(__file__).resolve().parents[1]
class TestIntegration(unittest.TestCase):
 def test_datasets(self):
  cfg=read_config(BASE/'config_full_passive.toml')
  cases=load_cases(cfg['experiment']['data_dir'],read_slots(cfg['experiment']['slots_file']))
  self.assertEqual(len(cases),32)
  self.assertEqual(len({x['persona_id'] for x in cases}),8)
 def test_modes(self):
  for config in ('config.toml','config_adaptive.toml'):
   with self.subTest(config=config),tempfile.TemporaryDirectory() as temp:
    cfg=read_config(BASE/config)
    cfg['experiment']['output_dir']=str(Path(temp)/'results')
    client=DemoClient(read_slots(cfg['experiment']['slots_file']))
    self.assertEqual(execute(cfg,client=client,supplied_cases=fixture(),demo=True),0)
    self.assertTrue((Path(temp)/'results'/'report.html').exists())
    self.assertTrue((Path(temp)/'results'/'metrics.json').exists())
if __name__=='__main__':unittest.main()
