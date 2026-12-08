import unittest
from case_selection_proposal import select_cases,lime_fidelity_warning
class CaseTest(unittest.TestCase):
 def test_all_categories_even_median_tie_and_extremes(self):
  ids=[10,3,4,5,20,13,14,15,30,23,24,25,40,33,34,35]
  y=[1]*4+[0]*4+[0]*4+[1]*4
  p=[.6,.7,.8,.9,.1,.2,.3,.4,.6,.7,.8,.9,.1,.2,.3,.4]
  r=select_cases(ids,y,p,.5)
  self.assertEqual([c['row_id'] for c in r['TP']['cases']],[3,5])
  self.assertEqual([c['row_id'] for c in r['TN']['cases']],[13,20])
  self.assertEqual([c['row_id'] for c in r['FP']['cases']],[23,25])
  self.assertEqual([c['row_id'] for c in r['FN']['cases']],[33,40])
 def test_duplicate_extreme_and_unavailable(self):
  r=select_cases([8,3],[1,1],[.8,.8],.5)
  self.assertEqual(r['TP']['cases'],[{'row_id':3,'probability':.8,'roles':['median','highest']}])
  for k in ['TN','FP','FN']:self.assertEqual(r[k]['status'],'NOT_AVAILABLE')
 def test_fidelity(self):
  self.assertEqual(lime_fidelity_warning(.5),'NO_WARNING_UNDER_INTERNAL_CRITERION')
  self.assertEqual(lime_fidelity_warning(0),'LOW_LOCAL_FIDELITY_WARNING')
  self.assertEqual(lime_fidelity_warning(-.001),'SEVERE_LOCAL_FIDELITY_WARNING')
  self.assertEqual(lime_fidelity_warning(float('nan')),'NONFINITE_FIDELITY')
