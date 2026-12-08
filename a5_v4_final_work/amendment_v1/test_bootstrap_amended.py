import unittest
import numpy as np
from sklearn.metrics import average_precision_score, fbeta_score
from bootstrap_amended import paired_bootstrap

class AmendedBootstrapTest(unittest.TestCase):
 def test_independent_recomputation_and_schema(self):
  y=np.array([0,1,0,1,1,0,1,0]); ids=np.arange(8); p=np.array([.1,.7,.8,.4,.9,.2,.3,.6]); q=1-p
  probs={'B1':q,'B2':p,'B3':p,'A1':q,'A2':q,'REDUCED':p,'FINAL':p}; ts={'A1':.5,'B3':.6,'REDUCED':.3,'A2':.7}
  rows,draws,valid=paired_bootstrap(y,probs,ids,ts,attempts=40)
  self.assertEqual(len(rows),7); self.assertEqual([r['metric'] for r in rows],['AP']*5+['F2']*2)
  self.assertEqual([(r['comparison'],r['threshold_a'],r['threshold_b']) for r in rows[5:]],[('F2_A1_minus_B3_at_reference_threshold',.5,.5),('F2_A2_minus_A1',.7,.5)])
  self.assertEqual(rows[4]['interpretation'],'identity_sanity_check'); self.assertEqual(rows[4]['ci_low'],0)
  for r in rows:
   a,b=r['arm_a'],r['arm_b']
   self.assertNotEqual(r['comparison'],'REDUCED_minus_A2') if r['metric']=='F2' else None
   def score(k,d):
    return average_precision_score(y[d],probs[k][d]) if r['metric']=='AP' else fbeta_score(y[d],probs[k][d]>=(r['threshold_a'] if k==a else r['threshold_b']),beta=2,zero_division=0)
   ds=[score(a,d)-score(b,d) for d in draws[valid]]
   np.testing.assert_allclose([r['ci_low'],r['ci_high']],np.percentile(ds,[2.5,97.5],method='linear'),atol=1e-15)
   self.assertEqual(r['excluded'],int((~valid).sum())); self.assertEqual(r['attempted'],40)
  r2,d2,v2=paired_bootstrap(y,probs,ids,ts,attempts=40)
  np.testing.assert_array_equal(draws,d2);np.testing.assert_array_equal(valid,v2);self.assertEqual(rows,r2)
 def test_identity_guard(self):
  p=np.array([.1,.9]);q=np.array([.2,.8]);probs=dict.fromkeys(['B1','B2','B3','A1','A2','REDUCED','FINAL'],p);probs['A2']=q
  with self.assertRaisesRegex(ValueError,'identity'):paired_bootstrap([0,1],probs,[0,1],{'A1':.5,'B3':.3,'A2':.7})
 def test_invalid_threshold(self):
  p=np.array([.1,.9]); probs=dict.fromkeys(['B1','B2','B3','A1','A2','REDUCED','FINAL'],p)
  with self.assertRaises(ValueError):paired_bootstrap([0,1],probs,[0,1],{'A1':.4,'B3':.5,'REDUCED':.5,'A2':.5})
if __name__=='__main__': unittest.main()
