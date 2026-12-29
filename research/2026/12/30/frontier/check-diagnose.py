"""Offline negative-control tests."""
import unittest
from diagnose import failures,report

class Controls(unittest.TestCase):
    def setUp(self):
        self.m={k:dict(mean=1.,worst=2.)for k in ('learn1','cut2','reset2')}
        self.m['learn2']=dict(mean=.5,worst=2.)
    def test_clear_gain(self):
        self.assertEqual(failures(self.m,2),[])
    def test_tied_cut(self):
        self.m['cut2']['mean']=.5
        self.assertEqual(failures(self.m,2),['no_strict_gain:cut2'])
    def test_worse_tail(self):
        self.m['reset2']['worst']=1.9
        self.assertEqual(failures(self.m,2),['tail_regression:reset2'])
    def test_bad_number(self):
        self.m['learn1']['mean']=float('nan')
        with self.assertRaises(ValueError):
            failures(self.m,2)
    def test_actual_attribution(self):
        out=report()
        self.assertFalse(out['promotion_allowed'])
        self.assertEqual([e['changed_environments']for e in out['generations']],[0,0,1])
        self.assertTrue(out['generations'][2]['candidate_change'])
        self.assertFalse(any(e['deployed_change']for e in out['generations']))
        for batch in out['batches']:
            self.assertEqual(batch['changed_actions'],[0,0,0])
            self.assertTrue(all(batch['reasons']))

if __name__=='__main__':
    unittest.main()
