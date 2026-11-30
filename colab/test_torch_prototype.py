import random
import tempfile
import unittest
import torch
from torch_prototype import Config,ResearchModel,make_batch,loss_fn,generate,split_rows

class PortTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)
        self.model=ResearchModel(Config(width=32,max_length=48,loops=3))
    def test_gradient_shapes_and_depth(self):
        rows,_=split_rows(20,10)
        x,y,m=make_batch(rows[:2],self.model.config,random.Random(2),'cpu')
        before=self.model.output.weight.detach().clone()
        opt=torch.optim.AdamW(self.model.parameters(),lr=.001)
        loss=loss_fn(self.model,x,y,m); loss.backward(); opt.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(before,self.model.output.weight))
        outputs,q,states=self.model(x,return_states=True)
        self.assertEqual(outputs[-1].shape,(2,48,260)); self.assertEqual(len(states),3)
        a,_=self.model(x,adaptive=True,threshold=-1); self.assertEqual(len(a),2)
        a,_=self.model(x,adaptive=True,threshold=2); self.assertEqual(len(a),3)
        outputs,_=self.model(x[:,:-2],image=torch.zeros(2,1,48),audio=torch.zeros(2,1,32))
        self.assertEqual(outputs[-1].shape,(2,46,260))
        _,trace=generate(self.model,rows[0]['prompt'])
        self.assertEqual(trace[-1]['remaining_masks'],0)
    def test_checkpoint_and_split(self):
        rows,test=split_rows(100,30)
        self.assertFalse({r['prompt'] for r in rows}&{r['prompt'] for r in test})
        x,y,m=make_batch(rows[:2],self.model.config,random.Random(2),'cpu')
        with tempfile.TemporaryDirectory() as d:
            path=d+'/weights.pt'
            torch.save(self.model.state_dict(),path)
            restored=ResearchModel(self.model.config)
            restored.load_state_dict(torch.load(path,weights_only=True))
            with torch.no_grad():
                self.assertTrue(torch.equal(self.model(x)[0][-1],restored(x)[0][-1]))

if __name__=='__main__': unittest.main()
