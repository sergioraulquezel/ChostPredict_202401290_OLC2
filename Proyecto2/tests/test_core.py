import copy, json, random, unittest
from core import Environment, Agent, Config, INDEX, evaluate
from app import app

class CoreTests(unittest.TestCase):
    def test_three_days(self):
        e=Environment(climates=[0,1,2]+[0]*87)
        for action,expected in [(0,(42,81,1,0,4)),(2,(47,84,3,10,9)),(0,(49,87,5,10,16))]:
            e.step(action); self.assertEqual((e.h,e.s,e.g,e.water,e.total),expected)
    def test_health_boundaries(self):
        for h,delta in [(0,-6),(19,-6),(20,-3),(29,-3),(30,1),(44,1),(45,3),(75,3),(76,1),(85,1),(86,-3),(95,-3),(96,-6),(100,-6)]:
            e=Environment(climates=[0]*90); e.h=h+8; e.step(0)
            self.assertEqual(e.h,h); self.assertEqual(e.s,80+delta)
    def test_climate(self):
        self.assertEqual(Environment(100000).climates,random.Random(100000).choices(range(4),weights=[45,30,15,10],k=90))
    def test_terminal(self):
        e=Environment(climates=[0]*90); e.day=90; e.h=50; e.s=100
        nxt,r,done=e.step(2); self.assertTrue(done); self.assertIsNone(nxt)
        self.assertEqual(r,5-2+20+1)
        with self.assertRaises(ValueError):e.step(0)
        e=Environment(climates=[0]*90); e.day=90;e.h=0;e.s=1
        _,r,_=e.step(0);self.assertEqual(r,-40); self.assertEqual(e.g,0)
    def test_phase(self):
        e=Environment(climates=[0]*90);e.day=30;e.step(2);self.assertEqual(e.state()[0],1)
        e.day=60;e.step(2);self.assertEqual(e.state()[0],2)
    def test_updates(self):
        s=(0,2,0,3);n=(0,1,1,3)
        for algo,expected in [('qlearning',2.87),('sarsa',2.68)]:
            a=Agent(algo);a.q[INDEX[s]][0]=2;a.q[INDEX[n]]=[2,6,4,1]
            a.update(s,0,5,n,2);self.assertAlmostEqual(a.q[INDEX[s]][0],expected)
            a.q[INDEX[s]][0]=2;a.update(s,0,-40);self.assertAlmostEqual(a.q[INDEX[s]][0],-2.2)
    def test_evaluation_frozen_and_persistence(self):
        a=Agent();before=copy.deepcopy(a.q); self.assertEqual(a.action((0,2,0,3)),0)
        evaluate({'qlearning':a},200000,2);self.assertEqual(a.q,before)
        self.assertEqual(Agent.load(json.loads(json.dumps(a.export()))).q,a.q)
    def test_sarsa_reuses_next_action(self):
        from core import train
        class Spy(Agent):
            expected=None
            def update(self,s,a,r,n=None,next_action=None):
                if self.expected is not None: self_outer.assertEqual(a,self.expected)
                self.expected=next_action
                super().update(s,a,r,n,next_action)
        self_outer=self; train(Spy('sarsa'))
    def test_web(self):
        c=app.test_client(); self.assertEqual(c.get('/').status_code,200)
        r=c.post('/api/simulation',json={'agent':'threshold','seed':200000}); ident=r.json['id']
        self.assertEqual(c.post('/api/step/'+ident,json={'complete':True}).json['done'],True)
        self.assertEqual(c.get('/api/trace/'+ident).status_code,200)
        self.assertEqual(c.post('/api/simulation',json={'agent':'bad'}).status_code,400)

if __name__=='__main__':unittest.main()
