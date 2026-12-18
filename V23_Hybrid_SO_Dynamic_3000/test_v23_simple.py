"""Formal V23 single-batch regression tests; run before dissertation experiments."""
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np

from config import ExperimentConfig
from workload import generate_random_mix_tasks, seed_for_run
from resource_qos import utilization_quality
from models import Task
from single_batch_simulator import simulate_single_batch, nodes_for_config
from fast_fitness import evaluate_score_matrix_fast
from fitness import evaluate_score_matrix


class V23FormalTests(unittest.TestCase):
    def setUp(self):
        self.cfg=ExperimentConfig()

    def test_formal_budgets(self):
        c=self.cfg
        self.assertEqual((c.so_population_size,c.so_max_iterations),(40,3000))
        self.assertEqual((c.ga_population_size,c.ga_max_generations),(8,3000))
        self.assertEqual(c.runs_per_case,10)
        self.assertEqual(c.node_cases,(10,20,30,40))
        self.assertEqual(c.q_cases,(250,500,750,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000))
        self.assertFalse(hasattr(c,'time_quality_max_s'))

    def test_qos_resource_target(self):
        for u,expected in ((0,0),(.4,.5),(.6,.75),(.8,1),(.9,.5),(1,0)):
            self.assertAlmostEqual(utilization_quality(u,.8),expected)

    def test_cross_q_nested_seed(self):
        p=lambda tasks:[(t.task_id,t.cpu_request,t.memory_request_mb,t.service_time_s,t.deadline_s,t.task_type)
                        for t in tasks]
        for run in (1,2,10):
            a=p(generate_random_mix_tasks(250,self.cfg,run))
            b=p(generate_random_mix_tasks(2500,self.cfg,run))
            c=p(generate_random_mix_tasks(10000,self.cfg,run))
            self.assertEqual(a,b[:250]);self.assertEqual(b,c[:2500])
            self.assertEqual(seed_for_run(self.cfg,run),self.cfg.workload_seed+run)
        self.assertNotEqual(p(generate_random_mix_tasks(250,self.cfg,1)),
                            p(generate_random_mix_tasks(250,self.cfg,2)))

    def test_fitness_equivalence_for_offline_candidates(self):
        tasks=generate_random_mix_tasks(40,self.cfg,5)
        ns=nodes_for_config(self.cfg)
        rng=np.random.default_rng(53)
        for _ in range(10):
            z=rng.uniform(-10,10,size=(40,10))
            slow,metrics=evaluate_score_matrix(z,tasks,ns,0.,250,self.cfg)
            fast,small=evaluate_score_matrix_fast(z,tasks,ns,0.,250,self.cfg)
            self.assertAlmostEqual(slow,fast,places=8)
            self.assertEqual(metrics['assignment'],small['assignment'])

    def test_hybrid_routes_only_so_to_dynamic(self):
        import run_simple
        self.assertTrue(callable(run_simple.run_one_job))
        self.assertIn('simulate_dynamic_scheduler',Path('run_simple.py').read_text())
        self.assertIn('simulate_single_batch',Path('run_simple.py').read_text())

    def test_dynamic_so_small_uses_formal_qos_and_real_convergence(self):
        from dynamic_simulator import simulate_dynamic_scheduler
        cfg=replace(self.cfg,so_population_size=4,so_max_iterations=2,
                    fifo_window_size=4,number_of_nodes=10)
        tasks=generate_random_mix_tasks(7,cfg,3)
        output=simulate_dynamic_scheduler(tasks,cfg,optimizer_seed=71,method='so')
        self.assertEqual(output['completed_task_count']+output['expired_task_count']+
                         output['unfinished_task_count'],len(tasks))
        self.assertEqual(output['convergence_summary']['iteration_count'],2)
        self.assertGreater(output['convergence_summary']['epoch_count'],0)
        self.assertEqual(len(output['convergence_summary']['mean_over_epochs']),3)
        self.assertGreaterEqual(output['scheduling_epoch_count'],1)
        self.assertLessEqual(output['max_cpu_util_observed'],1.+1e-9)
        with self.assertRaisesRegex(ValueError, 'reserved for SO'):
            simulate_dynamic_scheduler(tasks,cfg,optimizer_seed=71,method='ga')

    def test_convergence_is_monotone_best_so_far_not_fake_qos(self):
        cfg=replace(self.cfg,so_population_size=4,so_max_iterations=3,
                    ga_population_size=4,ga_max_generations=3,fifo_window_size=5)
        tasks=generate_random_mix_tasks(12,cfg,3)
        for method in ('so','ga'):
            if method=='so':
                from dynamic_simulator import simulate_dynamic_scheduler
                m=simulate_dynamic_scheduler(tasks,cfg,81,'so')
            else:
                m=simulate_single_batch(tasks,cfg,81,'ga')
            history=m['convergence_summary']['mean_over_epochs']
            self.assertEqual(len(history),4)
            self.assertTrue(all(b+1e-9>=a for a,b in zip(history,history[1:])))

    def test_greedy_no_window_and_once(self):
        cfg=replace(self.cfg,fifo_window_size=1,number_of_nodes=10)
        tasks=generate_random_mix_tasks(30,cfg,1)
        a=simulate_single_batch(tasks,cfg,77,'greedy',return_schedule=True)
        b=simulate_single_batch(tasks,cfg,77,'greedy',return_schedule=True)
        self.assertEqual(a['scheduling_epoch_count'],1)
        self.assertEqual(a['optimizer_window_calls_at_t0'],0)
        self.assertEqual(a['schedule'],b['schedule'])
        self.assertLessEqual(a['max_cpu_util_observed'],1.+1e-10)
        self.assertLessEqual(a['max_memory_util_observed'],1.+1e-10)
        self.assertEqual(a['completed_task_count']+a['expired_task_count'],30)
        self.assertTrue(all(t.status=='pending' for t in tasks))

    def test_overload_time_quality_can_be_zero_without_14_s(self):
        cfg=replace(self.cfg,number_of_nodes=10)
        task=Task(0,'TEST',1.0,128.,10.,0.2,0.)
        r=simulate_single_batch([task],cfg,7,'greedy')
        self.assertEqual(r['completed_task_count'],1)
        self.assertAlmostEqual(r['qos_t'],0.)
        self.assertGreater(r['mean_response_time'],0.)

    def test_cpu_quality_exact_time_integration(self):
        cfg=replace(self.cfg,number_of_nodes=1)
        task=Task(0,'TEST',1.6,64.,1.,60.,0.)  # CPU node1 2cores, 80%
        r=simulate_single_batch([task],cfg,7,'greedy')
        self.assertAlmostEqual(r['qos_c'],1.,places=8)
        self.assertAlmostEqual(r['mean_cpu_utilization'],.8,places=8)
        self.assertAlmostEqual(r['qos_t'],1.,places=8)

    def test_so_ga_single_plan_blocks_at_t0(self):
        cfg=replace(self.cfg,so_population_size=4,so_max_iterations=2,
                    ga_population_size=4,ga_max_generations=2,fifo_window_size=5)
        tasks=generate_random_mix_tasks(12,cfg,3)
        for method in ('so','ga'):
            m=simulate_single_batch(tasks,cfg,13,method,True)
            self.assertEqual(m['scheduling_epoch_count'],1)
            self.assertEqual(m['optimizer_window_calls_at_t0'],3)
            self.assertEqual(m['convergence_summary']['epoch_count'],3)
            self.assertEqual(len(m['convergence_summary']['mean_over_epochs']),3)
            self.assertEqual(m['completed_task_count']+m['expired_task_count'],12)
            self.assertLessEqual(m['max_cpu_util_observed'],1.+1e-9)
            self.assertLessEqual(m['max_memory_util_observed'],1.+1e-9)
            self.assertTrue(all(row['start'] is None or row['start'] < row['deadline']
                                for row in m['schedule']))


if __name__=='__main__':
    unittest.main(verbosity=2)
