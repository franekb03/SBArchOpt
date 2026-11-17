import openturns as ot
import numpy as np
import time
from openturns.usecases import ishigami_function
from sb_arch_opt.uncertainty import *


def main(uq: UQMethod):
    assert isinstance(uq, AdaptivePolynomialChaos)
    model = ishigami_function.IshigamiModel()
    distribution = model.distribution
    param_space = StochasticParameterSpace.from_joint_dist(distribution)
    evaluated = False
    n_evaluations = uq.n_evaluations
    samples = uq.get_samples(param_space, n_evaluations)

    # The adaptive trainer threads its internal state (fitted degrees, R^2 values, chaos results,
    # chosen hyperbolicity parameters) between iterations through `eval_kwargs`, so the next
    # candidate is built on the models of the previous round rather than restarting from scratch.
    eval_kwargs = uq.eval_kwargs
    while not evaluated:
        output = model.model(samples)
        evaluated, samples, eval_kwargs = uq.train_and_validate(samples, output, param_space, **eval_kwargs)


def benchmark(n_seeds=5, seed=10):
    """Compare the AdaptivePolynomialChaos and AdaptivePQ trainers on the Ishigami function
    across `n_seeds` random seeds, reporting the mean final degree and wall-clock time."""
    rng = np.random.default_rng(seed)
    seeds = list(rng.integers(0, 2**31, n_seeds))
    model = ishigami_function.IshigamiModel()
    param_space = StochasticParameterSpace.from_joint_dist(model.distribution)
    classes = ["APCE", "APCE-q-0.4", "APCE-no-hyp"]
    stats = {name: {'time': [], 'degree': [], 'evals': []} for name in classes}
    for name in classes:
        for seed in seeds:
            if name == "APCE":
                uq = AdaptivePolynomialChaos(n_evaluations=10, seed=int(seed), hyperbolic_trunc=True)
            elif name == "APCE-q-0.4":
                uq = AdaptivePolynomialChaos(n_evaluations=10, seed=int(seed), hyperbolic_trunc=True)
                uq.q_norms=[0.4]
            elif name == "APCE-no-hyp":
                uq = AdaptivePolynomialChaos(n_evaluations=10, seed=int(seed), hyperbolic_trunc=False)
            else:
                raise RuntimeError("Unknown name")
            samples = uq.get_samples(param_space)
            eval_kwargs = uq.eval_kwargs
            start = time.perf_counter()
            evaluated = False
            while not evaluated:
                output = model.model(samples)
                evaluated, samples, eval_kwargs = uq.train_and_validate(samples, output, param_space, **eval_kwargs)
            elapsed = time.perf_counter() - start
            stats[name]['time'].append(elapsed)
            stats[name]['evals'].append(samples.getSize())
            stats[name]['degree'].append(eval_kwargs['degrees'])

    print(f"{'method':<18}{'mean_evals':>14}{'mean_degree':>14}{'mean_time(s)':>16}{'std_time':>12}")
    for name in classes:
        s = stats[name]
        print(f"{name:<18}"
              f"{np.mean(s['evals']):>14.0f}"
              f"{np.mean(s['degree']):>14.0f}"
              f"{np.mean(s['time']):>16.3f}"
              f"{np.std(s['time']):>12.3f}")


if __name__ == '__main__':
    n = 10
    benchmark(n_seeds=n)
