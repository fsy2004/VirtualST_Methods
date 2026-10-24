"""Predeclared fixed-K compression experiment; four small fits, no tuning loop."""
import json
from pathlib import Path
import sys
import numpy as np
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures
from virtualst.molecular_native_measure import (
    MolecularBank, Config, compress_bank, fit_measure, assemble_bridge, observable_projection,
)


def mean_square(a, b):
    return float(np.mean((a-b)**2))


def features(t, z, prefix):
    return FixedFeatures(np.column_stack([t, z]), ('shape', 'context'),
                         BaseReference('constructed-rich-bank', 'fixed-two', 'fixed', 'native-row'),
                         tuple(f'{prefix}{i}' for i in range(len(t))))


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/molecular_native_measure/compression_discriminator'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'result.json').exists():
        raise FileExistsError('Use a fresh output directory to retain previous evidence')
    # Twelve distinct states: broad basal axis u, response axis v, small substate r.
    states = np.array([(u, v, r) for u in (-1., 0., 1.) for v in (-1., 1.) for r in (-.2, .2)])
    u, v, r = states.T
    basal = np.column_stack([2+u, 2-u, .6+.2*v+r*.2, 1+.15*u*v])
    response = np.column_stack([4+u+2*v, 4-u-2*v, 2+v+.2*r, 2+.8*u*v])
    values = np.stack([basal, response])
    bank = MolecularBank(values, ('basal', 'response'), tuple(f's{i}' for i in range(12)),
                         ('g0', 'g1', 'g2', 'g3'), 'constructed-12state-decoded-bank')
    weights = np.array([9, 3, 4, 1, 12, 4, 6, 2, 5, 2, 3, 1], dtype=float)
    weights /= weights.sum()
    def truth_amplitudes(t, z):
        return weights[None] * np.logaddexp(0., .5+.8*t[:, None]*u+.7*z[:, None]*v+.2*r)
    t = np.linspace(-1.2, 1.2, 32)
    z = np.sin(np.arange(32)*1.7)
    ht = np.linspace(-1.1, 1.1, 23)+.009
    hz = np.cos(np.arange(23)*1.3)*.9
    train, held = features(t, z, 'f'), features(ht, hz, 'h')
    a_train, a_held = truth_amplitudes(t, z), truth_amplitudes(ht, hz)
    target = a_train @ basal
    truth_basal, truth_response = a_held @ basal, a_held @ response
    cfg = Config(hidden=8, steps=250, learning_rate=.03, seed=17, ridge=1e-6)
    groups = tuple(f'group{i//8}' for i in range(32))
    direct_bank = MolecularBank(np.eye(4)[None], ('basal',), tuple(f'd{i}' for i in range(4)),
                                bank.gene_ids, 'constructed-direct-identity')
    direct = fit_measure(train, target, np.ones_like(target, bool), groups, bank.gene_ids, direct_bank, cfg)
    direct_native = direct.model.predict(held)
    # Weighted linear baseline has exactly the same full molecular bank/prior.
    # Its output dimension is4, while compressed arms have K=3: report this.
    linear = observable_projection(bank, bank.gene_ids, weights)[1]
    direct_response = np.maximum(0., direct_native @ linear)
    scales0 = np.sqrt(np.sum(weights[:, None]*(basal-np.sum(weights[:, None]*basal, axis=0))**2, axis=0))
    differences = response-basal
    scales1 = np.sqrt(np.sum(weights[:, None]*(differences-np.sum(weights[:, None]*differences, axis=0))**2, axis=0))
    scales0 = np.where(scales0 > 0, scales0, 1.)
    scales1 = np.where(scales1 > 0, scales1, 1.)
    arms = [('weighted_basal', 0., weights), ('weighted_joint', 1., weights),
            ('equal_reference_joint', 1., np.ones(12)/12)]
    records, arrays = {}, dict(truth_basal=truth_basal, truth_response=truth_response,
                               direct_native=direct_native, direct_response=direct_response,
                               reference_weights=weights, full_bank=values, true_amplitudes=a_held)
    for name, gamma, construction_weights in arms:
        compressed, info = compress_bank(bank, 3, response_weight=gamma,
                                        reference_weights=construction_weights, return_info=True, iterations=30)
        assignment = np.asarray(info['assignment'], dtype=int)
        reconstruction = compressed.values[:, assignment]
        cluster_a = np.column_stack([a_held[:, assignment == k].sum(1) for k in range(3)])
        oracle_basal, oracle_response = cluster_a @ compressed.values[0], cluster_a @ compressed.values[1]
        fit = fit_measure(train, target, np.ones_like(target, bool), groups, bank.gene_ids, compressed, cfg)
        bridge = assemble_bridge(direct.model, fit.model, bank, weights)
        bridge_model = bridge.model if hasattr(bridge, 'model') else bridge
        learned_basal = fit.model.predict(held)
        learned_response = fit.model.predict(held, query='response')
        bridge_basal = bridge_model.predict(held)
        bridge_raw_response = bridge_model.predict_raw(held, query='response')
        bridge_response = bridge_model.predict(held, query='response')
        # Representation diagnostic uses the SAME evaluation prior for all arms.
        error0 = np.mean(((reconstruction[0]-basal)/scales0)**2, axis=1)
        reconstructed_delta = reconstruction[1]-reconstruction[0]
        error1 = np.mean(((reconstructed_delta-differences)/scales1)**2, axis=1)
        # Conditional concentration on an individual state is a declared losing
        # regime: reference-weighted centroids need not preserve that query.
        worst_state = int(np.argmax(np.mean((reconstruction[1]-response)**2, axis=1)))
        records[name] = {
            'compression': info,
            'reference_basal_standardized_mse': float(weights @ error0),
            'reference_response_delta_standardized_mse': float(weights @ error1),
            'reference_joint_standardized_mse': float(weights @ (error0+error1)),
            'oracle_mixture_basal_mse': mean_square(oracle_basal, truth_basal),
            'oracle_mixture_response_mse': mean_square(oracle_response, truth_response),
            'learned_basal_mse': mean_square(learned_basal, truth_basal),
            'learned_response_mse': mean_square(learned_response, truth_response),
            'learned_vs_oracle_response_mse': mean_square(learned_response, oracle_response),
            'bridge_basal_mse': mean_square(bridge_basal, truth_basal),
            'bridge_response_mse': mean_square(bridge_response, truth_response),
            'bridge_raw_response_negative_entries': int((bridge_raw_response < 0).sum()),
            'bridge_raw_response_minimum': float(np.min(bridge_raw_response)),
            'bridge_native_max_difference_from_shared_direct': float(np.max(np.abs(bridge_basal-direct_native))),
            'losing_concentrated_state': {'state': bank.state_ids[worst_state],
                                         'response_mse': mean_square(reconstruction[1, worst_state], response[worst_state]),
                                         'truth': response[worst_state].tolist(),
                                         'compressed': reconstruction[1, worst_state].tolist()},
            'history_initial': fit.history[0], 'history_terminal': fit.history[-1],
        }
        arrays[name+'_assignment'] = assignment
        arrays[name+'_bank'] = compressed.values
        arrays[name+'_oracle_response'] = oracle_response
        arrays[name+'_learned_basal'] = learned_basal
        arrays[name+'_learned_response'] = learned_response
        arrays[name+'_bridge_basal'] = bridge_basal
        arrays[name+'_bridge_raw_response'] = bridge_raw_response
        arrays[name+'_bridge_response'] = bridge_response
    report = {
        'scope': 'One constructed fixed-state-budget compression hypothesis; no real molecular or causal claim',
        'hypothesis': 'Weighted joint observable compression can retain response information at fixed K; direct-plus-residual bridge can preserve native direct accuracy. Gains are not required.',
        'predeclared': {'states': 12, 'compressed_states': 3, 'fit_rows': 32, 'new_h_rows': 23,
                        'fits': 4, 'adam_steps_each': 250, 'total_adam_steps': 1000, 'compression_iterations_cap': 30,
                        'gamma_values': [0., 1.], 'seed': 17, 'hidden': 8, 'reference_weights': weights.tolist(),
                        'direct_output_width': 4, 'measure_output_width': 3},
        'direct': {'native_mse': mean_square(direct_native, truth_basal),
                   'response_mse': mean_square(direct_response, truth_response),
                   'history_initial': direct.history[0], 'history_terminal': direct.history[-1]},
        'arms': records,
        'interpretation': 'Separate reference quantization, oracle mass aggregation, learned amplitude error, and direct-residual bridge. Errors need not add because cross terms can be negative. Worst-state concentration exposes reference-to-conditional shift; no generic success assertion.'
    }
    def encode(value):
        return np.asarray(value).tolist()
    (output/'result.json').write_text(json.dumps(report, indent=2, default=encode)+'\n', encoding='utf8')
    np.savez_compressed(output/'predictions.npz', **arrays)
    print(json.dumps(report, indent=2, default=encode))


if __name__ == '__main__':
    main()
