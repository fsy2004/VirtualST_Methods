"""One retained constructed discriminator; never interprets software evidence as real efficacy."""
import json
from pathlib import Path
import sys
import numpy as np

from virtualst.stagewise_native_risk import BaseReference, FixedFeatures
from virtualst.molecular_native_measure import MolecularBank, Config, fit_measure


def features(t, prefix):
    values = np.column_stack([t, np.sin(2*t)])
    return FixedFeatures(values, ('position', 'synthetic_texture'),
                         BaseReference('constructed', 'two-fixed-features', 'none', 'native-row'),
                         tuple(f'{prefix}{i}' for i in range(len(t))))


def amplitudes(t):
    # Positive finite, nonlinear known law; neither fitting algorithm is handed
    # these amplitudes. They receive only the first two native gene counts.
    return np.logaddexp(0., np.column_stack([.3+1.2*t, .4-.8*t]))


def mse(a, b):
    return float(np.mean((a-b)**2))


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/molecular_native_measure/constructed_discriminator'
    output.mkdir(parents=True, exist_ok=True)
    basal = np.array([[1., .2, 1.], [.2, 1., 3.]])
    response = np.array([[1., 1., 2.], [1., 9., 4.]])
    bank = MolecularBank(np.stack([basal, response]), ('basal', 'response'),
                         ('minus', 'plus'), ('g0', 'g1', 'new_gene'), 'constructed-known-operator')
    train_t = np.linspace(-1.2, 1.2, 24)
    query_t = np.linspace(-1.1, 1.1, 17) + .007
    train, query = features(train_t, 'f'), features(query_t, 'h')
    groups = tuple(f'group{i//6}' for i in range(24))
    target = amplitudes(train_t) @ basal[:, :2]
    truth_basal, truth_response = amplitudes(query_t) @ basal, amplitudes(query_t) @ response
    cfg = Config(hidden=8, steps=250, learning_rate=.03, seed=17, ridge=1e-6)
    learned = fit_measure(train, target, np.ones_like(target, bool), groups, ('g0', 'g1'), bank, cfg)

    # Same H network/steps, direct positive native outputs; supply the same known
    # molecular linear readout afterward. This strong control may tie or win.
    direct_bank = MolecularBank(np.eye(2)[None], ('basal',), ('direct0', 'direct1'),
                                ('g0', 'g1'), 'constructed-direct-identity')
    direct = fit_measure(train, target, np.ones_like(target, bool), groups,
                         ('g0', 'g1'), direct_bank, cfg)
    direct_native = direct.model.predict(query)
    direct_amplitudes = direct_native @ np.linalg.inv(basal[:, :2])
    direct_response = direct_amplitudes @ response
    pred_basal = learned.model.predict(query)
    pred_response = learned.model.predict(query, query='response')
    learned_a = learned.model.amplitudes(query)
    mass = learned_a.sum(axis=1)
    state_mean = (learned_a[:, 1]-learned_a[:, 0]) / mass
    pooled_response = mass[:, None] * np.column_stack([state_mean**2, (state_mean+2)**2, 3+state_mean])

    # Exact witness isolates aggregation from learning error. Affine response
    # agrees; squared response differs for a non-degenerate mixture.
    witness_a = np.array([.5, .5])
    witness_expectation = float(witness_a @ np.array([1., 1.]))
    witness_plugin = float((witness_a @ np.array([-1., 1.]))**2)
    affine_expectation = float(witness_a @ np.array([2., 4.]))
    affine_plugin = float(3+witness_a @ np.array([-1., 1.]))

    # Losing regime: two indistinguishable basal states have distinct responses.
    # Even exact basal counts admit both answers; no optimizer can identify it.
    alias_basal = np.array([[1., 2.], [1., 2.]])
    alias_response = np.array([1., 4.])
    left, right = np.array([1., 0.]), np.array([0., 1.])
    np.testing.assert_array_equal(left @ alias_basal, right @ alias_basal)
    assert witness_expectation == 1. and witness_plugin == 0.
    assert affine_expectation == affine_plugin
    assert np.isfinite(pred_basal).all() and np.isfinite(pred_response).all()

    report = {
        'scope': 'constructed computation and finite learning only; no real-data or causal claim',
        'configuration': vars(cfg),
        'known_law': {'train_rows': 24, 'new_h_rows': 17, 'fitting_genes': ['g0', 'g1'], 'new_gene': 'new_gene'},
        'finite_results': {
            'measure_native_mse': mse(pred_basal[:, :2], truth_basal[:, :2]),
            'direct_native_mse': mse(direct_native, truth_basal[:, :2]),
            'measure_new_gene_mse': mse(pred_basal[:, 2], truth_basal[:, 2]),
            'measure_response_mse': mse(pred_response[:, :2], truth_response[:, :2]),
            'pooled_state_response_mse': mse(pooled_response[:, :2], truth_response[:, :2]),
            'direct_plus_known_operator_response_mse': mse(direct_response[:, :2], truth_response[:, :2]),
            'direct_inferred_negative_amplitudes': int((direct_amplitudes < 0).sum()),
            'measure_train_initial': learned.history[0],
            'measure_train_terminal': learned.history[-1],
        },
        'exact_aggregation_witness': {'expectation_of_square': witness_expectation, 'square_of_expectation': witness_plugin, 'affine_agrees': affine_expectation == affine_plugin},
        'losing_basal_alias': {'same_basal': (left @ alias_basal).tolist(), 'response_left': float(left @ alias_response), 'response_right': float(right @ alias_response), 'conclusion': 'basal-only response is underidentified even with zero basal error'},
        'interpretation': 'Finite errors are reported without a required gain. Positive evidence would support response-before-pooling under the known molecular law; a direct-plus-operator tie is an informative result.'
    }
    # Every run uses a new caller-owned output location or overwrites only this
    # tiny report; no source/weight copies and no cleanup/deletion operation.
    (output / 'result.json').write_text(json.dumps(report, indent=2, default=lambda v: np.asarray(v).tolist())+'\n', encoding='utf8')
    np.savez_compressed(output / 'predictions.npz', query_t=query_t, truth_basal=truth_basal,
                        truth_response=truth_response, measure_basal=pred_basal,
                        measure_response=pred_response, pooled_response=pooled_response,
                        direct_native=direct_native, direct_response=direct_response)
    print(json.dumps(report, indent=2, default=lambda v: np.asarray(v).tolist()))


if __name__ == '__main__':
    main()
