"""Finite NEW global CPU64-head/CUDA interface stage SOURCE; never an old probe."""
import gc
from pathlib import Path
import time
from .contracts import ExecutionError, json_write
from .runtime import require_real


def validate_evidence(value, limits):
    import math
    if value.get('status') != 'PASS':
        raise ExecutionError('CUDA_INTERFACE_FAILED')
    expected = {'base_loads': limits['first_cuda_base_loads'],
        'prefix_pairs': limits['first_cuda_prefix_pairs'], 'late_pairs': limits['first_cuda_late_pairs'],
        'backward_calls': limits['first_cuda_backward_calls'],
        'optimizer_updates': limits['first_cuda_optimizer_updates'],
        'biological_RNA_reads': limits['first_cuda_biological_RNA_reads']}
    if (value.get('calls') != expected or any(type(x) is not int or x < 0 for x in value.get('calls', {}).values())
            or value.get('token_shape') != [2, 197, 768]
            or any(type(x) is not int for x in value.get('token_shape', []))):
        raise ExecutionError('CUDA_INTERFACE_CALL_MISMATCH')
    for branch in ('local_tokens', 'mapped_context_tokens', 'late_attention', 'late_mlp', 'final_norm'):
        number = value.get('gradient_l1', {}).get(branch)
        if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
            raise ExecutionError('CUDA_INTERFACE_GRADIENT', branch)
    if (type(value.get('frozen_prefix_gradient_tensors')) is not int
            or value['frozen_prefix_gradient_tensors'] != 0 or value.get('CPU64_head') is not True):
        raise ExecutionError('CUDA_INTERFACE_PRECISION')
    for key in ('reload_max_absolute_error', 'elapsed_seconds'):
        number = value.get(key)
        if type(number) not in (float, int) or not math.isfinite(number) or number < 0:
            raise ExecutionError('CUDA_INTERFACE_INVALID_METRIC', key)
    if type(value.get('CUDA_peak_allocated_bytes')) is not int or value['CUDA_peak_allocated_bytes'] < 0:
        raise ExecutionError('CUDA_INTERFACE_INVALID_METRIC', 'CUDA bytes')
    if value.get('reload_max_absolute_error', float('inf')) > 1e-6:
        raise ExecutionError('CUDA_INTERFACE_RELOAD')
    if value.get('elapsed_seconds', float('inf')) > limits['first_cuda_seconds']:
        raise ExecutionError('CUDA_INTERFACE_TIME_LIMIT')
    if value.get('CUDA_peak_allocated_bytes', float('inf')) > limits['CUDA_peak_allocated_bytes']:
        raise ExecutionError('CUDA_INTERFACE_MEMORY_LIMIT')
    return value


def run_cuda_interface(permit, output, ledger, runtime):
    require_real(permit, 'cuda_interface')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch = runtime.torch
    import numpy as np
    from virtualst.he_st_native_geometry_v001 import build_geometry
    from virtualst.he_st_native_learner_v001.contracts import ImageInput, Example, GlobalBatch, LearnerBudget
    from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
    from virtualst.he_st_native_learner_v001.model import NativeLearner
    from virtualst.he_st_native_learner_v001.persistence import save_h_only, load_h_only
    from virtualst.he_st_measure_v001.score import masked_score
    limits, model = permit.card['limits'], permit.card['proposal']['model_proposal']
    began, before_loads = runtime.started, runtime.loader_cost.get('base_loads', 0)

    def check():
        runtime.check()
        if time.monotonic()-began > limits['first_cuda_seconds']:
            raise ExecutionError('CUDA_INTERFACE_TIME_LIMIT')
    check()
    runtime.stage('NEW_global_CUDA_interface')
    yy, xx = np.indices((448, 448), dtype=np.int32)
    rgb = np.stack(((xx+3*yy)%256, (5*xx+yy)%256, (7*xx+11*yy)%256), -1).astype(np.uint8)
    geometry = build_geometry(source_id='constructed_CUDA_interface_no_biology', image_id='constructed448',
        image_width=448, image_height=448, support_ids=['synthetic_bag'], centers_xy=[[112.,112.]], window_side=224)
    image = ImageInput(rgb, geometry)
    genes = tuple(permit.card['panel']['gene_ids'])
    target = (np.arange(len(genes), dtype=np.float64) % 4)[None, :]
    batch = GlobalBatch((Example(image, target, np.ones_like(target, dtype=np.bool_), np.ones(1)),), genes)
    budget = LearnerBudget(seconds=limits['first_cuda_seconds'], max_bytes=limits['process_RSS_bytes'],
        max_prefix_calls=2, max_late_calls=2, max_backwards=1, max_updates=0,
        max_trials=0, max_outer=0, max_head=0, max_root=0, max_cg=0)
    budget.started = began
    local_cost = {}
    backbone = runtime.load_base()
    encoder = WindowEncoder(backbone, hidden=model['hidden'], device='cuda:0', seed=model['seed'],
                            base_reference=runtime.loader.base_reference())
    learner = NativeLearner(encoder, genes, arm='profile', K=model['K'], seed=model['seed'])
    # Deliberately technical seeded head, NOT fitted means/optimization. Nonzero
    # feature coefficients test the new bridge before any biological RNA opens.
    retained = []
    def capture(module, args, output_):
        if torch.is_grad_enabled() and output_.requires_grad:
            output_.retain_grad(); retained.append(output_)
    handle = backbone.norm.register_forward_hook(capture)
    try:
        cache = encoder.prefix_cache(image, budget=budget, ledger=local_cost)
        token_shape = list(next(iter(cache.sequences.values())).shape)
        window = image.geometry.windows[0]
        with encoder.controlled_pass(image, cache, budget=budget, ledger=local_cost) as token:
            h = encoder.features(image, window, cache, grad=True, budget=budget, ledger=local_cost, validation_token=token)
            V, B = learner.head.fields(h), learner.head.profiles()
            mu = geometry.operator.forward(V) @ B
            baseline = mu.detach().numpy().copy()
            score = masked_score(mu, batch, kappa=2., beta=0.)
            budget.consume('backwards'); ledger.add('NEW_CUDA_native_backwards')
            score.backward()
        check()
        if len(retained) != 1 or retained[0].grad is None:
            raise ExecutionError('CUDA_INTERFACE_NO_RETAINED_BRANCHES')
        gradient = retained[0].grad
        local_ids = torch.tensor(window.local_token_indices, device='cuda:0')+1
        context_ids = torch.tensor(sorted(set(window.context_token_indices)), device='cuda:0')+1
        grad_l1 = {'local_tokens': float(gradient[0].index_select(0, local_ids).abs().sum().cpu()),
                   'mapped_context_tokens': float(gradient[1].index_select(0, context_ids).abs().sum().cpu())}
        for label, prefix in (('late_attention','blocks.11.attn.'), ('late_mlp','blocks.11.mlp.'), ('final_norm','norm.')):
            gradients = [p.grad for n,p in backbone.named_parameters() if n.startswith(prefix) and p.grad is not None]
            if not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients):
                raise ExecutionError('CUDA_INTERFACE_GRADIENT', label)
            grad_l1[label] = sum(float(g.abs().sum().cpu()) for g in gradients)
        frozen_gradients = sum(p.grad is not None for n,p in backbone.named_parameters() if not n.startswith(('blocks.11.','norm.')))
        cpu64 = all(p.device.type == 'cpu' and p.dtype == torch.float64 and p.grad is not None
                    and p.grad.dtype == torch.float64 and bool(torch.isfinite(p.grad).all())
                    for p in learner.head.parameters())
        check()
        save_h_only(learner, output/'h_only', fit_ancestry={'fit_id':'technical_CUDA_NO_FIT',
            'run_id':permit.card_id,'evidence_kind':'synthetic_interface_zero_optimizer','seed':model['seed']})
    finally:
        handle.remove()
    retained.clear()
    # An inactive controlled-pass token still owns the encoder/cache. Release
    # it and all retained graph/gradient/index locals BEFORE the fresh base load.
    del token, learner, encoder, backbone, cache, h, V, B, mu, score, gradient
    del gradients, local_ids, context_ids
    gc.collect(); runtime.release(); check()
    loaded = load_h_only(output/'h_only', backbone_factory=lambda ref: runtime.load_base(),
        device='cuda:0', expected_base_reference=runtime.loader.base_reference(), expected_gene_ids=genes, ledger=local_cost)
    prediction = loaded.predict(image, budget=budget, ledger=local_cost)
    error = float(np.max(np.abs(prediction-baseline)))
    with (output/'synthetic_native_prediction.npz').open('xb') as stream:
        np.savez(stream, original=baseline, reloaded=prediction)
    del loaded
    gc.collect(); runtime.release(); check()
    evidence = {'schema':'virtualst.native_execution_CUDA_interface.v001','status':'PASS',
        'token_shape':token_shape,'CPU64_head':cpu64,'gradient_l1':grad_l1,
        'frozen_prefix_gradient_tensors':frozen_gradients,'reload_max_absolute_error':error,
        'calls':{'base_loads':runtime.loader_cost.get('base_loads',0)-before_loads,
            'prefix_pairs':budget.counts['prefix_calls'],'late_pairs':budget.counts['late_calls'],
            'backward_calls':budget.counts['backwards'],'optimizer_updates':0,'biological_RNA_reads':0},
        'complete_forward_features_calls':0,'full_backbone_equivalent_window_pairs':2,
        'elapsed_seconds':time.monotonic()-began,'CUDA_peak_allocated_bytes':runtime.peak_allocated,
        'CUDA_peak_reserved_bytes':runtime.peak_reserved,'costs':local_cost,
        'actual_fit_mean_initialization_used':False,'old_probe_invoked':False,
        'scope':'Synthetic NEW global feature-to-CPU64-head interface, no fitting or scientific effect'}
    validate_evidence(evidence,limits)
    json_write(output/'result.json',evidence)
    return evidence
