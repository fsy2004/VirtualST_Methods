"""Post-backward connectivity checks shared by fake tests and the one probe."""
import torch


def _gradient_stat(gradient, name):
    if gradient is None:
        raise ValueError(name + ' branch/group has no retained native-score gradient')
    if not bool(torch.isfinite(gradient).all()):
        raise ValueError(name + ' has a nonfinite native-score gradient')
    norm = float(gradient.detach().abs().sum().cpu())
    if norm == 0:
        raise ValueError(name + ' has zero native-score gradient')
    return {'absolute_sum': norm, 'elements': gradient.numel(),
            'dtype': str(gradient.dtype), 'device': str(gradient.device)}


def validate_native_connectivity(output, adapter):
    local = _gradient_stat(output['local_tokens'].grad, 'local tokens')
    context_tensor = output['context_tokens']
    if context_tensor.grad is None:
        raise ValueError('context tokens branch has no retained native-score gradient')
    indices = torch.tensor(sorted(set(int(i) for i in adapter.geometry.local_to_context)),
                           dtype=torch.long, device=context_tensor.device)
    context = _gradient_stat(context_tensor.grad.index_select(0, indices), 'mapped context tokens')
    if output['V_cpu'].device.type != 'cpu' or output['V_cpu'].dtype != torch.float64:
        raise ValueError('Native V must use the accepted CPU float64 interface')
    if not output['V_cpu'].requires_grad or output['V_cpu'].grad_fn is None:
        raise ValueError('Native V bridge is detached from the image graph')
    groups = {'attention': [], 'mlp': [], 'final_norm': []}
    frozen = []
    selected_names = []
    for name, parameter in adapter.backbone.named_parameters():
        selected = name.startswith('blocks.11.') or name.startswith('norm.')
        if parameter.requires_grad != selected:
            raise ValueError('Backbone requires_grad differs from the frozen-prefix/late-only policy: ' + name)
        if not selected:
            if parameter.grad is not None:
                raise ValueError('Frozen backbone prefix received a gradient: ' + name)
            frozen.append({'name': name, 'numel': parameter.numel()})
            continue
        selected_names.append({'name': name, 'numel': parameter.numel(),
            'has_gradient': parameter.grad is not None,
            'gradient_absolute_sum': None if parameter.grad is None else float(parameter.grad.detach().abs().sum().cpu())})
        if parameter.grad is not None:
            if not bool(torch.isfinite(parameter.grad).all()):
                raise ValueError('Nonfinite selected parameter gradient: ' + name)
            group = 'attention' if name.startswith('blocks.11.attn.') else (
                'mlp' if name.startswith('blocks.11.mlp.') else 'final_norm' if name.startswith('norm.') else None)
            if group:
                groups[group].append(parameter.grad)
    summaries = {}
    for group, gradients in groups.items():
        if not gradients:
            raise ValueError('No selected gradients in required group: ' + group)
        aggregate = sum(float(value.detach().abs().sum().cpu()) for value in gradients)
        if not aggregate > 0:
            raise ValueError('Zero aggregate gradient in required group: ' + group)
        summaries[group] = {'absolute_sum': aggregate, 'gradient_tensors': len(gradients)}
    return {'local_tokens': local, 'mapped_context_tokens': context,
        'unique_mapped_context_tokens': len(indices), 'selected_groups': summaries,
        'selected_parameters': selected_names, 'frozen_prefix_parameters': frozen,
        'selected_backbone_numel': sum(v['numel'] for v in selected_names),
        'frozen_backbone_numel': sum(v['numel'] for v in frozen),
        'frozen_prefix_gradient_tensors': 0,
        'individual_invariant_bias_gradients_not_required_nonzero': True,
        'differentiable_native_bridge': True}
